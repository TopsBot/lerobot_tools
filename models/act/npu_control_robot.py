#!/usr/bin/env python3
"""Run an exported ACT policy on MES20 VIP9200 + SO101 follower.

One NPU inference fills an action chunk; execute one action per tick.
Vision and Transformer NBG models stay serial.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

_MODELS = Path(__file__).resolve().parents[1]
if str(_MODELS) not in sys.path:
    sys.path.insert(0, str(_MODELS))
from ta_runtime import TaModel, TaRuntime

sys.dont_write_bytecode = True

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
VISION_NAME = "NPU_ACTPolicy_VisionEncoder"
TRANSFORMER_NAME = "NPU_ACTPolicy_TransformerLayers"
SO101_NAMES = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]
SO101_MOTORS = [name.removesuffix(".pos") for name in SO101_NAMES]
MOTOR_IO_RETRIES = 5


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(bundle):
    root = Path(bundle).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported manifest schema {manifest.get('schema_version')!r}; expected {SCHEMA_VERSION}"
        )
    return root, manifest


def verify_bundle(bundle, require_nbg=True):
    root, manifest = load_manifest(bundle)
    files = manifest.get("files") or {}
    required = ["params/state_mean.npy", "params/state_std.npy", "params/action_mean.npy", "params/action_std.npy"]
    for camera in manifest["model"]["cameras"]:
        required.extend([f"params/img_mean_{camera['slug']}.npy", f"params/img_std_{camera['slug']}.npy"])
    if require_nbg:
        required.extend([f"nbg/{VISION_NAME}.nb", f"nbg/{TRANSFORMER_NAME}.nb"])
    actual = {}
    for relative in required:
        path = root / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"bundle file is missing or empty: {relative}")
        actual[relative] = sha256_file(path)
        expected = files.get(relative, {}).get("sha256")
        if expected and expected != actual[relative]:
            raise ValueError(f"bundle checksum mismatch: {relative}")
    if require_nbg and actual[f"nbg/{VISION_NAME}.nb"] == actual[f"nbg/{TRANSFORMER_NAME}.nb"]:
        raise ValueError("vision and transformer NBG files unexpectedly have the same checksum")
    return actual


class NpuActPolicy:
    """NumPy preprocessing + serial Vision/Transformer NBG + action queue."""

    def __init__(self, bundle, n_action_steps=None, core_index=0):
        self.root, self.manifest = load_manifest(bundle)
        verify_bundle(self.root, require_nbg=True)
        model = self.manifest["model"]
        self.cameras = model["cameras"]
        self.image_keys = [camera["key"] for camera in self.cameras]
        self.state_key = model["state"]["key"]
        self.state_dim = int(model["state"]["dim"])
        self.action_dim = int(model["action"]["dim"])
        self.chunk_size = int(model["chunk_size"])
        configured_steps = int(model["n_action_steps"])
        self.n_action_steps = configured_steps if n_action_steps is None else int(n_action_steps)
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError(f"n_action_steps must be in [1,{self.chunk_size}], got {self.n_action_steps}")
        self.token_shape = tuple(int(x) for x in model["token_shape_per_camera"])
        self._queue = deque()
        self._pending_chunk = deque()
        self._prefetch_lock = threading.Lock()
        self._prefetch_thread = None
        self._prefetch_error = None
        params = self.root / "params"

        def load_param(name):
            array = np.load(params / name).astype(np.float32)
            if not np.isfinite(array).all():
                raise ValueError(f"normalization parameter contains NaN/Inf: {name}")
            return array

        self.image_mean = {}
        self.image_std = {}
        for camera in self.cameras:
            slug = camera["slug"]
            mean = load_param(f"img_mean_{slug}.npy").reshape(1, 3, 1, 1)
            std = load_param(f"img_std_{slug}.npy").reshape(1, 3, 1, 1)
            if np.any(std <= 0):
                raise ValueError(f"camera std must be positive: {slug}")
            self.image_mean[slug], self.image_std[slug] = mean, std
        self.state_mean = load_param("state_mean.npy").reshape(1, -1)
        self.state_std = load_param("state_std.npy").reshape(1, -1)
        self.action_mean = load_param("action_mean.npy").reshape(1, -1)
        self.action_std = load_param("action_std.npy").reshape(1, -1)
        if self.state_mean.shape != (1, self.state_dim) or self.action_mean.shape != (1, self.action_dim):
            raise ValueError("normalization dimensions do not match manifest")
        if np.any(self.state_std <= 0) or np.any(self.action_std <= 0):
            raise ValueError("state/action std must be positive")

        nbg_dir = self.root / "nbg"
        self.vision_path = str(nbg_dir / f"{VISION_NAME}.nb")
        self.transformer_path = str(nbg_dir / f"{TRANSFORMER_NAME}.nb")
        self.core_index = core_index
        self.vision = None
        self.transformer = None
        self._validate_nbg_interface()
        self._infer_seq = 0
        self.last_metrics = {}
        self.last_camera_tokens = None

    @staticmethod
    def _element_count(attr):
        return int(np.prod([int(attr.dim_size[i]) for i in range(attr.dim_count)]))

    def _validate_nbg_interface(self):
        camera_shape = self.cameras[0]["shape"]
        expected_vision_in = int(np.prod([1, *camera_shape]))
        expected_vision_out = int(np.prod(self.token_shape))
        expected_transformer_inputs = {
            int(np.prod([1, self.token_shape[1] * len(self.cameras), self.token_shape[2]])),
            self.state_dim,
        }
        if len(expected_transformer_inputs) != 2:
            raise ValueError("transformer token and state inputs have ambiguous element counts")
        expected_transformer_out = self.chunk_size * self.action_dim
        vision = TaModel(self.vision_path, self.core_index)
        try:
            if vision.n_in != 1 or vision.n_out != 1:
                raise ValueError("VisionEncoder NBG must have one input and one output")
            if self._element_count(vision.in_attrs[0]) != expected_vision_in:
                raise ValueError("VisionEncoder input size does not match manifest")
            if self._element_count(vision.out_attrs[0]) != expected_vision_out:
                raise ValueError("VisionEncoder output size does not match manifest")
            self._vision_description = vision.describe()
        finally:
            vision.close()

        transformer = TaModel(self.transformer_path, self.core_index)
        try:
            if transformer.n_in != 2 or transformer.n_out != 1:
                raise ValueError("TransformerLayers NBG must have two inputs and one output")
            actual_transformer_inputs = {self._element_count(attr) for attr in transformer.in_attrs}
            if actual_transformer_inputs != expected_transformer_inputs:
                raise ValueError(
                    f"TransformerLayers input sizes {actual_transformer_inputs} do not match "
                    f"{expected_transformer_inputs}"
                )
            token_elements = int(np.prod([1, self.token_shape[1] * len(self.cameras), self.token_shape[2]]))
            self._transformer_input_order = [
                "tokens" if self._element_count(attr) == token_elements else "state"
                for attr in transformer.in_attrs
            ]
            if self._element_count(transformer.out_attrs[0]) != expected_transformer_out:
                raise ValueError("TransformerLayers output size does not match manifest")
            self._transformer_description = transformer.describe()
        finally:
            transformer.close()

    def reset(self):
        self._join_prefetch()
        with self._prefetch_lock:
            self._queue.clear()
            self._pending_chunk.clear()
            self._prefetch_error = None

    @property
    def needs_inference(self):
        return not self._queue and not self._pending_chunk

    @property
    def queued_actions(self):
        return len(self._queue)

    def _join_prefetch(self):
        thread = self._prefetch_thread
        if thread is not None and thread.is_alive():
            thread.join()
        self._prefetch_thread = None
        if self._prefetch_error is not None:
            error = self._prefetch_error
            self._prefetch_error = None
            raise error

    def _build_chunk_actions(self, observation):
        images = {key: observation[key] for key in self.image_keys}
        chunk = self.predict_chunk(images, observation[self.state_key])
        return [action.copy() for action in chunk[: self.n_action_steps]]

    def _promote_pending_chunk(self):
        if self._queue or not self._pending_chunk:
            return
        self._queue = self._pending_chunk
        self._pending_chunk = deque()

    def _prefetch_worker(self, observation):
        try:
            actions = self._build_chunk_actions(observation)
            with self._prefetch_lock:
                if not self._pending_chunk:
                    self._pending_chunk.extend(actions)
        except BaseException as exc:
            with self._prefetch_lock:
                self._prefetch_error = exc

    def maybe_prefetch(self, observation):
        with self._prefetch_lock:
            if self._pending_chunk:
                return
            thread = self._prefetch_thread
            if thread is not None and thread.is_alive():
                return
            self._prefetch_thread = threading.Thread(
                target=self._prefetch_worker, args=(observation,), daemon=True, name="npu-act-prefetch"
            )
            self._prefetch_thread.start()

    def prefetch_threshold(self):
        return max(3, self.n_action_steps // 3)

    def select_action(self, observation):
        self._join_prefetch()
        with self._prefetch_lock:
            self._promote_pending_chunk()
            if not self._queue:
                self._queue.extend(self._build_chunk_actions(observation))
            return self._queue.popleft()

    def _prepare_image(self, image, camera):
        array = np.asarray(image)
        expected = tuple(camera["shape"])
        if array.ndim != 3:
            raise ValueError(f"camera {camera['slug']} image must be 3-D, got {array.shape}")
        if array.shape == (expected[1], expected[2], expected[0]):
            array = np.transpose(array, (2, 0, 1))
        if array.shape != expected:
            raise ValueError(
                f"camera {camera['slug']} shape {array.shape} does not match model CHW {expected}; "
                "configure the camera at the model resolution"
            )
        array = array.astype(np.float32)
        if array.max(initial=0) > 1.5:
            array /= np.float32(255.0)
        slug = camera["slug"]
        normalized = (array[None] - self.image_mean[slug]) / self.image_std[slug]
        if not np.isfinite(normalized).all():
            raise ValueError(f"camera {slug} preprocessing produced NaN/Inf")
        return np.ascontiguousarray(normalized, dtype=np.float32)

    def _prepare_state(self, state):
        array = np.asarray(state, dtype=np.float32).reshape(1, -1)
        if array.shape != (1, self.state_dim):
            raise ValueError(f"state shape {array.shape} does not match (1,{self.state_dim})")
        normalized = (array - self.state_mean) / self.state_std
        if not np.isfinite(normalized).all():
            raise ValueError("state preprocessing produced NaN/Inf")
        return np.ascontiguousarray(normalized)

    def run_normalized(self, normalized_images, normalized_state):
        started = time.perf_counter()
        tokens = []
        tick = time.perf_counter()
        self.vision = TaModel(self.vision_path, self.core_index)
        try:
            for camera in self.cameras:
                slug = camera["slug"]
                image = np.ascontiguousarray(normalized_images[slug], dtype=np.float32)
                expected_image = (1, *camera["shape"])
                if image.shape != expected_image:
                    raise ValueError(f"normalized image {slug} shape {image.shape} != {expected_image}")
                tokens.append(self.vision.run([image])[0].reshape(self.token_shape))
        finally:
            self.vision.close()
            self.vision = None
        vision_ms = (time.perf_counter() - tick) * 1000
        all_tokens = np.ascontiguousarray(np.concatenate(tokens, axis=1), dtype=np.float32)
        self.last_camera_tokens = all_tokens.copy()
        state = np.ascontiguousarray(normalized_state, dtype=np.float32).reshape(1, self.state_dim)
        tick = time.perf_counter()
        self.transformer = TaModel(self.transformer_path, self.core_index)
        try:
            transformer_inputs = [
                all_tokens if kind == "tokens" else state for kind in self._transformer_input_order
            ]
            normalized_actions = self.transformer.run(transformer_inputs)[0]
        finally:
            self.transformer.close()
            self.transformer = None
        transformer_ms = (time.perf_counter() - tick) * 1000
        normalized_actions = normalized_actions.reshape(1, self.chunk_size, self.action_dim)[0]
        if not np.isfinite(normalized_actions).all():
            raise RuntimeError("NPU produced NaN/Inf actions")
        self._infer_seq += 1
        self.last_metrics = {
            "seq": self._infer_seq,
            "vision_ms": vision_ms,
            "transformer_ms": transformer_ms,
            "total_ms": (time.perf_counter() - started) * 1000,
        }
        return normalized_actions

    def predict_chunk(self, images, state):
        normalized_images = {
            camera["slug"]: self._prepare_image(images[camera["key"]], camera) for camera in self.cameras
        }
        normalized_actions = self.run_normalized(normalized_images, self._prepare_state(state))
        return normalized_actions * self.action_std + self.action_mean

    def close(self):
        self._join_prefetch()
        if self.vision is not None:
            self.vision.close()
            self.vision = None
        if self.transformer is not None:
            self.transformer.close()
            self.transformer = None


def format_ms_stats(values):
    if not values:
        return "n/a"
    array = np.asarray(values, dtype=np.float64)
    return (
        f"p50={np.percentile(array, 50):.1f} "
        f"p95={np.percentile(array, 95):.1f} "
        f"max={array.max():.1f}ms"
    )


def parse_max_relative_target(value):
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"none", "null", "off", "-1"}:
        return None
    return float(value)


def parse_cameras(spec, expected):
    if not spec:
        if len(expected) == 1:
            return {expected[0]: "0"}
        raise ValueError("multi-camera models require --camera slug=/dev/videoN,...")
    result = {}
    for item in spec.split(","):
        if "=" in item:
            slug, device = item.split("=", 1)
        elif len(expected) == 1:
            slug, device = expected[0], item
        else:
            raise ValueError("multi-camera models require slug=/dev/videoN for every camera")
        slug, device = slug.strip(), device.strip()
        if not slug or not device or slug in result:
            raise ValueError(f"invalid camera mapping: {item!r}")
        result[slug] = device
    if set(result) != set(expected):
        raise ValueError(f"camera slugs {sorted(result)} do not match model {sorted(expected)}")
    return result


def camera_configs(mapping, specs, fps, width=None, height=None):
    from lerobot.cameras import Cv2Backends
    from lerobot.cameras.opencv import OpenCVCameraConfig

    configs = {}
    for spec in specs:
        device = mapping[spec["slug"]]
        source = int(device) if str(device).isdigit() else Path(device)
        _, model_h, model_w = spec["shape"]
        configs[spec["slug"]] = OpenCVCameraConfig(
            index_or_path=source,
            fps=int(fps),
            width=width or model_w,
            height=height or model_h,
            warmup_s=10,
            fourcc="MJPG",
            backend=Cv2Backends.V4L2,
        )
    return configs


def close_cameras(cameras):
    for camera in cameras.values():
        if camera.is_connected:
            camera.disconnect()


def default_calibration_path(robot_id):
    explicit = os.getenv("HF_LEROBOT_CALIBRATION")
    if explicit:
        root = Path(explicit).expanduser()
    else:
        hf_home = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()
        root = Path(os.getenv("HF_LEROBOT_HOME", hf_home / "lerobot")).expanduser() / "calibration"
    return root / "robots" / "so_follower" / f"{robot_id}.json"


def validate_calibration_file(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SO101 calibration file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if set(raw) != set(SO101_MOTORS):
        raise ValueError(f"calibration motors {sorted(raw)} do not match SO101")
    return path


def calibration_degree_limits(calibration):
    limits = {}
    for motor, value in calibration.items():
        if motor == "gripper":
            limits[motor] = (0.0, 100.0)
            continue
        midpoint = (value.range_min + value.range_max) / 2
        limits[motor] = (
            (value.range_min - midpoint) * 360 / 4095,
            (value.range_max - midpoint) * 360 / 4095,
        )
    return limits


def clip_so101_goal(goal, reference, max_relative_target):
    """Cap each target relative to the last command, never the lagging present pose."""
    return {
        motor: float(reference[motor])
        + min(
            max_relative_target,
            max(-max_relative_target, float(goal[motor]) - float(reference[motor])),
        )
        for motor in SO101_MOTORS
    }


def clamp_so101_goal_to_limits(goal, limits):
    return {
        motor: float(min(limits[motor][1], max(limits[motor][0], goal[motor])))
        for motor in SO101_MOTORS
    }


def build_robot(port, robot_id, mapping, cameras, fps, max_relative_target, width=None, height=None):
    from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
    from lerobot.robots.so_follower.so_follower import SO101Follower

    selected = validate_calibration_file(default_calibration_path(robot_id))
    config = SO101FollowerConfig(
        port=port,
        id=selected.stem,
        calibration_dir=selected.parent,
        cameras=camera_configs(mapping, cameras, fps, width, height),
        use_degrees=True,
        max_relative_target=None,
        num_read_retries=MOTOR_IO_RETRIES,
    )

    class BoardSO101Follower(SO101Follower):
        def __init__(self):
            super().__init__(config)
            self.calibration_path = selected
            self.degree_limits = calibration_degree_limits(self.calibration)
            self.max_relative_target = max_relative_target
            self.last_commanded = None

        def connect(self, calibrate=True):
            self.bus.connect()
            try:
                if not self.bus.is_calibrated:
                    raise RuntimeError(
                        "motor EEPROM calibration does not match "
                        f"{self.calibration_path}; run lerobot-calibrate first"
                    )
                for camera in self.cameras.values():
                    camera.connect()
                self.bus.port_handler.clearPort()
                self.bus.disable_torque(num_retry=MOTOR_IO_RETRIES)
                present = self.bus.sync_read("Present_Position", num_retry=MOTOR_IO_RETRIES)
                self.bus.sync_write("Goal_Position", present, num_retry=MOTOR_IO_RETRIES)
                self.last_commanded = {motor: float(value) for motor, value in present.items()}
                super().configure()
            except Exception:
                close_cameras(self.cameras)
                if self.bus.is_connected:
                    self.bus.disconnect(disable_torque=True)
                raise

        def get_observation(self):
            positions = self.bus.sync_read("Present_Position", num_retry=MOTOR_IO_RETRIES)
            observation = {f"{motor}.pos": float(value) for motor, value in positions.items()}
            for slug, camera in self.cameras.items():
                observation[slug] = camera.read_latest()
            return observation

        def send_action(self, action):
            goal = {key.removesuffix(".pos"): float(value) for key, value in action.items()}
            if self.last_commanded is None:
                present = self.bus.sync_read("Present_Position", num_retry=MOTOR_IO_RETRIES)
                self.last_commanded = {motor: float(value) for motor, value in present.items()}
            if self.max_relative_target is not None:
                goal = clip_so101_goal(goal, self.last_commanded, self.max_relative_target)
            goal = clamp_so101_goal_to_limits(goal, self.degree_limits)
            self.bus.sync_write("Goal_Position", goal, num_retry=MOTOR_IO_RETRIES)
            self.last_commanded = dict(goal)
            return {f"{motor}.pos": value for motor, value in goal.items()}

        def disconnect(self):
            close_cameras(self.cameras)
            if self.bus.is_connected:
                self.bus.disconnect(disable_torque=True)

    return BoardSO101Follower()


def parse_args():
    parser = argparse.ArgumentParser(description="Run exported ACT policy on MES20 NPU + SO101 follower.")
    parser.add_argument("--npu-act-path", required=True)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--inference-time", type=int, default=60, help="Run duration in seconds.")
    parser.add_argument("--n-action-steps", type=int, default=None)
    parser.add_argument("--robot-port", default="/dev/ttyACM0")
    parser.add_argument("--robot-id", default="follower_arm")
    parser.add_argument("--camera-index", default="0")
    parser.add_argument("--camera-width", type=int, default=None)
    parser.add_argument("--camera-height", type=int, default=None)
    parser.add_argument("--camera-name", default="front")
    parser.add_argument("--camera", help="slug=/dev/videoN[,slug=/dev/videoN] for multi-camera models")
    parser.add_argument(
        "--max-relative-target",
        type=parse_max_relative_target,
        default=30.0,
        help="Safety clamp vs last command (degrees). none/off to disable.",
    )
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    opt = parse_args()
    _, manifest = load_manifest(opt.npu_act_path)
    expected = [camera["slug"] for camera in manifest["model"]["cameras"]]
    if opt.camera:
        mapping = parse_cameras(opt.camera, expected)
    elif len(expected) == 1:
        mapping = {expected[0]: opt.camera_index}
        if opt.camera_name not in expected:
            raise ValueError(f"--camera-name={opt.camera_name} not in model cameras {expected}")
    else:
        mapping = parse_cameras(None, expected)

    logger.info("Detected cameras from model: %s", expected)
    with TaRuntime():
        policy = NpuActPolicy(opt.npu_act_path, opt.n_action_steps, 0)
        logger.info(
            "n_action_steps=%d (one NPU inference -> %d control ticks before re-infer)",
            policy.n_action_steps,
            policy.n_action_steps,
        )
        robot = build_robot(
            opt.robot_port,
            opt.robot_id,
            mapping,
            policy.cameras,
            opt.fps,
            opt.max_relative_target,
            opt.camera_width,
            opt.camera_height,
        )
        robot.connect()
        policy.reset()
        total_ticks = opt.inference_time * opt.fps
        period_s = 1.0 / opt.fps
        infer_budget_ms = period_s * 1000.0 * policy.n_action_steps
        loop_samples = []
        infer_samples = []
        last_infer = {}
        last_infer_seq = 0
        logger.info(
            "Starting control loop for %d ticks @ %d fps (frame budget %.1fms, infer budget %.0fms/%d ticks)",
            total_ticks,
            opt.fps,
            period_s * 1000.0,
            infer_budget_ms,
            policy.n_action_steps,
        )
        try:
            for tick in range(total_ticks):
                loop_start = time.perf_counter()
                observation = robot.get_observation()
                state = np.asarray([observation[name] for name in SO101_NAMES], dtype=np.float32)
                policy_observation = {policy.state_key: state}
                for camera in policy.cameras:
                    policy_observation[camera["key"]] = observation[camera["slug"]]
                if policy.queued_actions <= policy.prefetch_threshold():
                    policy.maybe_prefetch(policy_observation)
                action = policy.select_action(policy_observation)
                robot.send_action(dict(zip(SO101_NAMES, action.astype(float).tolist(), strict=True)))
                frame_ms = (time.perf_counter() - loop_start) * 1000.0
                loop_samples.append(frame_ms)
                metrics = policy.last_metrics or {}
                infer_seq = int(metrics.get("seq", 0))
                if infer_seq > last_infer_seq:
                    last_infer_seq = infer_seq
                    last_infer = metrics
                    infer_samples.append(float(metrics["total_ms"]))
                    logger.info(
                        "infer#%d  %.1fms  vis=%.1fms  tr=%.1fms  budget=%.0fms/%d ticks",
                        infer_seq,
                        metrics["total_ms"],
                        metrics["vision_ms"],
                        metrics["transformer_ms"],
                        infer_budget_ms,
                        policy.n_action_steps,
                    )
                if opt.debug or (tick + 1) % opt.fps == 0:
                    infer_txt = (
                        f"infer={last_infer['total_ms']:.1f}ms "
                        f"vis={last_infer['vision_ms']:.1f} tr={last_infer['transformer_ms']:.1f}"
                        if last_infer
                        else "infer=n/a"
                    )
                    logger.info(
                        "tick=%d/%d  frame=%.1fms  %s  q=%d  action[:3]=%s",
                        tick,
                        total_ticks - 1,
                        frame_ms,
                        infer_txt,
                        policy.queued_actions,
                        [round(float(action[i]), 3) for i in range(min(3, len(action)))],
                    )
                time.sleep(max(0.0, period_s - (time.perf_counter() - loop_start)))
        finally:
            if loop_samples:
                late = sum(1 for sample in loop_samples if sample > period_s * 1000.0)
                logger.info(
                    "summary  ticks=%d @ %dfps  frame %s  infer n=%d %s  late=%d",
                    len(loop_samples),
                    opt.fps,
                    format_ms_stats(loop_samples),
                    len(infer_samples),
                    format_ms_stats(infer_samples),
                    late,
                )
            policy.close()
            robot.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
