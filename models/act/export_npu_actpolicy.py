#!/usr/bin/env python3
"""Export a supported LeRobot ACT checkpoint to validated MES20 NPU subgraphs.

This command is intentionally strict: an unreadable/mismatched dataset or a
failed numerical comparison is an error, never a warning followed by success.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time
from pathlib import Path

import einops
import numpy as np
import torch
import torch.nn as nn

SCHEMA_VERSION = 1
VISION_NAME = "NPU_ACTPolicy_VisionEncoder"
TRANSFORMER_NAME = "NPU_ACTPolicy_TransformerLayers"
SUPPORTED_BACKBONE = "resnet18"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _camera_slug(key):
    slug = key.rsplit(".", 1)[-1].strip()
    if not slug or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in slug):
        raise ValueError(f"camera key has an unsafe slug: {key!r}")
    return slug


def inspect_act_config(config):
    errors = []
    if config.get("type") != "act":
        errors.append(f"policy type must be 'act', got {config.get('type')!r}")
    if config.get("vision_backbone") != SUPPORTED_BACKBONE:
        errors.append(f"vision_backbone must be {SUPPORTED_BACKBONE!r}")
    if int(config.get("n_obs_steps", 1)) != 1:
        errors.append("n_obs_steps must be 1")
    if config.get("temporal_ensemble_coeff") is not None:
        errors.append("temporal ensemble is not supported by the NPU queue runtime")

    inputs = config.get("input_features") or {}
    outputs = config.get("output_features") or {}
    cameras = [(key, value) for key, value in inputs.items() if value.get("type") == "VISUAL"]
    states = [(key, value) for key, value in inputs.items() if value.get("type") == "STATE"]
    env_states = [(key, value) for key, value in inputs.items() if value.get("type") in {"ENV", "ENV_STATE"}]
    actions = [(key, value) for key, value in outputs.items() if value.get("type") == "ACTION"]
    if not 1 <= len(cameras) <= 2:
        errors.append(f"exactly one or two cameras are supported, got {len(cameras)}")
    if len(states) != 1:
        errors.append(f"exactly one robot state input is required, got {len(states)}")
    if env_states:
        errors.append("environment state input is not supported")
    if len(actions) != 1:
        errors.append(f"exactly one action output is required, got {len(actions)}")

    camera_specs = []
    camera_shapes = set()
    slugs = set()
    for key, feature in cameras:
        shape = tuple(int(x) for x in feature.get("shape", []))
        if len(shape) != 3 or shape[0] != 3 or min(shape, default=0) <= 0:
            errors.append(f"camera {key!r} must use CHW shape [3,H,W], got {shape}")
            continue
        slug = _camera_slug(key)
        if slug in slugs:
            errors.append(f"duplicate camera slug {slug!r}")
        slugs.add(slug)
        camera_shapes.add(shape)
        camera_specs.append({"key": key, "slug": slug, "shape": list(shape), "color_mode": "RGB"})
    if len(camera_shapes) > 1:
        errors.append("all cameras in one model must have the same resolution")

    chunk = int(config.get("chunk_size", 0))
    action_steps = int(config.get("n_action_steps", 0))
    if chunk <= 0 or not 1 <= action_steps <= chunk:
        errors.append(f"invalid chunk_size/n_action_steps: {chunk}/{action_steps}")
    if errors:
        raise ValueError("unsupported ACT configuration:\n- " + "\n- ".join(errors))

    state_key, state_feature = states[0]
    action_key, action_feature = actions[0]
    state_shape = [int(x) for x in state_feature["shape"]]
    action_shape = [int(x) for x in action_feature["shape"]]
    if len(state_shape) != 1 or len(action_shape) != 1:
        raise ValueError("state and action features must be one-dimensional")
    if state_shape[0] <= 0 or action_shape[0] <= 0:
        raise ValueError("state and action dimensions must be positive")
    return {
        "cameras": camera_specs,
        "state": {"key": state_key, "dim": state_shape[0]},
        "action": {"key": action_key, "dim": action_shape[0]},
        "chunk_size": chunk,
        "n_action_steps": action_steps,
        "architecture": {
            "vision_backbone": config["vision_backbone"],
            "dim_model": int(config["dim_model"]),
            "latent_dim": int(config["latent_dim"]),
            "n_encoder_layers": int(config["n_encoder_layers"]),
            "n_decoder_layers": int(config["n_decoder_layers"]),
        },
    }


def find_checkpoint_stats_files(model_dir):
    model_dir = Path(model_dir)
    pre_hits = sorted(model_dir.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))
    post_hits = sorted(model_dir.glob("policy_postprocessor_step_*_unnormalizer_processor.safetensors"))
    if not pre_hits:
        raise FileNotFoundError(f"no normalizer safetensors under {model_dir}")
    if not post_hits:
        raise FileNotFoundError(f"no unnormalizer safetensors under {model_dir}")
    return pre_hits[0], post_hits[0]


class VisionEncoder(nn.Module):
    """Shared ACT image backbone and projection, returning batch-first tokens."""

    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.proj = model.encoder_img_feat_input_proj

    def forward(self, image):
        feature = self.backbone(image)["feature_map"]
        feature = self.proj(feature)
        return einops.rearrange(feature, "b c h w -> b (h w) c")


class TransformerLayers(nn.Module):
    """ACT inference transformer after all camera tokens have been concatenated."""

    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.config = config

    def forward(self, camera_tokens_bf, state, camera_position):
        model, config = self.model, self.config
        camera_tokens = camera_tokens_bf.transpose(0, 1)
        latent = torch.zeros((1, config.latent_dim), dtype=camera_tokens.dtype)
        encoder_tokens = [model.encoder_latent_input_proj(latent)]
        if config.robot_state_feature:
            encoder_tokens.append(model.encoder_robot_state_input_proj(state))
        encoder_tokens = torch.stack(encoder_tokens, axis=0)
        encoder_tokens = torch.cat([encoder_tokens, camera_tokens], axis=0)
        encoder_position = model.encoder_1d_feature_pos_embed.weight.unsqueeze(1)
        encoder_position = torch.cat([encoder_position, camera_position], axis=0)
        encoder_output = model.encoder(encoder_tokens, pos_embed=encoder_position)
        decoder_input = torch.zeros(
            (config.chunk_size, 1, config.dim_model), dtype=encoder_position.dtype
        )
        decoder_output = model.decoder(
            decoder_input,
            encoder_output,
            encoder_pos_embed=encoder_position,
            decoder_pos_embed=model.decoder_pos_embed.weight.unsqueeze(1),
        )
        return model.action_head(decoder_output.transpose(0, 1))


class FixedTransformerLayers(nn.Module):
    def __init__(self, transformer, camera_position):
        super().__init__()
        self.transformer = transformer
        self.register_buffer("camera_position", camera_position)

    def forward(self, camera_tokens, state):
        return self.transformer(camera_tokens, state, self.camera_position)


def _load_export_config(path: str | Path) -> dict:
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"export config must be a mapping: {path}")
    dataset = data.get("dataset") or {}
    return {
        "act_path": data.get("act_path"),
        "dataset_root": dataset.get("root"),
        "dataset_repo": dataset.get("repo_id") if dataset.get("repo_id") not in {None, "dummy/dataset", "local/dataset"} else None,
        "dataset_revision": dataset.get("revision"),
        "dataset_cache": dataset.get("cache"),
        "dataset_episodes": dataset.get("episodes"),
        "out": data.get("export_path") or data.get("out") or "npu_export_output",
        "model_id": data.get("model_id"),
        "cal_num": data.get("cal_num", 200),
        "reference_num": data.get("reference_num", 5),
        "onnx_sim": data.get("onnx_sim", True),
    }


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", help="YAML config for export")
    pre_args, _ = pre.parse_known_args()
    defaults = _load_export_config(pre_args.config) if pre_args.config else {}

    parser = argparse.ArgumentParser(description="Export ACT checkpoint to ONNX for MES20 NPU.")
    parser.add_argument("--config", help="YAML config (npu_export_config.yaml)")
    parser.add_argument("--act-path", default=defaults.get("act_path"), help="LeRobot pretrained_model directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset-root", default=defaults.get("dataset_root"), help="local LeRobot dataset root")
    source.add_argument("--dataset-repo", default=defaults.get("dataset_repo"), help="Hugging Face dataset repo_id")
    parser.add_argument("--dataset-revision", default=defaults.get("dataset_revision"))
    parser.add_argument("--dataset-cache", default=defaults.get("dataset_cache"))
    parser.add_argument("--dataset-episodes", default=defaults.get("dataset_episodes"))
    parser.add_argument("--export-path", "--out", dest="out", default=defaults.get("out") or "npu_export_output")
    parser.add_argument("--model-id", default=defaults.get("model_id"))
    parser.add_argument("--cal-num", type=int, default=int(defaults.get("cal_num") or 200))
    parser.add_argument("--reference-num", type=int, default=int(defaults.get("reference_num") or 5))
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--max-onnx-error", type=float, default=1e-4)
    parser.add_argument("--no-sim", action="store_true")
    args = parser.parse_args()
    if not args.no_sim:
        args.no_sim = not defaults.get("onnx_sim", True)
    if not args.act_path:
        parser.error("--act-path is required (or set act_path in --config)")
    if bool(args.dataset_root) == bool(args.dataset_repo):
        parser.error("provide exactly one of --dataset-root or --dataset-repo")
    return args


def write_build_script(output: Path) -> None:
    """Drop compile_act_nbg.py + build_all.sh into the export dir."""
    compile_src = Path(__file__).resolve().with_name("compile_act_nbg.py")
    shutil.copy2(compile_src, output / "compile_act_nbg.py")
    script = output / "build_all.sh"
    script.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
# Generated by export_npu_actpolicy.py
# Run this INSIDE the taNNTC Docker image, with this directory mounted at /home.
export VIVANTE_SDK_DIR=/usr/src/vSimulator/x86_64_linux
export LD_LIBRARY_PATH=$VIVANTE_SDK_DIR/lib:${LD_LIBRARY_PATH:-}
cd /home
python3 compile_act_nbg.py
""",
        encoding="utf-8",
    )
    script.chmod(0o755)


def load_dataset(args):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    episodes = None
    if args.dataset_episodes:
        try:
            episodes = [int(item.strip()) for item in args.dataset_episodes.split(",")]
        except ValueError as exc:
            raise ValueError("--dataset-episodes must contain comma-separated integers") from exc
        if not episodes or any(index < 0 for index in episodes) or len(set(episodes)) != len(episodes):
            raise ValueError("--dataset-episodes must contain unique non-negative indices")

    if args.dataset_root:
        root = Path(args.dataset_root).expanduser().resolve()
        if not (root / "meta" / "info.json").is_file():
            raise ValueError(f"not a LeRobot dataset root: {root}")
        return LeRobotDataset(repo_id="local/act_calibration", root=root, episodes=episodes), {
            "kind": "local",
            "root": str(root),
            "episodes": episodes,
        }
    cache = Path(args.dataset_cache).expanduser().resolve() if args.dataset_cache else None
    dataset = LeRobotDataset(
        repo_id=args.dataset_repo,
        root=cache,
        revision=args.dataset_revision,
        episodes=episodes,
    )
    return dataset, {
        "kind": "huggingface",
        "repo_id": args.dataset_repo,
        "revision": args.dataset_revision,
        "resolved_root": str(dataset.root),
        "episodes": episodes,
    }


def normalize_sample(item, interface, image_mean, image_std, state_mean, state_std):
    images: dict[str, torch.Tensor] = {}
    for camera in interface["cameras"]:
        key, slug = camera["key"], camera["slug"]
        if key not in item:
            raise KeyError(f"dataset sample is missing camera feature {key!r}")
        image = item[key].unsqueeze(0).float()
        if image.ndim != 4 or list(image.shape[1:]) != camera["shape"]:
            raise ValueError(
                f"dataset camera {key!r} shape {tuple(image.shape[1:])} does not match model {camera['shape']}"
            )
        if image.max() > 1.5:
            image = image / 255.0
        images[slug] = (image - image_mean[slug]) / image_std[slug]
    state_key = interface["state"]["key"]
    if state_key not in item:
        raise KeyError(f"dataset sample is missing state feature {state_key!r}")
    state = item[state_key].unsqueeze(0).float()
    if state.shape != state_mean.shape:
        raise ValueError(f"dataset state shape {tuple(state.shape)} does not match model {tuple(state_mean.shape)}")
    return images, (state - state_mean) / state_std


def export_calibration(
    dataset,
    indices,
    interface,
    encoder,
    image_mean,
    image_std,
    state_mean,
    state_std,
    vision_calibration,
    transformer_calibration,
):
    for sample_number, dataset_index in enumerate(indices):
        images, state = normalize_sample(
            dataset[int(dataset_index)], interface, image_mean, image_std, state_mean, state_std
        )
        tokens = []
        with torch.no_grad():
            for camera in interface["cameras"]:
                slug = camera["slug"]
                image = images[slug]
                image.numpy().astype(np.float32).tofile(
                    vision_calibration / f"{sample_number:04d}_{slug}.bin"
                )
                tokens.append(encoder(image))
            all_tokens = torch.cat(tokens, dim=1)
        all_tokens.numpy().astype(np.float32).tofile(
            transformer_calibration / f"{sample_number:04d}_camtokens.bin"
        )
        state.numpy().astype(np.float32).tofile(
            transformer_calibration / f"{sample_number:04d}_state.bin"
        )


def validate_onnx(
    dataset,
    indices,
    policy,
    interface,
    image_mean,
    image_std,
    state_mean,
    state_std,
    vision_onnx,
    transformer_onnx,
    reference_dir,
    max_error,
):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    vision = ort.InferenceSession(str(vision_onnx), options, providers=["CPUExecutionProvider"])
    transformer = ort.InferenceSession(
        str(transformer_onnx), options, providers=["CPUExecutionProvider"]
    )
    samples = []
    global_max = 0.0
    mean_errors = []
    for number, dataset_index in enumerate(indices):
        images, state = normalize_sample(
            dataset[int(dataset_index)], interface, image_mean, image_std, state_mean, state_std
        )
        batch = {interface["state"]["key"]: state}
        batch.update({camera["key"]: images[camera["slug"]] for camera in interface["cameras"]})
        with torch.no_grad():
            torch_actions = policy.predict_action_chunk(batch).cpu().numpy()
        token_arrays = [
            vision.run(None, {"image": images[camera["slug"]].numpy()})[0]
            for camera in interface["cameras"]
        ]
        all_tokens = np.ascontiguousarray(np.concatenate(token_arrays, axis=1))
        onnx_actions = transformer.run(
            None, {"cam_tokens": all_tokens, "state": state.numpy()}
        )[0]
        difference = np.abs(torch_actions - onnx_actions)
        sample_max = float(difference.max())
        sample_mean = float(difference.mean())
        global_max = max(global_max, sample_max)
        mean_errors.append(sample_mean)
        payload = {
            "state": state.numpy().astype(np.float32),
            "camera_tokens_onnx": all_tokens.astype(np.float32),
            "actions_torch": torch_actions.astype(np.float32),
            "actions_onnx": onnx_actions.astype(np.float32),
        }
        for camera in interface["cameras"]:
            payload[f"image_{camera['slug']}"] = images[camera["slug"]].numpy().astype(np.float32)
        np.savez_compressed(reference_dir / f"sample_{number:03d}.npz", **payload)
        samples.append(
            {"dataset_index": int(dataset_index), "max_abs_error": sample_max, "mean_abs_error": sample_mean}
        )
    report = {
        "passed": global_max <= max_error,
        "threshold_max_abs_error": max_error,
        "max_abs_error": global_max,
        "mean_abs_error": float(np.mean(mean_errors)),
        "samples": samples,
    }
    if not report["passed"]:
        raise RuntimeError(
            f"PyTorch/ONNX validation failed: max error {global_max:.6g} > {max_error:.6g}"
        )
    return report


def main() -> int:
    args = parse_args()
    if args.cal_num <= 0 or args.reference_num <= 0:
        raise ValueError("--cal-num and --reference-num must be positive")
    if args.opset != 18:
        raise ValueError("this validated toolchain requires --opset 18")

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from safetensors.torch import load_file
    import onnx

    started = time.time()
    model_dir = Path(args.act_path).expanduser().resolve()
    config_path = model_dir / "config.json"
    weights_path = model_dir / "model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise ValueError(f"not a pretrained_model directory: {model_dir}")
    config_json = load_json(config_path)
    interface = inspect_act_config(config_json)
    model_id = args.model_id or model_dir.parent.name.replace(" ", "_")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", model_id):
        raise ValueError("model_id may contain only letters, digits, '_', '-', and '.'")

    output = Path(args.out).expanduser().resolve()
    vision_dir = output / VISION_NAME
    transformer_dir = output / TRANSFORMER_NAME
    params_dir = output / "params"
    reports_dir = output / "reports"
    reference_dir = output / "reference"
    for directory in (
        vision_dir / "calib",
        transformer_dir / "calib",
        params_dir,
        reports_dir,
        reference_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    # These are generated, model-specific inputs. Remove only known generated
    # files so a resumed export cannot silently mix different sample counts.
    for pattern_root, patterns in (
        (vision_dir / "calib", ("*.bin",)),
        (transformer_dir / "calib", ("*.bin",)),
        (reference_dir, ("sample_*.npz",)),
    ):
        for pattern in patterns:
            for stale in pattern_root.glob(pattern):
                stale.unlink()

    print(f"[inspect] model={model_id} cameras={[x['key'] for x in interface['cameras']]}")
    dataset, dataset_source = load_dataset(args)
    if len(dataset) == 0:
        raise ValueError("calibration dataset is empty")
    dataset_features = getattr(dataset.meta, "info", {}).get("features", {})
    for logical_name in ("state", "action"):
        feature_key = interface[logical_name]["key"]
        names = (dataset_features.get(feature_key) or {}).get("names")
        if names is not None:
            if len(names) != interface[logical_name]["dim"]:
                raise ValueError(f"dataset {feature_key} names do not match model dimension")
            interface[logical_name]["names"] = list(names)
    calibration_count = min(args.cal_num, len(dataset))
    reference_count = min(args.reference_num, len(dataset))
    calibration_indices = np.linspace(0, len(dataset) - 1, calibration_count, dtype=int)
    reference_indices = np.linspace(0, len(dataset) - 1, reference_count, dtype=int)

    # The checkpoint contains the complete backbone. Disable torchvision's
    # initialization download before loading it so local conversion is truly
    # offline and deterministic.
    policy_config = PreTrainedConfig.from_pretrained(model_dir)
    if not isinstance(policy_config, ACTConfig):
        raise TypeError(f"checkpoint resolved to {type(policy_config).__name__}, expected ACTConfig")
    policy_config.pretrained_backbone_weights = None
    policy = ACTPolicy.from_pretrained(model_dir, config=policy_config, strict=True).cpu().eval()
    model = policy.model
    pre_path, post_path = find_checkpoint_stats_files(model_dir)
    pre = load_file(str(pre_path))
    post = load_file(str(post_path))
    state_key = interface["state"]["key"]
    state_mean = pre[f"{state_key}.mean"].float().cpu().reshape(1, -1)
    state_std = pre[f"{state_key}.std"].float().cpu().reshape(1, -1)
    action_mean = post["action.mean"].float().cpu().numpy()
    action_std = post["action.std"].float().cpu().numpy()
    if torch.any(state_std <= 0) or np.any(action_std <= 0):
        raise ValueError("state/action normalization std must be positive")
    np.save(params_dir / "state_mean.npy", state_mean.numpy().reshape(-1))
    np.save(params_dir / "state_std.npy", state_std.numpy().reshape(-1))
    np.save(params_dir / "action_mean.npy", action_mean)
    np.save(params_dir / "action_std.npy", action_std)

    image_mean: dict[str, torch.Tensor] = {}
    image_std: dict[str, torch.Tensor] = {}
    camera_lines = []
    for camera in interface["cameras"]:
        key, slug = camera["key"], camera["slug"]
        mean = pre[f"{key}.mean"].float().cpu().reshape(1, 3, 1, 1)
        std = pre[f"{key}.std"].float().cpu().reshape(1, 3, 1, 1)
        if torch.any(std <= 0):
            raise ValueError(f"camera normalization std must be positive: {key}")
        image_mean[slug], image_std[slug] = mean, std
        np.save(params_dir / f"img_mean_{slug}.npy", mean.numpy().reshape(3, 1, 1))
        np.save(params_dir / f"img_std_{slug}.npy", std.numpy().reshape(3, 1, 1))
        camera_lines.append(f"{key}\t{slug}")
    (params_dir / "cameras.txt").write_text("\n".join(camera_lines) + "\n", encoding="utf-8")

    channels, height, width = interface["cameras"][0]["shape"]
    dummy_image = torch.rand(1, channels, height, width)
    encoder = VisionEncoder(model).eval()
    with torch.no_grad():
        one_camera_tokens = encoder(dummy_image)
        feature = model.backbone(dummy_image)["feature_map"]
        one_camera_position = model.encoder_cam_feat_pos_embed(feature).to(dtype=feature.dtype)
        one_camera_position = einops.rearrange(one_camera_position, "b c h w -> (h w) b c")
    camera_tokens = torch.cat([one_camera_tokens] * len(interface["cameras"]), dim=1)
    camera_position = torch.cat([one_camera_position] * len(interface["cameras"]), dim=0)
    transformer = FixedTransformerLayers(
        TransformerLayers(model, policy.config).eval(), camera_position
    ).eval()
    dummy_state = torch.rand(1, interface["state"]["dim"])

    vision_onnx = vision_dir / f"{VISION_NAME}.onnx"
    transformer_onnx = transformer_dir / f"{TRANSFORMER_NAME}.onnx"
    torch.onnx.export(
        encoder,
        (dummy_image,),
        vision_onnx,
        opset_version=args.opset,
        input_names=["image"],
        output_names=["cam_tokens"],
        dynamic_axes=None,
    )
    torch.onnx.export(
        transformer,
        (camera_tokens, dummy_state),
        transformer_onnx,
        opset_version=args.opset,
        input_names=["cam_tokens", "state"],
        output_names=["actions"],
        dynamic_axes=None,
    )
    if not args.no_sim:
        try:
            from onnxsim import simplify
            for path in (vision_onnx, transformer_onnx):
                simplified, ok = simplify(onnx.load(path, load_external_data=True))
                if not ok:
                    raise RuntimeError(f"onnxsim validation failed for {path.name}")
                onnx.save(simplified, path)
        except Exception as exc:
            print(f"[onnxsim] warning: keeping unsimplified models: {exc}", file=sys.stderr)
    for path in (vision_onnx, transformer_onnx):
        graph = onnx.load(path, load_external_data=True)
        onnx.checker.check_model(graph)
        versions = [item.version for item in graph.opset_import if item.domain in {"", "ai.onnx"}]
        if versions != [18]:
            raise RuntimeError(f"unexpected ONNX opset for {path.name}: {versions}")

    print(f"[calibration] exporting {calibration_count} samples")
    export_calibration(
        dataset,
        calibration_indices,
        interface,
        encoder,
        image_mean,
        image_std,
        state_mean,
        state_std,
        vision_dir / "calib",
        transformer_dir / "calib",
    )
    onnx_report = validate_onnx(
        dataset,
        reference_indices,
        policy,
        interface,
        image_mean,
        image_std,
        state_mean,
        state_std,
        vision_onnx,
        transformer_onnx,
        reference_dir,
        args.max_onnx_error,
    )
    write_json(reports_dir / "onnx_validation.json", onnx_report)

    model_interface = dict(interface)
    model_interface["token_shape_per_camera"] = [
        1,
        int(one_camera_tokens.shape[1]),
        int(one_camera_tokens.shape[2]),
    ]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model_id": model_id,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "onnx_validated",
        "model": model_interface,
        "source": {
            "pretrained_model": str(model_dir),
            "config_sha256": sha256_file(config_path),
            "weights_sha256": sha256_file(weights_path),
            "preprocessor_sha256": sha256_file(pre_path),
            "postprocessor_sha256": sha256_file(post_path),
        },
        "calibration": {
            **dataset_source,
            "dataset_length": len(dataset),
            "sample_count": calibration_count,
            "indices_sha256": __import__("hashlib").sha256(calibration_indices.tobytes()).hexdigest(),
        },
        "onnx": {
            "opset": 18,
            "vision": {"input": [1, channels, height, width], "output": list(one_camera_tokens.shape)},
            "transformer": {
                "inputs": [list(camera_tokens.shape), [1, interface["state"]["dim"]]],
                "output": [1, interface["chunk_size"], interface["action"]["dim"]],
            },
            "validation": onnx_report,
        },
        "npu": {"target": "VIP9200O_PID0X10000049", "vision_precision": "int8", "transformer_precision": "float16"},
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnx": onnx.__version__,
        },
        "files": {},
        "elapsed_seconds": round(time.time() - started, 3),
    }
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "manifest.json" and "calib" not in path.parts:
            relative = str(path.relative_to(output))
            manifest["files"][relative] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
    write_json(output / "manifest.json", manifest)
    write_json(reports_dir / "inspect.json", {"passed": True, "model": model_interface, "source": manifest["source"]})
    write_build_script(output)
    print(f"[done] ONNX export and validation passed: {output}")
    print(f"[accuracy] max_abs_error={onnx_report['max_abs_error']:.6g}")
    print(f"[next] docker: bash {output / 'build_all.sh'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
