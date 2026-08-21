#!/usr/bin/env python3
"""Compile ACT ONNX subgraphs to VIP9200 NBG inside taNNTC.

ACT-only: VisionEncoder int8 + TransformerLayers float16.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnx
import yaml


ROOT = Path("/home")
ACUITY = Path("/usr/local/acuity_command_line_tools")
PEGASUS = ["python3", str(ACUITY / "pegasus.py")]
VIV_SDK = Path("/tmp/vivsdk")
VISION = "NPU_ACTPolicy_VisionEncoder"
TRANSFORMER = "NPU_ACTPolicy_TransformerLayers"
QUANTIZERS = {
    "int8": "perchannel_symmetric_affine",
    "uint8": "asymmetric_affine",
    "int16": "dynamic_fixed_point",
    "bf16": "qbfloat16",
}


def run(*args: str, cwd: Path) -> None:
    command = [*PEGASUS, *args]
    print("  $", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def input_shapes(model_path: Path) -> list[list[int]]:
    model = onnx.load(model_path)
    return [
        [dimension.dim_value for dimension in value.type.tensor_type.shape.dim]
        for value in model.graph.input
    ]


def write_dataset(path: Path, values: list[Path]) -> None:
    path.write_text("\n".join(map(str, values)) + "\n", encoding="utf-8")


def bin_to_npy(source: Path, target: Path, shape: list[int]) -> Path:
    np.save(target, np.fromfile(source, dtype=np.float32).reshape(shape))
    return target


def patch_inputmeta(path: Path, datasets: list[tuple[str, list[int]]]) -> None:
    metadata = yaml.safe_load(path.read_text(encoding="utf-8"))
    ports = [
        port
        for database in metadata["input_meta"]["databases"]
        for port in database["ports"]
        if not port.get("redirect_to_output", False)
    ]
    if len(ports) != len(datasets):
        raise ValueError(f"input ports {len(ports)} != datasets {len(datasets)}")

    databases = []
    for port, (dataset, shape) in zip(ports, datasets, strict=True):
        channels = shape[1] if len(shape) >= 2 else 1
        port.update(
            category="undefined",
            dtype="float32",
            layout="nchw",
            shape=shape,
            preprocess={
                "reverse_channel": False,
                "mean": [0.0] * channels,
                "scale": [1.0] * channels,
                "preproc_node_params": {"add_preproc_node": False, "preproc_type": "TENSOR"},
            },
            redirect_to_output=False,
        )
        databases.append({"path": dataset, "type": "TEXT", "ports": [port]})
    metadata["input_meta"]["databases"] = databases
    path.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")


def import_model(name: str, workdir: Path, datasets: list[tuple[str, list[int]]]) -> None:
    run(
        "import",
        "onnx",
        "--model",
        f"{name}.onnx",
        "--output-model",
        f"{name}.json",
        "--output-data",
        f"{name}.data",
        cwd=workdir,
    )
    run(
        "generate",
        "inputmeta",
        "--model",
        f"{name}.json",
        "--input-meta-output",
        f"{name}_inputmeta.yml",
        cwd=workdir,
    )
    patch_inputmeta(workdir / f"{name}_inputmeta.yml", datasets)


def export_nbg(name: str, workdir: Path, precision: str) -> None:
    quantized: list[str] = []
    if precision != "float16":
        quantizer = QUANTIZERS.get(precision)
        if quantizer is None:
            raise ValueError(f"unsupported precision: {precision}")
        run(
            "quantize",
            "--model",
            f"{name}.json",
            "--model-data",
            f"{name}.data",
            "--batch-size",
            "1",
            "--device",
            "CPU",
            "--with-input-meta",
            f"{name}_inputmeta.yml",
            "--rebuild",
            "--iterations",
            "1",
            "--model-quantize",
            f"{name}_{precision}.quantize",
            "--quantizer",
            quantizer,
            "--qtype",
            precision,
            cwd=workdir,
        )
        quantized = ["--model-quantize", f"{name}_{precision}.quantize", "--dtype", "quantized"]
    else:
        quantized = ["--dtype", "float16"]

    run(
        "export",
        "ovxlib",
        "--model",
        f"{name}.json",
        "--model-data",
        f"{name}.data",
        *quantized,
        "--target-ide-project",
        "linux64",
        "--with-input-meta",
        f"{name}_inputmeta.yml",
        "--output-path",
        str(workdir / "nbg_ovx"),
        "--pack-nbg-unify",
        "--viv-sdk",
        str(VIV_SDK),
        "--optimize",
        "VIP9200O_PID0X10000049",
        cwd=workdir,
    )
    candidates = [
        workdir / f"{name}_nbg_unify/network_binary.nb",
        ROOT / f"{name}_nbg_unify/network_binary.nb",
        workdir / "network_binary.nb",
    ]
    source = next((path for path in candidates if path.is_file() and path.stat().st_size), None)
    if source is None:
        raise FileNotFoundError(f"no network_binary.nb produced for {name}")
    destination = ROOT / "nbg_output" / f"{name}.nb"
    destination.parent.mkdir(exist_ok=True)
    shutil.copy2(source, destination)
    print(f"  [nbg] {destination.name} ({destination.stat().st_size // 1024} KB)")


def compile_vision() -> None:
    workdir = ROOT / VISION
    shape = input_shapes(workdir / f"{VISION}.onnx")[0]
    output = workdir / "calib_npy"
    output.mkdir(exist_ok=True)
    samples = [
        bin_to_npy(source, output / f"{index:04d}.npy", shape)
        for index, source in enumerate(sorted((workdir / "calib").glob("*.bin")))
    ]
    if not samples:
        raise ValueError("VisionEncoder calibration set is empty")
    write_dataset(workdir / "dataset.txt", samples)
    import_model(VISION, workdir, [("dataset.txt", shape)])
    export_nbg(VISION, workdir, os.getenv("VISION_QTYPE", os.getenv("QTYPE", "int8")))


def compile_transformer() -> None:
    workdir = ROOT / TRANSFORMER
    token_shape, state_shape = input_shapes(workdir / f"{TRANSFORMER}.onnx")
    output = workdir / "calib_npy"
    output.mkdir(exist_ok=True)
    token_samples, state_samples = [], []
    for index, token_bin in enumerate(sorted((workdir / "calib").glob("*_camtokens.bin"))):
        state_bin = Path(str(token_bin).replace("_camtokens.bin", "_state.bin"))
        if not state_bin.is_file():
            raise FileNotFoundError(f"missing paired state calibration file: {state_bin}")
        token_samples.append(bin_to_npy(token_bin, output / f"{index:04d}_cam.npy", token_shape))
        state_samples.append(bin_to_npy(state_bin, output / f"{index:04d}_state.npy", state_shape))
    if not token_samples:
        raise ValueError("TransformerLayers calibration set is empty")
    write_dataset(workdir / "dataset_cam.txt", token_samples)
    write_dataset(workdir / "dataset_state.txt", state_samples)
    import_model(
        TRANSFORMER,
        workdir,
        [("dataset_cam.txt", token_shape), ("dataset_state.txt", state_shape)],
    )
    export_nbg(TRANSFORMER, workdir, os.getenv("TRANSF_QTYPE", "float16"))


def main() -> None:
    (VIV_SDK / "prebuilt-sdk").mkdir(parents=True, exist_ok=True)
    sdk_link = VIV_SDK / "prebuilt-sdk/x86_64_linux"
    if not sdk_link.exists():
        sdk_link.symlink_to("/usr/src/vSimulator/x86_64_linux")
    only = os.getenv("ONLY", "")
    if only != "transformer":
        compile_vision()
    if only != "vision":
        compile_transformer()
    shutil.copytree(ROOT / "params", ROOT / "nbg_output/params", dirs_exist_ok=True)
    nbg_dir = ROOT / "nbg"
    nbg_dir.mkdir(exist_ok=True)
    for name in (VISION, TRANSFORMER):
        source = ROOT / "nbg_output" / f"{name}.nb"
        if source.is_file() and source.stat().st_size:
            shutil.copy2(source, nbg_dir / f"{name}.nb")
    print("\n[done] NBG output in /home/nbg and /home/nbg_output")


if __name__ == "__main__":
    main()
