English | [简体中文](./README_CN.md)

# MES20 LeRobot Tools

Deploy Hugging Face LeRobot policies to **MES20-16A** (RISC-V64, VIP9200 NPU).

| Policy | What this repo provides | Guide |
| --- | --- | --- |
| ACT | ONNX export, VIP9200 NBG compile, SO101 on-board control | [ACT guide](./models/act/README.md) |

```text
models/ta_runtime.py        # shared NPU runtime
models/act/                 # ACT implementation
export_npu_actpolicy.py     # compatibility launcher
npu_control_robot.py        # compatibility launcher
npu_export_config.yaml
```

Root scripts are launchers only. Full workflow: [doc/WORKFLOW_GUIDE_CN.md](./doc/WORKFLOW_GUIDE_CN.md).
