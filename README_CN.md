[English](./README.md) | 简体中文

# MES20 LeRobot Tools

把 [Hugging Face LeRobot](https://github.com/huggingface/lerobot) 训练的策略部署到 **MES20-16A**（RISC-V64，VIP9200 NPU）。仓库只维护导出、编译辅助和板端控臂；标定、采集、训练用 LeRobot 官方命令。

当前维护一套面向 MES20 的 Policy：

| Policy | 仓库提供的能力 | 使用文档 |
| --- | --- | --- |
| ACT | ONNX 导出、VIP9200 NBG 编译、SO101 板端控臂 | [ACT 使用说明](./models/act/README_CN.md) |

## 仓库结构

```text
models/
├─ ta_runtime.py   # 通用 NPU 运行时
└─ act/            # ACT 实现与使用文档
doc/          # 公共流程文档
export_npu_actpolicy.py    # 兼容入口
npu_control_robot.py       # 兼容入口
npu_export_config.yaml     # 导出配置
```

根目录的两个 `.py` 只做转发。新增模型代码放在 `models/<policy>/`。

不提交 checkpoint、ONNX、NBG、数据集、校准样本。全流程见 [doc/WORKFLOW_GUIDE_CN.md](./doc/WORKFLOW_GUIDE_CN.md)。
