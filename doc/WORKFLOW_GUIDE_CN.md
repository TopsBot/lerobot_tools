[English](./WORKFLOW_GUIDE_EN.md) | 简体中文
# LeRobot + MES20 ACT 流程说明

公开发布流程：**导出 → Docker 编译 → 手动拷贝 → 板端运行**。

## 1. 目录

```text
lerobot_tools/
├── export_npu_actpolicy.py     # 开发机入口：转发到 models/act 导出脚本
├── npu_control_robot.py        # 板端入口：转发到 models/act 控臂脚本
├── npu_export_config.yaml      # 导出配置：checkpoint、数据集、输出目录
└── models/
   ├── ta_runtime.py            # 通用 NPU 运行时：封装 libta_runtime.so
   └── act/
      ├── export_npu_actpolicy.py  # ACT 导出：checkpoint → ONNX、校准数据、build_all.sh
      ├── compile_act_nbg.py       # ACT 专用编译：ONNX → NBG（由 build_all.sh 调用）
      └── npu_control_robot.py     # ACT 板端控臂：加载 NBG，控制 SO101
```

根目录两个 `.py` 只做转发。`ta_runtime.py` 是通用接口；ACT 实现在 `models/act/`。

## 2. 环境分工

- 开发机：训练、导出 ONNX、在 taNNTC Docker 里编译 NBG
- MES20 板端：标定、采集、最终 NPU 推理

标定、采集、训练命令沿用 Hugging Face LeRobot 官方命令，本仓库只维护导出、编译辅助和板端控臂。

## 3. 导出

下面以双摄任务 `my_grasp_block` 为例。yaml 里是占位路径，命令行覆盖成真实路径：

```bash
cd lerobot_tools
python export_npu_actpolicy.py \
  --config npu_export_config.yaml \
  --act-path /home/user/act_jobs/my_grasp_block/output/train/checkpoints/010000/pretrained_model \
  --dataset-root /home/user/act_jobs/my_grasp_block/input/dataset \
  --export-path /home/user/act_jobs/my_grasp_block/output/output_010000 \
  --model-id my_grasp_block
```

导出完成后会生成：

```text
export_path/
├── NPU_ACTPolicy_VisionEncoder/
├── NPU_ACTPolicy_TransformerLayers/
├── params/
├── compile_act_nbg.py
├── build_all.sh
└── manifest.json
```

## 4. 编译 NBG

模型编译必须在 taNNTC Docker 环境中进行：

```bash
OUT=/home/user/act_jobs/my_grasp_block/output/output_010000
IMAGE=harbor.topsfuture.com:9099/mes20/ta-nntc:latest

sudo docker run --rm --network host \
  -v "$OUT:/home" \
  "$IMAGE" \
  bash /home/build_all.sh
```

编译完成后，导出目录下会得到：

```text
nbg/
├── NPU_ACTPolicy_VisionEncoder.nb
└── NPU_ACTPolicy_TransformerLayers.nb
params/
manifest.json
```

`compile_act_nbg.py` 只在 Docker 里跑，不要在宿主机直接执行，也不要拷到板端。

## 5. 拷贝到板端

开发机把模型打成 `tar.gz`，再用 `scp` 传到 MES20：

```bash
cd /home/user/act_jobs/my_grasp_block/output/output_010000
tar czf my_grasp_block.tar.gz nbg params manifest.json
scp my_grasp_block.tar.gz root@<MES20_IP>:/root/ws/npu/models/
scp models/act/npu_control_robot.py models/ta_runtime.py \
  root@<MES20_IP>:/root/ws/npu/bin/
```

第二条 `scp` 在 `lerobot_tools/` 目录下执行。不要拷 `export_npu_actpolicy.py`、`compile_act_nbg.py`、`build_all.sh`。

MES20 上建目录并解压：

```bash
mkdir -p /root/ws/npu/models/my_grasp_block /root/ws/npu/bin
cd /root/ws/npu/models/my_grasp_block
tar xzf ../my_grasp_block.tar.gz
```

## 6. 板端运行

`my_grasp_block` 是双摄模型，相机名必须是 `front` 和 `side`：

```bash
conda activate lerobot
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
cd /root/ws/npu/bin

python npu_control_robot.py \
  --npu-act-path /root/ws/npu/models/my_grasp_block \
  --robot-port /dev/ttyACM0 \
  --camera front=/dev/video0,side=/dev/video8 \
  --fps 30 \
  --inference-time 60
```

其中：

- `--npu-act-path` 指向包含 `nbg/`、`params/`、`manifest.json` 的模型目录
- `--camera-name` / `--camera` 里的相机名，必须和导出时一致
- ACT 一次会输出整段 action chunk，板端按 tick 逐步执行
- NBG 产物文件后缀是 `.nb`
