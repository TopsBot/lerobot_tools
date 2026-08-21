[English](./README.md) | 简体中文

# MES20 上的 ACT Policy

ACT 的公开流程为：**导出 ONNX → Docker 编译 NBG → 手动拷板端 → 运行控臂**。  
完整公共流程见 [../../doc/WORKFLOW_GUIDE_CN.md](../../doc/WORKFLOW_GUIDE_CN.md)。

## 目录

- `models/act/export_npu_actpolicy.py`：ACT 正式导出
- `models/act/compile_act_nbg.py`：ACT 专用，Docker 内 ONNX → NBG
- `models/act/npu_control_robot.py`：ACT 板端控臂
- `models/ta_runtime.py`：通用 NPU 运行时，供板端加载 `.nb`

根目录 `export_npu_actpolicy.py` / `npu_control_robot.py` 只是兼容入口。

## 最短使用流程

下面以板端已有的双摄模型 `my_grasp_block` 为例。它有 `front` + `side` 两路相机，对应 `/dev/video0` 和 `/dev/video8`。

1. 开发机导出：

```bash
cd lerobot_tools
python export_npu_actpolicy.py \
  --config npu_export_config.yaml \
  --act-path /home/user/act_jobs/my_grasp_block/output/train/checkpoints/010000/pretrained_model \
  --dataset-root /home/user/act_jobs/my_grasp_block/input/dataset \
  --export-path /home/user/act_jobs/my_grasp_block/output/output_010000 \
  --model-id my_grasp_block
```

2. Docker 编译：

```bash
OUT=/home/user/act_jobs/my_grasp_block/output/output_010000
IMAGE=harbor.topsfuture.com:9099/mes20/ta-nntc:latest

docker run --rm --network host \
  -v "$OUT:/home" \
  "$IMAGE" \
  bash /home/build_all.sh
```

3. 拷到板端：

开发机打包并 `scp`：

```bash
cd /home/user/act_jobs/my_grasp_block/output/output_010000
tar czf my_grasp_block.tar.gz nbg params manifest.json
scp my_grasp_block.tar.gz root@<MES20_IP>:/root/ws/npu/models/
scp models/act/npu_control_robot.py models/ta_runtime.py \
  root@<MES20_IP>:/root/ws/npu/bin/
```

第二条 `scp` 在 `lerobot_tools/` 目录下执行。

MES20 上建目录并解压：

```bash
mkdir -p /root/ws/npu/models/my_grasp_block /root/ws/npu/bin
cd /root/ws/npu/models/my_grasp_block
tar xzf ../my_grasp_block.tar.gz
```

4. 板端运行：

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

## 说明

- 流程和目录统一称 **NBG**；产物文件后缀是 `.nb`
- `compile_act_nbg.py` 不拷板端，只在 taNNTC Docker 内运行
- 板端模型目录必须包含 `nbg/`、`params/`、`manifest.json`
