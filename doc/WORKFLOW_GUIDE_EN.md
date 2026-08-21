English | [简体中文](./WORKFLOW_GUIDE_CN.md)

# MES20 ACT workflow

Chinese guide is the source of truth: [WORKFLOW_GUIDE_CN.md](./WORKFLOW_GUIDE_CN.md). Four steps: export, compile in Docker, copy by hand, then control.

```bash
python export_npu_actpolicy.py \
  --config npu_export_config.yaml \
  --act-path /home/user/act_jobs/my_grasp_block/output/train/checkpoints/010000/pretrained_model \
  --dataset-root /home/user/act_jobs/my_grasp_block/input/dataset \
  --export-path /home/user/act_jobs/my_grasp_block/output/output_010000 \
  --model-id my_grasp_block
OUT=/home/user/act_jobs/my_grasp_block/output/output_010000
sudo docker run --rm --network host -v "$OUT:/home" \
  harbor.topsfuture.com:9099/mes20/ta-nntc:latest bash /home/build_all.sh
cd /home/user/act_jobs/my_grasp_block/output/output_010000
tar czf my_grasp_block.tar.gz nbg params manifest.json
scp my_grasp_block.tar.gz root@<MES20_IP>:/root/ws/npu/models/
scp models/act/npu_control_robot.py models/ta_runtime.py \
  root@<MES20_IP>:/root/ws/npu/bin/
# on MES20:
# mkdir -p /root/ws/npu/models/my_grasp_block /root/ws/npu/bin
# cd /root/ws/npu/models/my_grasp_block && tar xzf ../my_grasp_block.tar.gz
python npu_control_robot.py \
  --npu-act-path /root/ws/npu/models/my_grasp_block \
  --robot-port /dev/ttyACM0 \
  --camera front=/dev/video0,side=/dev/video8 \
  --fps 30 --inference-time 60
```
