#!/usr/bin/env bash
set -euo pipefail
cd /home/xieyuhang/Learn/BasicSR
PY=/home/xieyuhang/miniconda3/envs/basicsr/bin/python
mkdir -p research/020_maritime_haze_v2/logs datasets/MaritimeHazeV2/depth

HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 taskset -c 0-7,12-19 \
  "$PY" research/020_maritime_haze_v2/tools/extract_mhv2_depth.py --num-shards 2 --shard-id 0 \
  > research/020_maritime_haze_v2/logs/depth_s0.log 2>&1 &
P0=$!

HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1 taskset -c 20-31 \
  "$PY" research/020_maritime_haze_v2/tools/extract_mhv2_depth.py --num-shards 2 --shard-id 1 \
  > research/020_maritime_haze_v2/logs/depth_s1.log 2>&1 &
P1=$!

echo "Launched DAv2-Large shards: P0=$P0 (GPU 0), P1=$P1 (GPU 1)"
wait "$P0"; E0=$?
wait "$P1"; E1=$?
echo "=== SHARD 0 (rc=$E0) ==="
cat research/020_maritime_haze_v2/logs/depth_s0.log
echo "=== SHARD 1 (rc=$E1) ==="
cat research/020_maritime_haze_v2/logs/depth_s1.log
exit $((E0 | E1))
