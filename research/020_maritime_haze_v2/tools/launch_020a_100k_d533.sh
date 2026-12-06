#!/usr/bin/env bash
set -euo pipefail

# d533 正式 020a 100k 双卡 DDP 启动脚本（遵循 AGENTS.md §8 / §9）
# 后台常驻用法：
#   setsid -f bash research/020_maritime_haze_v2/tools/launch_020a_100k_d533.sh \
#     </dev/null >>research/020_maritime_haze_v2/logs/020a_100k_ddp.log 2>&1
# 断点续训用法：
#   setsid -f bash research/020_maritime_haze_v2/tools/launch_020a_100k_d533.sh --auto_resume \
#     </dev/null >>research/020_maritime_haze_v2/logs/020a_100k_ddp.log 2>&1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

source /home/xieyuhang/miniconda3/etc/profile.d/conda.sh
conda activate basicsr

CONFIG="options/train/MaritimeSFNet/train_MaritimeSFNet_020a_M6online_CR_MHv2_100k_B8G2.yml"
PID_FILE="research/020_maritime_haze_v2/logs/020a_100k.pid"
mkdir -p "$(dirname "$PID_FILE")"
echo "$$" > "$PID_FILE"

export PYTHONUNBUFFERED=1
export PORT="${PORT:-29570}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export OMP_NUM_THREADS=1

echo "[$(date "+%F %T")] Launching 020a 100k DDP | PID=$$ | GPUS=$CUDA_VISIBLE_DEVICES | PORT=$PORT | EXTRA=$*"
exec taskset -c 0-7,12-31 bash scripts/dist_train.sh 2 "$CONFIG" "$@"
