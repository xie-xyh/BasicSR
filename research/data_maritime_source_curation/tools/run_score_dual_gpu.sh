#!/usr/bin/env bash
set -euo pipefail
SOURCE_NAME=$1
INPUT_DIR=$2
OUT_DIR=$3
EXTRA="${4:-}"
PY=/home/xieyuhang/miniconda3/envs/basicsr/bin/python
SCRIPT=/home/xieyuhang/Learn/BasicSR/research/data_maritime_source_curation/tools/score_source.py
LOGDIR=/home/xieyuhang/Learn/BasicSR/research/data_maritime_source_curation/logs
mkdir -p "$OUT_DIR" "$LOGDIR"

# Split safe CPU cores across 2 GPU workers (STRICTLY excluding cores 8-11!)
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7,12-19 $PY $SCRIPT --source-name "$SOURCE_NAME" --input-dir "$INPUT_DIR" --out-dir "$OUT_DIR" --shard-idx 0 --num-shards 2 --batch-size 32 --num-workers 10 $EXTRA > "$LOGDIR/score_${SOURCE_NAME}_g0.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 20-31 $PY $SCRIPT --source-name "$SOURCE_NAME" --input-dir "$INPUT_DIR" --out-dir "$OUT_DIR" --shard-idx 1 --num-shards 2 --batch-size 32 --num-workers 10 $EXTRA > "$LOGDIR/score_${SOURCE_NAME}_g1.log" 2>&1 &
P1=$!
wait $P0 $P1
echo "[$SOURCE_NAME] Dual-GPU scoring complete."
