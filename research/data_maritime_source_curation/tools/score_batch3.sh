#!/usr/bin/env bash
set -uo pipefail
# Wait for Batch 2 scoring to finish first so GPUs don't contend
while pgrep -f score_batch2.sh >/dev/null 2>&1; do sleep 15; done

RAW=/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool/raw_sources
ARCH_W=/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool/_archives/web
OUT=/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool/manifests/scores
RUN=/home/xieyuhang/Learn/BasicSR/research/data_maritime_source_curation/tools/run_score_dual_gpu.sh
EXT=/home/xieyuhang/Learn/BasicSR/research/data_maritime_source_curation/tools/extract_video_keyframes.py
PY=/home/xieyuhang/miniconda3/envs/basicsr/bin/python

echo "=== [$(date +%H:%M:%S)] START BATCH 3 SCORING ==="
bash "$RUN" lars_v1 "$RAW/lars_v1" "$OUT"
bash "$RUN" mastr1325 "$RAW/mastr1325" "$OUT"
bash "$RUN" wsodd "$RAW/wsodd/WSODD USV_dataset/image" "$OUT"
bash "$RUN" marine_obj_insseg "$RAW/marine_obj_insseg" "$OUT"
bash "$RUN" mvtd_keyframes "$RAW/mvtd_keyframes" "$OUT"

# Auto-extract & score MODD2 / MULTIAQUA / OTS_SEA if finished downloading!
if [ -f "$ARCH_W/MODD2_video_data_rectified.zip" ] && [ ! -f "$ARCH_W/MODD2_video_data_rectified.zip.part0" ]; then
  echo "=== Extracting MODD2 keyframes ==="
  $PY $EXT --mode modd2 --zip-path "$ARCH_W/MODD2_video_data_rectified.zip" --out-dir "$RAW/modd2_keyframes" --stride 12
  rm -f "$ARCH_W/MODD2_video_data_rectified.zip"
  bash "$RUN" modd2_keyframes "$RAW/modd2_keyframes" "$OUT"
fi

if [ -f "$ARCH_W/MULTIAQUA_full_sample.zip" ] && [ ! -f "$ARCH_W/MULTIAQUA_full_sample.zip.part0" ]; then
  echo "=== Extracting MULTIAQUA sample keyframes ==="
  $PY $EXT --mode multiaqua --zip-path "$ARCH_W/MULTIAQUA_full_sample.zip" --out-dir "$RAW/multiaqua_sample" --stride 3
  rm -f "$ARCH_W/MULTIAQUA_full_sample.zip"
  bash "$RUN" multiaqua_sample "$RAW/multiaqua_sample" "$OUT"
fi

if [ -f "$ARCH_W/OTS_SEA.zip" ] && [ ! -f "$ARCH_W/OTS_SEA.zip.part0" ]; then
  echo "=== Extracting OTS_SEA clean-only ==="
  $PY $EXT --mode ots_sea --zip-path "$ARCH_W/OTS_SEA.zip" --out-dir "$RAW/ots_sea_clean"
  rm -f "$ARCH_W/OTS_SEA.zip"
  bash "$RUN" ots_sea_clean "$RAW/ots_sea_clean" "$OUT"
fi

if [ -f "$ARCH_W/OTS_SEA_real.zip" ]; then
  mkdir -p "$RAW/ots_sea_real"
  unzip -q -o "$ARCH_W/OTS_SEA_real.zip" -d "$RAW/ots_sea_real" && rm -f "$ARCH_W/OTS_SEA_real.zip"
  bash "$RUN" ots_sea_real "$RAW/ots_sea_real" "$OUT"
fi

echo "=== [$(date +%H:%M:%S)] BATCH 3+4 SCORING COMPLETE ==="
