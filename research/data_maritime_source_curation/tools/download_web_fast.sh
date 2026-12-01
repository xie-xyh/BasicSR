#!/usr/bin/env bash
set -uo pipefail
PY=/home/xieyuhang/miniconda3/envs/basicsr/bin/python
DL=/home/xieyuhang/Learn/BasicSR/research/data_maritime_source_curation/tools/fast_dl.py
DEST=/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool/_archives/web
LOGDIR=/home/xieyuhang/Learn/BasicSR/research/data_maritime_source_curation/logs
mkdir -p "$DEST" "$LOGDIR"

# Worker 1: ViCoS & LMI (LaRS, MaSTr1325, MODD2, MULTIAQUA_sample)
(
  $PY $DL https://box.vicos.si/lars/lars_v1.0.0_images.zip "$DEST/lars_v1.0.0_images.zip" --threads 8 || true
  $PY $DL https://box.vicos.si/lars/lars_v1.0.0_annotations.zip "$DEST/lars_v1.0.0_annotations.zip" --threads 4 || true
  $PY $DL https://data.vicos.si/borja/mastr1325_dataset/MaSTr1325_images_512x384.zip "$DEST/MaSTr1325_images_512x384.zip" --threads 4 || true
  $PY $DL https://data.vicos.si/borja/mastr1325_dataset/MaSTr1325_masks_512x384.zip "$DEST/MaSTr1325_masks_512x384.zip" --threads 4 || true
  $PY $DL https://data.vicos.si/borja/modd2_dataset/MODD2_video_data_rectified.zip "$DEST/MODD2_video_data_rectified.zip" --threads 8 || true
  $PY $DL https://data.lmi.link/datasets/MULTIAQUA_full_sample.zip "$DEST/MULTIAQUA_full_sample.zip" --threads 8 || true
) > "$LOGDIR/web_fast_vicos.log" 2>&1 &

# Worker 2: Zenodo ABOships-PLUS + ShoreLivecams (direct or gh-proxy mirror)
(
  $PY $DL https://zenodo.org/api/records/10469672/files/ABOships-PLUS.zip/content "$DEST/ABOships-PLUS.zip" --threads 8 || true
  if [ ! -d "$DEST/shore_livecams" ]; then
    git clone --depth 1 https://gh-proxy.com/https://github.com/HSU-ANT/shore_livecams.git "$DEST/shore_livecams" ||     git clone --depth 1 https://github.com/HSU-ANT/shore_livecams.git "$DEST/shore_livecams" || true
  fi
) > "$LOGDIR/web_fast_zenodo.log" 2>&1 &

# Worker 3: OSF OTS_SEA
(
  $PY $DL https://osf.io/download/vcb28/ "$DEST/OTS_SEA.zip" --threads 6 || true
  $PY $DL https://osf.io/download/yjsnd/ "$DEST/OTS_SEA_real.zip" --threads 2 || true
) > "$LOGDIR/web_fast_osf.log" 2>&1 &

wait
echo "=== [$(date +%H:%M:%S)] ALL FAST WEB DOWNLOADS FINISHED ==="
