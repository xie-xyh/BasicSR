#!/usr/bin/env bash
set -uo pipefail
# Wait for batch 1 to finish if running
while pgrep -f download_baidu_batch.sh >/dev/null 2>&1; do sleep 15; done
PCS=/home/xieyuhang/.local/bin/baidupcs
DEST=/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool/_archives/baidu
mkdir -p "$DEST"
for item in   '/maritime_curation_20261202/wsodd/WSODD USV_dataset.zip'   '/maritime_curation_20261202/marine_obj_insseg_test/Boat-Test.zip'; do
  echo "=== [$(date +%H:%M:%S)] Downloading $item ==="
  $PCS download --saveto "$DEST" "$item" || echo "WARN: failed $item"
done
echo "=== [$(date +%H:%M:%S)] Baidu batch 2 DONE ==="
