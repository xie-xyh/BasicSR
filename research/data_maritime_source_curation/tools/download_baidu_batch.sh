#!/usr/bin/env bash
set -euo pipefail
PCS=/home/xieyuhang/.local/bin/baidupcs
DEST=/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool/_archives/baidu
mkdir -p "$DEST"
for item in   '/maritime_curation_20261202/wutdet/WUTDet Part A.zip'   '/maritime_curation_20261202/waterscenes/mini/images.zip'   '/maritime_curation_20261202/seaships/SeaShips(7000).zip'   '/maritime_curation_20261202/mcships/Mcship_database_lite.zip'   '/maritime_curation_20261202/foggy_shipinsseg/Foggy ShipInsseg Dataset.zip'   '/maritime_curation_20261202/small_shipinsseg/Small ShipInsseg Dataset.zip'   '/maritime_curation_20261202/marishipinsseg/MariShipInsSeg.zip'   '/maritime_curation_20261202/marine_obj_insseg/Boat-Train.zip'; do
  echo "=== [$(date +%H:%M:%S)] Downloading $item ==="
  $PCS download --saveto "$DEST" "$item" || echo "WARN: failed $item"
done
echo "=== [$(date +%H:%M:%S)] Baidu batch DONE ==="
