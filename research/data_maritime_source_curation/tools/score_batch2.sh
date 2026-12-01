#!/usr/bin/env bash
set -uo pipefail
RAW=/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool/raw_sources
OUT=/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool/manifests/scores
RUN=/home/xieyuhang/Learn/BasicSR/research/data_maritime_source_curation/tools/run_score_dual_gpu.sh

bash "$RUN" wutdet_partA "$RAW/wutdet_partA/WUTDet Part A/voc/JPEGImages" "$OUT"
bash "$RUN" waterscenes_mini "$RAW/waterscenes_mini/images" "$OUT"
bash "$RUN" seaships7000 "$RAW/seaships7000/JPEGImages" "$OUT"
bash "$RUN" mcships_lite "$RAW/mcships_lite/Mcship_database_lite/JPEGImages" "$OUT"
bash "$RUN" foggy_shipinsseg_realfog "$RAW/foggy_shipinsseg_realfog/realfog" "$OUT"
bash "$RUN" small_shipinsseg "$RAW/small_shipinsseg/Small ShipInsseg Dataset" "$OUT"
bash "$RUN" marishipinsseg "$RAW/marishipinsseg/MariShipInsSeg" "$OUT"
bash "$RUN" shore_livecams "$RAW/shore_livecams/images" "$OUT"
echo "=== BATCH 2 SCORING COMPLETE ==="
