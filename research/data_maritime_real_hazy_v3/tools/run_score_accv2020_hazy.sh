#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/xieyuhang/Learn/BasicSR"
PY="/home/xieyuhang/miniconda3/envs/basicsr/bin/python"
STAGE="${ROOT}/datasets/MaritimeRealHazy_V3_Staging"
RAW="${STAGE}/manifests/owi_raw"
LOG="${STAGE}/logs"
mkdir -p "${RAW}/v1" "${RAW}/siglip" "${LOG}"

export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1

cd "${ROOT}"
echo "[$(date '+%F %T')] === Step 1a: V1 score_source.py on ACCV2020/train/hazy (2090) ==="
if ! ls "${RAW}/v1/"*owh_accv2020_hazy*.csv >/dev/null 2>&1; then
  "${PY}" -u research/data_maritime_source_curation/tools/score_source.py \
    --source-name owh_accv2020_hazy \
    --input-dir /share/OverwaterHaze-ACCV2020/train/hazy \
    --out-dir "${RAW}/v1" \
    --batch-size 24 \
    --num-workers 4 \
    --shard-idx 0 \
    --num-shards 1
else
  echo "[skip] V1 score CSV already exists"
fi

V1_CSV="$(ls "${RAW}/v1/"*owh_accv2020_hazy*.csv | head -n 1)"
echo "[info] V1_CSV=${V1_CSV} (lines=$(wc -l < "${V1_CSV}"))"

echo "[$(date '+%F %T')] === Step 1b: V2 score_v2_siglip.py ==="
if [ ! -f "${RAW}/siglip/siglip_s0of1.csv" ]; then
  "${PY}" -u research/data_maritime_source_curation_v2/tools/score_v2_siglip.py \
    --v1-audit-csv "${V1_CSV}" \
    --out-dir "${RAW}/siglip" \
    --batch-size 24 \
    --num-workers 4 \
    --num-shards 1 \
    --shard-id 0
else
  echo "[skip] SigLIP CSV already exists"
fi

echo "[$(date '+%F %T')] === Step 1c: V2 score_v2_physics.py ==="
if [ ! -f "${RAW}/v2_physics.csv" ]; then
  "${PY}" -u research/data_maritime_source_curation_v2/tools/score_v2_physics.py \
    --v1-audit-csv "${V1_CSV}" \
    --out-csv "${RAW}/v2_physics.csv" \
    --workers 6
else
  echo "[skip] Physics CSV already exists"
fi

echo "[$(date '+%F %T')] === Step 1d: Merge pre-OCR CSV (+ missing 1 row from V2 real_hazy) ==="
"${PY}" -u - << PY
import csv, os
v1_csv = "${V1_CSV}"
sig_csv = "${RAW}/siglip/siglip_s0of1.csv"
phy_csv = "${RAW}/v2_physics.csv"
out_csv = "${RAW}/ocr_input.csv"

with open(v1_csv, encoding='utf-8') as f:
    v1_rows = list(csv.DictReader(f))
with open(sig_csv, encoding='utf-8') as f:
    sig_map = {r['abs_path']: r for r in csv.DictReader(f)}
with open(phy_csv, encoding='utf-8') as f:
    phy_map = {r['abs_path']: r for r in csv.DictReader(f)}

merged = []
for r in v1_rows:
    ap = r['abs_path']
    m = dict(r)
    if ap in sig_map:
        for k, v in sig_map[ap].items():
            if k not in ('source', 'rel_path', 'abs_path'):
                m[k] = v
    if ap in phy_map:
        for k, v in phy_map[ap].items():
            if k not in ('source', 'rel_path', 'abs_path'):
                m[k] = v
    merged.append(m)

# Also add any V2 real_hazy row missing ocr_ok==1
extra = 0
with open("datasets/MaritimeSourcePool_V2/manifests/all_images_audit_v2.csv", encoding='utf-8') as f:
    for r in csv.DictReader(f):
        if r.get('v2_final_bucket', '').startswith('real_hazy/') and str(r.get('ocr_ok', '')) != '1':
            merged.append(r)
            extra += 1

keys = []
seen = set()
for r in merged:
    for k in r.keys():
        if k not in seen:
            seen.add(k)
            keys.append(k)
with open(out_csv, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
    w.writeheader()
    w.writerows(merged)
print(f"[merge] Wrote {len(merged)} rows (2090 target + {extra} V2 missing OCR) -> {out_csv}")
PY

echo "[$(date '+%F %T')] === Step 1e: V2 score_v2_ocr.py ==="
if [ ! -f "${RAW}/v2_ocr.csv" ]; then
  "${PY}" -u research/data_maritime_source_curation_v2/tools/score_v2_ocr.py \
    --merged-csv "${RAW}/ocr_input.csv" \
    --out-csv "${RAW}/v2_ocr.csv" \
    --workers 6 \
    --all-eligible
else
  echo "[skip] OCR CSV already exists"
fi

touch "${RAW}/SCORING_DONE"
echo "[$(date '+%F %T')] === ALL STEP 1 SCORING COMPLETE ==="
