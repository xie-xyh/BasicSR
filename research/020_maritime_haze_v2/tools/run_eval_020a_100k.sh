#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/xieyuhang/Learn/BasicSR"
PY="/home/xieyuhang/miniconda3/envs/basicsr/bin/python"
TOOL="${REPO_ROOT}/research/020_maritime_haze_v2/tools/eval_020a_100k.py"
OUT_ROOT="${REPO_ROOT}/research/020_maritime_haze_v2/eval_100k"
RES_ROOT="${REPO_ROOT}/results/020a_MaritimeSFNetV2_M6online_CR_MHv2_100k_B8G2"
LOG_DIR="${RES_ROOT}/logs"
mkdir -p "${OUT_ROOT}" "${LOG_DIR}"

export HF_HUB_OFFLINE=1
export HF_ENDPOINT="https://hf-mirror.com"
export PYTHONUNBUFFERED=1
cd "${REPO_ROOT}"

echo "[$(date -Is)] Launching 020a (100k) dual-GPU official evaluation..." | tee "${LOG_DIR}/master.log"

# GPU 0: 020a_100k (EMA) full 4-split metrics + full-res lossless PNG export
(
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-7,12-21 \
    "${PY}" -u "${TOOL}" \
      --arms 020a_100k \
      --splits mhv2_syn_val mhv2_syn_test mhv2_real_all owh_real_test \
      --cpu-workers 8 \
      --export-vis --vis-arm 020a_100k \
      --vis-splits mhv2_real_val mhv2_real_test owh_real_test mhv2_syn_test \
      --out-root "${OUT_ROOT}" --results-root "${RES_ROOT}"
) > "${LOG_DIR}/gpu0.log" 2>&1 &
PID0=$!

# GPU 1: Validation-only 10k..90k EMA ckpt sweep (real_hazy/val, N=47) + 020a_100k_raw full 4-split metrics
(
  CUDA_VISIBLE_DEVICES=1 taskset -c 22-31 \
    "${PY}" -u "${TOOL}" \
      --arms 020a_10k 020a_20k 020a_30k 020a_40k 020a_50k 020a_60k 020a_70k 020a_80k 020a_90k \
      --splits mhv2_real_val \
      --cpu-workers 8 \
      --out-root "${OUT_ROOT}" --results-root "${RES_ROOT}" && \
  CUDA_VISIBLE_DEVICES=1 taskset -c 22-31 \
    "${PY}" -u "${TOOL}" \
      --arms 020a_100k_raw \
      --splits mhv2_syn_val mhv2_syn_test mhv2_real_all owh_real_test \
      --cpu-workers 8 \
      --out-root "${OUT_ROOT}" --results-root "${RES_ROOT}"
) > "${LOG_DIR}/gpu1.log" 2>&1 &
PID1=$!

echo "[$(date -Is)] Started GPU0 PID=${PID0} (log: ${LOG_DIR}/gpu0.log) | GPU1 PID=${PID1} (log: ${LOG_DIR}/gpu1.log)" | tee -a "${LOG_DIR}/master.log"

RC0=0; RC1=0
wait "${PID0}" || RC0=$?
echo "[$(date -Is)] GPU0 finished rc=${RC0}" | tee -a "${LOG_DIR}/master.log"
wait "${PID1}" || RC1=$?
echo "[$(date -Is)] GPU1 finished rc=${RC1}" | tee -a "${LOG_DIR}/master.log"

if [[ "${RC0}" -ne 0 || "${RC1}" -ne 0 ]]; then
  echo "[$(date -Is)] ERROR: one or more GPU workers failed (rc0=${RC0}, rc1=${RC1})." | tee -a "${LOG_DIR}/master.log"
  exit 1
fi

echo "[$(date -Is)] Generating 5-arm comparison plates (P01..P05) and unified summary tables..." | tee -a "${LOG_DIR}/master.log"
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7,12-21 \
  "${PY}" -u "${TOOL}" \
    --make-plates --summarize \
    --out-root "${OUT_ROOT}" --results-root "${RES_ROOT}" \
  > "${LOG_DIR}/finalize.log" 2>&1

printf '{"status":"completed","finished_at":"%s","out_root":"%s","results_root":"%s"}\n' \
  "$(date -Is)" "${OUT_ROOT}" "${RES_ROOT}" > "${OUT_ROOT}/DONE.json"
cp -f "${OUT_ROOT}/DONE.json" "${RES_ROOT}/DONE.json"
echo "[$(date -Is)] ALL DONE! Artifacts saved in ${OUT_ROOT} and ${RES_ROOT}." | tee -a "${LOG_DIR}/master.log"
