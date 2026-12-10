#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/xieyuhang/Learn/BasicSR"
PY="/home/xieyuhang/miniconda3/envs/basicsr/bin/python"
RDIR="${REPO_ROOT}/research/021_maritime_lora_mhv2"
LOG_DIR="${RDIR}/logs"
OUT_ROOT="${RDIR}/eval_wave1"
mkdir -p "${LOG_DIR}" "${OUT_ROOT}"

export HF_HUB_OFFLINE=1
export HF_ENDPOINT="https://hf-mirror.com"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENCV_OPENCL_DEVICE=disabled
cd "${REPO_ROOT}"

echo "[$(date -Is)] Launching 021 PV-LoRA Wave-1 probes (dual RTX 3090)..." | tee "${LOG_DIR}/master.log"

# GPU 0: probe_021a (Balanced, syn_replay=1.0) -> validation-only eval (real_val 47 + syn_val 584)
(
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-7,12-21 \
    "${PY}" -u basicsr/train.py -opt "${RDIR}/configs/probe_021a_PVLoRA_Balanced_020a_MHv2_2400_B4G1.yml" && \
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-7,12-21 \
    "${PY}" -u "${RDIR}/tools/eval_021_probes.py" \
      --arms probe_021a_600 probe_021a_1200 probe_021a_1800 probe_021a \
      --splits mhv2_real_val --cpu-workers 8 --out-root "${OUT_ROOT}" && \
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-7,12-21 \
    "${PY}" -u "${RDIR}/tools/eval_021_probes.py" \
      --arms probe_021a \
      --splits mhv2_syn_val --cpu-workers 8 --out-root "${OUT_ROOT}"
) > "${LOG_DIR}/gpu0_021a.log" 2>&1 &
PID0=$!

# GPU 1: probe_021b (Strong, syn_replay=0.35) -> validation-only eval (real_val 47 + syn_val 584)
(
  CUDA_VISIBLE_DEVICES=1 taskset -c 22-31 \
    "${PY}" -u basicsr/train.py -opt "${RDIR}/configs/probe_021b_PVLoRA_Strong_020a_MHv2_2400_B4G1.yml" && \
  CUDA_VISIBLE_DEVICES=1 taskset -c 22-31 \
    "${PY}" -u "${RDIR}/tools/eval_021_probes.py" \
      --arms probe_021b_600 probe_021b_1200 probe_021b_1800 probe_021b \
      --splits mhv2_real_val --cpu-workers 8 --out-root "${OUT_ROOT}" && \
  CUDA_VISIBLE_DEVICES=1 taskset -c 22-31 \
    "${PY}" -u "${RDIR}/tools/eval_021_probes.py" \
      --arms probe_021b \
      --splits mhv2_syn_val --cpu-workers 8 --out-root "${OUT_ROOT}"
) > "${LOG_DIR}/gpu1_021b.log" 2>&1 &
PID1=$!

echo "[$(date -Is)] Started GPU0 probe_021a PID=${PID0} | GPU1 probe_021b PID=${PID1}" | tee -a "${LOG_DIR}/master.log"

RC0=0; RC1=0
wait "${PID0}" || RC0=$?
echo "[$(date -Is)] GPU0 probe_021a finished rc=${RC0}" | tee -a "${LOG_DIR}/master.log"
wait "${PID1}" || RC1=$?
echo "[$(date -Is)] GPU1 probe_021b finished rc=${RC1}" | tee -a "${LOG_DIR}/master.log"

if [[ "${RC0}" -ne 0 || "${RC1}" -ne 0 ]]; then
  echo "[$(date -Is)] ERROR: rc0=${RC0}, rc1=${RC1}" | tee -a "${LOG_DIR}/master.log"
  exit 1
fi

echo "[$(date -Is)] Generating validation-only plates & summary_wave1_val.md..." | tee -a "${LOG_DIR}/master.log"
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7,12-21 \
  "${PY}" -u "${RDIR}/tools/eval_021_probes.py" \
    --make-plates --summarize --out-root "${OUT_ROOT}" \
  > "${LOG_DIR}/finalize.log" 2>&1

printf '{"status":"completed","finished_at":"%s","out_root":"%s"}\n' "$(date -Is)" "${OUT_ROOT}" > "${OUT_ROOT}/DONE.json"
echo "[$(date -Is)] ALL DONE! See ${OUT_ROOT}/summary_wave1_val.md" | tee -a "${LOG_DIR}/master.log"
