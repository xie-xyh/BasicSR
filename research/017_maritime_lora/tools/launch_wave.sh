#!/usr/bin/env bash
# Detached launcher for 017 MaritimeLoRA experiments on hust or d533.
# Automatically enforces d533 i9-14900K Vmin-Shift CPU affinity (0-7,12-31),
# chains full 500-image real-test 6-NR + 1:1 native-pixel anti-grain audit +
# synthetic anti-forgetting eval.
#
# Usage:
#   bash research/017_maritime_lora/tools/launch_wave.sh <gpu_id> <cfg1.yml> [cfg2.yml ...]

set -euo pipefail

GPU_ID="${1:?Pass GPU_ID as arg 1 (e.g. 0 or 1)}"
shift
if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <gpu_id> <cfg1.yml> [cfg2.yml ...]" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY_BIN=""
for CAND in \
  "$HOME/miniconda3/envs/basicsr/bin/python" \
  "/home/yxy/xyy/miniconda3/envs/basicsr/bin/python" \
  "/home/xieyuhang/miniconda3/envs/basicsr/bin/python" \
  "$(which python 2>/dev/null || true)"; do
  if [ -n "$CAND" ] && [ -x "$CAND" ]; then
    PY_BIN="$CAND"
    break
  fi
done
if [ -z "$PY_BIN" ]; then
  echo "Cannot locate basicsr python binary" >&2
  exit 1
fi

# Enforce d533 CPU affinity (avoid i9-14900K degraded logical cores 8-11)
TASKSET_PREFIX=""
if [ "$(hostname)" = "ubuntu-MS-7E06" ] || [ -n "${CPU_AFFINITY:-}" ]; then
  AFF="${CPU_AFFINITY:-0-7,12-31}"
  TASKSET_PREFIX="taskset -c ${AFF}"
fi

BASE_VIS_ARG=""
if [ -n "${BASE_VIS_DIR:-}" ]; then
  BASE_VIS_ARG="--base-vis-dir '${BASE_VIS_DIR}'"
fi

mkdir -p "${REPO_ROOT}/experiments/017_logs"

for CFG in "$@"; do
  EXP_NAME="$("$PY_BIN" -c "import yaml; print(yaml.safe_load(open('${REPO_ROOT}/${CFG}'))['name'])")"
  LOG_FILE="${REPO_ROOT}/experiments/017_logs/${EXP_NAME}.runner.log"
  if pgrep -f "basicsr/train.py -opt ${CFG}" >/dev/null 2>&1; then
    echo "[SKIP] Already running: ${EXP_NAME}"
    continue
  fi

  setsid bash -c "
    set -euo pipefail
    cd '${REPO_ROOT}'
    export CUDA_VISIBLE_DEVICES='${GPU_ID}'
    export HF_HUB_OFFLINE=1
    export OMP_NUM_THREADS=2
    export MKL_NUM_THREADS=2
    echo \"[START] \$(date '+%F %T') ${EXP_NAME} on GPU ${GPU_ID} (affinity: ${TASKSET_PREFIX:-none})\"
    ${TASKSET_PREFIX} '${PY_BIN}' -u basicsr/train.py -opt '${CFG}'
    echo \"[EVAL-WAIT] \$(date '+%F %T') Acquiring GPU ${GPU_ID} eval lock for ${EXP_NAME}\"
    flock -x '/tmp/eval_017_gpu${GPU_ID}.lock' bash -c \"
      echo '[EVAL]  '\$(date '+%F %T')' Running full 500-image real-test + 1:1 crop + anti-forgetting eval for ${EXP_NAME}'
      ${TASKSET_PREFIX} '${PY_BIN}' -u research/017_maritime_lora/tools/eval_017_realtest.py \
        --train-cfg '${CFG}' \
        --ckpt 'experiments/${EXP_NAME}/models/net_g_latest.pth' \
        --param-key params_ema \
        --exp-name '${EXP_NAME}' ${BASE_VIS_ARG}
    \"
    echo \"[DONE]  \$(date '+%F %T') ${EXP_NAME}\"
  " > "${LOG_FILE}" 2>&1 < /dev/null &
  PID=$!
  echo "[LAUNCHED] PID=${PID} GPU=${GPU_ID} EXP=${EXP_NAME} LOG=${LOG_FILE}"
  sleep 6
done
