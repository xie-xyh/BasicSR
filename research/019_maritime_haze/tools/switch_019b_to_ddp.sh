#!/usr/bin/env bash
set -uo pipefail

# 自动将 hust 上单卡运行的 019b 在目标检查点（默认 15000.state）落盘并校验完整后，
# 平滑停止单卡进程并切换为 GPU 0,1 双卡 DDP（B8G2，有效批量保持 16）自动续训。
#
# 用法（建议通过 setsid 后台运行）：
#   setsid -f bash research/019_maritime_haze/tools/switch_019b_to_ddp.sh \
#     </dev/null >>research/019_maritime_haze/switch_019b_ddp.log 2>&1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

TARGET_ITER="${TARGET_ITER:-15000}"
EXP_NAME="${EXP_NAME:-019b_MaritimeSFNetV2_gt512_r512_768_MaritimeHaze16k_100k_B16G1}"
OLD_RUN_DIR="${OLD_RUN_DIR:-research/019_maritime_haze/run_019b_100k_4090}"
DDP_CONFIG="${DDP_CONFIG:-options/train/MaritimeSFNet/train_MaritimeSFNet_019b_maritimehaze16k_100k_4090_ddp.yml}"
SINGLE_CONFIG="${SINGLE_CONFIG:-options/train/MaritimeSFNet/train_MaritimeSFNet_019b_maritimehaze16k_100k_4090.yml}"
GPUS="${GPUS:-0,1}"
MIN_FREE_MIB="${MIN_FREE_MIB:-24000}"
POLL_SEC="${POLL_SEC:-15}"
PYTHON="${BASICS_PYTHON:-/home/yxy/xyy/miniconda3/envs/basicsr/bin/python}"
PID_FILE="${PID_FILE:-research/019_maritime_haze/switch_019b_ddp.pid}"

EXP_DIR="experiments/${EXP_NAME}"
STATE_DIR="${EXP_DIR}/training_states"
MODEL_DIR="${EXP_DIR}/models"

log() {
    printf '[%s] %s\n' "$(date '+%F %T')" "$*"
}

cleanup_pidfile() {
    if [[ -f "$PID_FILE" ]] && [[ "$(cat "$PID_FILE" 2>/dev/null || true)" == "$$" ]]; then
        rm -f "$PID_FILE"
    fi
}
trap cleanup_pidfile EXIT

if [[ -f "$PID_FILE" ]]; then
    existing_pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$existing_pid" ]] && kill -0 "$existing_pid" 2>/dev/null; then
        log "已有切换监控进程在运行（PID=${existing_pid}），拒绝重复启动。"
        exit 1
    fi
fi
echo "$$" > "$PID_FILE"

gpu_free_mib() {
    local idx="$1"
    nvidia-smi -i "$idx" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]'
}

verify_ckpt() {
    local iter="$1"
    local sf="${STATE_DIR}/${iter}.state"
    local mf="${MODEL_DIR}/net_g_${iter}.pth"
    [[ -s "$sf" && -s "$mf" ]] || return 1
    "$PYTHON" - "$sf" "$mf" "$iter" <<'PY' >/dev/null 2>&1
import sys, torch
sf, mf, expected = sys.argv[1], sys.argv[2], int(sys.argv[3])
s = torch.load(sf, map_location='cpu')
m = torch.load(mf, map_location='cpu')
assert isinstance(s, dict) and int(s.get('iter', -1)) == expected
assert isinstance(m, dict) and 'params' in m and 'params_ema' in m
PY
}

latest_state_iter() {
    local best=0 f base num
    for f in "${STATE_DIR}"/*.state; do
        [[ -e "$f" ]] || continue
        base="$(basename "$f" .state)"
        if [[ "$base" =~ ^[0-9]+$ ]]; then
            num=$((10#$base))
            if (( num > best )); then
                best=$num
            fi
        fi
    done
    echo "$best"
}

get_old_pid() {
    local p=""
    if [[ -f "${OLD_RUN_DIR}/pid" ]]; then
        p="$(tr -d '[:space:]' < "${OLD_RUN_DIR}/pid" 2>/dev/null || true)"
    fi
    if [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null; then
        echo "$p"
        return 0
    fi
    p="$(pgrep -f "basicsr/train.py -opt ${SINGLE_CONFIG}" | head -n 1 || true)"
    echo "$p"
}

is_019b_single_pid() {
    local p="$1"
    [[ -n "$p" && -r "/proc/${p}/cmdline" ]] || return 1
    tr '\0' ' ' < "/proc/${p}/cmdline" | grep -q "train_MaritimeSFNet_019b_maritimehaze16k_100k_4090.yml"
}

launch_single_fallback() {
    local reason="$1"
    local fb_dir="research/019_maritime_haze/run_019b_100k_4090_fallback_g1_$(date +%Y%m%d_%H%M%S)"
    log "触发单卡兜底恢复（原因：${reason}），目录：${fb_dir}"
    MIN_FREE_MIB="$MIN_FREE_MIB" bash research/019_maritime_haze/tools/launch_019b_hust.sh \
        1 "$SINGLE_CONFIG" "$fb_dir" --auto_resume || log "ERROR: 单卡兜底启动也失败，请人工检查！"
}

log "=== 启动 019b 单卡 -> 双卡 DDP 自动切换脚本 (PID=$$) ==="
log "目标检查点: iter=${TARGET_ITER}, DDP配置: ${DDP_CONFIG}, GPUs: ${GPUS}, MIN_FREE_MIB: ${MIN_FREE_MIB}"

OLD_PID="$(get_old_pid)"
log "当前检测到的单卡训练 PID: ${OLD_PID:-<未运行>}"

poll_count=0
RESUME_ITER=0
while true; do
    if verify_ckpt "$TARGET_ITER"; then
        log "检测到 ${TARGET_ITER}.state 与 net_g_${TARGET_ITER}.pth 均已完整落盘并通过 torch.load 校验！"
        RESUME_ITER="$TARGET_ITER"
        break
    fi

    # 检查是否已经正常完训
    if [[ -f "${OLD_RUN_DIR}/exit_code" ]] && [[ "$(tr -d '[:space:]' < "${OLD_RUN_DIR}/exit_code")" == "0" ]]; then
        log "原训练已正常完训（exit_code=0），无需切换，脚本退出。"
        exit 0
    fi

    OLD_PID="$(get_old_pid)"
    if [[ -z "$OLD_PID" ]]; then
        log "警告：原单卡训练进程已不在运行，检查最新可用检查点..."
        sleep 5
        latest="$(latest_state_iter)"
        if (( latest > 0 )) && verify_ckpt "$latest"; then
            log "找到最新完整检查点 iter=${latest}，直接切换双卡 DDP 续训。"
            RESUME_ITER="$latest"
            break
        else
            log "ERROR: 原训练已退出且未找到完整可用的 .state 检查点，退出。"
            exit 1
        fi
    fi

    if (( poll_count % 10 == 0 )); then
        last_line="$(grep -E 'iter:' "${OLD_RUN_DIR}/console.log" 2>/dev/null | tail -n 1 | sed 's/^.*\[epoch:/[epoch:/' | cut -c1-120 || true)"
        g0_free="$(gpu_free_mib 0)"
        g1_free="$(gpu_free_mib 1)"
        log "等待 ${TARGET_ITER}.state... (OLD_PID=${OLD_PID}, GPU0_free=${g0_free}MiB, GPU1_free=${g1_free}MiB) ${last_line}"
    fi
    poll_count=$((poll_count + 1))
    sleep "$POLL_SEC"
done

# 停掉单卡前先确认 GPU 0 空闲足够，避免把单卡停了却无法启动双卡
while true; do
    g0_free="$(gpu_free_mib 0)"
    if [[ -n "$g0_free" ]] && (( g0_free >= MIN_FREE_MIB )); then
        log "GPU 0 显存充足（${g0_free} MiB >= ${MIN_FREE_MIB} MiB），准备执行平滑切换。"
        break
    fi
    log "警告：GPU 0 当前剩余显存 ${g0_free:-unknown} MiB < ${MIN_FREE_MIB} MiB，暂不停单卡，60 秒后重试..."
    sleep 60
done

# 再次确认当前最新检查点不是正在写入状态
latest_now="$(latest_state_iter)"
if (( latest_now > RESUME_ITER )); then
    log "等待期间又生成了更新的检查点 ${latest_now}.state，校验其完整性..."
    for _ in 1 2 3 4 5 6; do
        if verify_ckpt "$latest_now"; then
            RESUME_ITER="$latest_now"
            log "最新检查点 ${RESUME_ITER}.state 校验通过。"
            break
        fi
        sleep 5
    done
fi

# 停止原单卡训练进程
OLD_PID="$(get_old_pid)"
if [[ -n "$OLD_PID" ]]; then
    if is_019b_single_pid "$OLD_PID"; then
        log "发送 SIGTERM 停止单卡训练进程 PID=${OLD_PID}..."
        kill -TERM "$OLD_PID" 2>/dev/null || true
        for i in $(seq 1 23); do
            if ! kill -0 "$OLD_PID" 2>/dev/null; then
                log "单卡进程 PID=${OLD_PID} 已干净退出（耗时 $((i * 2))s）。"
                break
            fi
            sleep 2
        done
        if kill -0 "$OLD_PID" 2>/dev/null; then
            log "单卡进程未在 46s 内退出，发送 SIGKILL 强制结束 PID=${OLD_PID} 及子进程..."
            pkill -TERM -P "$OLD_PID" 2>/dev/null || true
            kill -KILL "$OLD_PID" 2>/dev/null || true
            sleep 3
            pkill -KILL -P "$OLD_PID" 2>/dev/null || true
        fi
    else
        log "警告：PID=${OLD_PID} 命令行不匹配 019b 单卡配置，跳过 kill。"
    fi
else
    log "单卡训练进程已退出，无需 kill。"
fi

# 等待 GPU 1 显存完全释放
gpu_ready=0
for i in $(seq 1 20); do
    g0_free="$(gpu_free_mib 0)"
    g1_free="$(gpu_free_mib 1)"
    if [[ -n "$g0_free" && -n "$g1_free" ]] && (( g0_free >= MIN_FREE_MIB && g1_free >= MIN_FREE_MIB )); then
        log "双卡显存已就绪：GPU0_free=${g0_free} MiB, GPU1_free=${g1_free} MiB。"
        gpu_ready=1
        break
    fi
    log "等待 GPU 显存释放 (${i}/20)：GPU0_free=${g0_free:-?} MiB, GPU1_free=${g1_free:-?} MiB..."
    sleep 3
done

if (( gpu_ready == 0 )); then
    log "ERROR: 等待 60s 后双卡显存仍不足 ${MIN_FREE_MIB} MiB。"
    launch_single_fallback "GPU显存释放超时"
    exit 1
fi

# 确认最新检查点完整
if ! verify_ckpt "$RESUME_ITER"; then
    log "ERROR: 切换前复核 iter=${RESUME_ITER} 检查点失败！"
    exit 1
fi

NEW_RUN_DIR="research/019_maritime_haze/run_019b_100k_4090_ddp_resume${RESUME_ITER}"
if [[ -e "$NEW_RUN_DIR" ]]; then
    NEW_RUN_DIR="${NEW_RUN_DIR}_$(date +%H%M%S)"
fi

log "启动双卡 DDP 续训：GPUs=${GPUS}, config=${DDP_CONFIG}, out=${NEW_RUN_DIR}, resume_iter=${RESUME_ITER}"
if ! MIN_FREE_MIB="$MIN_FREE_MIB" bash research/019_maritime_haze/tools/launch_019b_hust.sh \
    "$GPUS" "$DDP_CONFIG" "$NEW_RUN_DIR" --auto_resume; then
    log "ERROR: launch_019b_hust.sh 双卡启动失败！"
    launch_single_fallback "launch_019b_hust.sh退出非零"
    exit 1
fi

# 启动后健康检查（等待 45s 确认 DDP 进程正常进入训练，未因 NCCL/OOM 秒退）
log "等待 45s 进行 DDP 启动健康检查..."
sleep 45

new_pid=""
if [[ -f "${NEW_RUN_DIR}/pid" ]]; then
    new_pid="$(tr -d '[:space:]' < "${NEW_RUN_DIR}/pid" 2>/dev/null || true)"
fi

if [[ -n "$new_pid" ]] && kill -0 "$new_pid" 2>/dev/null; then
    log "SUCCESS: 双卡 DDP 已稳定运行！DDP launcher PID=${new_pid}"
    log "当前双卡显存占用：$(nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader | tr '\n' '; ')"
    log "新日志尾部（${NEW_RUN_DIR}/console.log）："
    tail -n 15 "${NEW_RUN_DIR}/console.log" 2>/dev/null || true
    log "=== 切换完成 ==="
    exit 0
else
    log "ERROR: 双卡 DDP 进程在启动后 45s 内异常退出！日志如下："
    tail -n 40 "${NEW_RUN_DIR}/console.log" 2>/dev/null || true
    launch_single_fallback "DDP启动45秒内异常退出"
    exit 1
fi
