#!/usr/bin/env bash
set -euo pipefail

# hust 单卡 RTX 4090 48GB 019b 正式 100k 训练 + 完训自动评测启动脚本
# 用法：
#   bash research/019_maritime_haze/tools/launch_019b_hust.sh 1 \
#     options/train/MaritimeSFNet/train_MaritimeSFNet_019b_maritimehaze16k_100k_4090.yml \
#     research/019_maritime_haze/run_019b_100k_4090 [--auto_resume]

gpu=$1
config=$2
output=$3
resume_flag=${4:-}
minimum_free=${MIN_FREE_MIB:-38000}
python="${BASICS_PYTHON:-/home/yxy/xyy/miniconda3/envs/basicsr/bin/python}"

if [[ -n "$resume_flag" && "$resume_flag" != "--auto_resume" ]]; then
    printf '第 4 参数仅支持留空或 --auto_resume，收到：%s\n' "$resume_flag" >&2
    exit 1
fi

exp_name=$("$python" - "$config" "$resume_flag" <<'PY'
import sys
from pathlib import Path
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
resume_mode = sys.argv[2] == '--auto_resume'
assert not config['name'].startswith('probe_')
assert int(config['num_gpu']) == 1
assert config['logger'].get('use_tb_logger') is True
assert config['logger'].get('use_swanlab') is True
assert (config['logger'].get('swanlab') or {}).get('project') == 'dehaze'
assert (config['logger'].get('swanlab') or {}).get('mode') == 'online'
assert config['logger'].get('save_checkpoint_freq', 0) > 0
assert config['path'].get('resume_state') is None
exp_root = Path(config['path'].get('experiments_root') or 'experiments')
experiment = exp_root / config['name']
if resume_mode:
    states = list((experiment / 'training_states').glob('*.state'))
    assert states, f'No .state checkpoints found under {experiment / "training_states"}'
else:
    assert not experiment.exists(), f'Experiment already exists: {experiment}'
print(config['name'])
PY
)

if [[ -e "$output" ]]; then
    printf '输出目录已存在，拒绝重复启动：%s\n' "$output" >&2
    exit 1
fi

free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < minimum_free )); then
    printf 'GPU %s 剩余 %s MiB，低于启动门槛 %s MiB\n' "$gpu" "$free" "$minimum_free" >&2
    exit 1
fi

mkdir -p "$output"
sha256sum "$config" basicsr/data/paired_image_dataset.py basicsr/archs/maritime_sfnet_arch.py basicsr/models/maritime_sf_model.py > "$output/source.sha256"
git rev-parse HEAD > "$output/revision.txt"

export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONFAULTHANDLER=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

setsid -f bash -c '
    python=$1
    config=$2
    output=$3
    resume_flag=$4
    exp_name=$5
    exec >>"$output/console.log" 2>&1
    printf "开始训练 %s，exp=%s，GPU %s，resume=%s\n" "$(date -Is)" "$exp_name" "$CUDA_VISIBLE_DEVICES" "${resume_flag:-none}"
    cmd=("$python" -u basicsr/train.py -opt "$config")
    if [[ -n "$resume_flag" ]]; then
        cmd+=("$resume_flag")
    fi
    "${cmd[@]}" &
    echo $! > "$output/pid"
    wait "$(cat "$output/pid")"
    status=$?
    printf "%s\n" "$status" > "$output/exit_code"
    printf "训练结束 %s，退出码 %s\n" "$(date -Is)" "$status"
    if (( status == 0 )); then
        rm -f "$output/pid"
        printf "开始自动终评 %s...\n" "$(date -Is)"
        "$python" -u basicsr/test.py -opt options/test/MaritimeSFNet/test_MaritimeSFNet_019b_maritimehaze_test.yml >> "$output/eval_console.log" 2>&1
        eval_status=$?
        printf "%s\n" "$eval_status" > "$output/eval_exit_code"
        printf "自动终评结束 %s，退出码 %s\n" "$(date -Is)" "$eval_status"
        if (( eval_status == 0 )); then
            rm -f "$output/exit_code"
        fi
        exit "$eval_status"
    fi
    exit "$status"
' formal_019b "$python" "$config" "$output" "$resume_flag" "$exp_name" </dev/null >/dev/null 2>&1

printf '已启动正式实验 %s (%s)，GPU %s，日志 %s/console.log\n' "$exp_name" "$config" "$gpu" "$output"
