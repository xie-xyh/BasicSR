#!/usr/bin/env bash
set -euo pipefail

# d533 正式实验双卡 DDP 启动脚本（强制避开不稳定逻辑核 8-11 + NCCL 稳定项 + 原生 SwanLab dehaze）
# 用法：
#   bash research/015_dense_upper_bound/tools/launch_formal_ddp.sh <gpu_list> <config> <output_dir> [--auto_resume]
# 默认强制：CPU_AFFINITY=0-7,12-31, NCCL_P2P_DISABLE=1, NCCL_IB_DISABLE=1, min_free_mib=19000

gpu=$1
config=$2
output=$3
resume_flag=${4:-}
minimum_free=${MIN_FREE_MIB:-19000}
cpu_affinity=${CPU_AFFINITY:-0-7,12-31}
python="$HOME/miniconda3/envs/basicsr/bin/python"

IFS=',' read -ra gpu_list <<< "$gpu"
ngpu=${#gpu_list[@]}

if [[ -n "$resume_flag" && "$resume_flag" != "--auto_resume" ]]; then
    printf '第 4 参数仅支持留空或 --auto_resume，收到：%s\n' "$resume_flag" >&2
    exit 1
fi

read -r master_port exp_name < <("$python" - "$config" "$resume_flag" "$ngpu" <<'PY'
import sys
from pathlib import Path
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
resume_mode = sys.argv[2] == '--auto_resume'
ngpu = int(sys.argv[3])
assert not config['name'].startswith('probe_'), 'Formal launcher is for formal experiments, not probes'
assert int(config['num_gpu']) == ngpu, f'Config num_gpu={config["num_gpu"]} != requested GPUs ({ngpu})'
assert config['logger'].get('use_tb_logger') is True
assert config['logger'].get('use_swanlab') is True
assert (config['logger'].get('swanlab') or {}).get('project') == 'dehaze'
assert (config['logger'].get('swanlab') or {}).get('mode') == 'online'
assert config['logger'].get('save_checkpoint_freq', 0) > 0, 'save_checkpoint_freq must be enabled'
assert config['path'].get('resume_state') is None
exp_root = Path(config['path'].get('experiments_root') or 'experiments')
experiment = exp_root / config['name']
if resume_mode:
    states = list((experiment / 'training_states').glob('*.state'))
    assert states, f'No .state checkpoints found under {experiment / "training_states"}'
else:
    assert not experiment.exists(), f'Experiment already exists (pass --auto_resume): {experiment}'
print(config.get('dist_params', {}).get('port', 29555), config['name'])
PY
)

if [[ -e "$output" ]]; then
    printf '输出目录已存在，拒绝重复启动：%s\n' "$output" >&2
    exit 1
fi

for g in "${gpu_list[@]}"; do
    free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free < minimum_free )); then
        printf 'GPU %s 剩余 %s MiB，低于启动门槛 %s MiB\n' "$g" "$free" "$minimum_free" >&2
        exit 1
    fi
done

mkdir -p "$output"
sha256sum "$config" basicsr/archs/maritime_sfnet_arch.py basicsr/models/maritime_sf_model.py > "$output/source.sha256"
git rev-parse HEAD > "$output/revision.txt"

export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONFAULTHANDLER=1
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

setsid -f bash -c '
    config=$1
    output=$2
    resume_flag=$3
    ngpu=$4
    master_port=$5
    cpu_affinity=$6
    exec >>"$output/console.log" 2>&1
    printf "开始 %s，GPU %s (ngpu=%s, port=%s, cpu_affinity=%s, nccl_p2p_disable=%s)，resume=%s\n" \
        "$(date -Is)" "$CUDA_VISIBLE_DEVICES" "$ngpu" "$master_port" "$cpu_affinity" "$NCCL_P2P_DISABLE" "${resume_flag:-none}"
    cmd=(taskset -c "$cpu_affinity")
    if (( ngpu > 1 )); then
        cmd+=("$HOME/miniconda3/envs/basicsr/bin/python" -u -m torch.distributed.run
            --nproc_per_node="$ngpu" --master_port="$master_port"
            basicsr/train.py -opt "$config" --launcher pytorch)
    else
        cmd+=("$HOME/miniconda3/envs/basicsr/bin/python" -u basicsr/train.py -opt "$config")
    fi
    if [[ -n "$resume_flag" ]]; then
        cmd+=("$resume_flag")
    fi
    "${cmd[@]}" &
    echo $! > "$output/pid"
    wait "$(cat "$output/pid")"
    status=$?
    printf "%s\n" "$status" > "$output/exit_code"
    printf "结束 %s，退出码 %s\n" "$(date -Is)" "$status"
    if (( status == 0 )); then
        rm -f "$output/pid" "$output/exit_code"
    fi
    exit "$status"
' formal "$config" "$output" "$resume_flag" "$ngpu" "$master_port" "$cpu_affinity" </dev/null >/dev/null 2>&1

printf '已启动正式实验 %s (%s)，GPU %s (ngpu=%s, cpu_affinity=%s)，日志 %s/console.log\n' \
    "$exp_name" "$config" "$gpu" "$ngpu" "$cpu_affinity" "$output"
