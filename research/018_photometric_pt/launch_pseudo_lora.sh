#!/usr/bin/env bash
set -euo pipefail

# 018d 监督伪配对 LoRA 启动器：数据审计、探针隔离、原生 SwanLab、断点与证据保存。
# 用法：bash research/018_photometric_pt/launch_pseudo_lora.sh <gpu> <config> <output_dir> [min_free_mib] [--auto_resume]

gpu=$1
config=$2
output=$3
minimum_free=${4:-18000}
resume_flag=${5:-}
cpu_affinity=${CPU_AFFINITY:-0-7,12-31}
python="$HOME/miniconda3/envs/basicsr/bin/python"

if [[ -n "$resume_flag" && "$resume_flag" != "--auto_resume" ]]; then
    printf '第 5 参数仅支持留空或 --auto_resume，收到：%s\n' "$resume_flag" >&2
    exit 1
fi

read -r exp_name < <("$python" - "$config" "$resume_flag" <<'PY'
import sys
from pathlib import Path
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
resume_mode = sys.argv[2] == '--auto_resume'
assert config['name'].startswith(('probe_018d_', 'probe_018e_'))
assert config['num_gpu'] == 1
assert config['path']['experiments_root'] == 'experiments/probes'
assert config['path']['resume_state'] is None
assert config['network_g']['backbone_ckpt'] == 'experiments/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth'
assert config['datasets']['train']['dataroot_gt'] == 'datasets/OWI/pseudo_bila_base'
assert config['datasets']['train']['exclude_file'] == 'research/018_photometric_pt/pseudo_bila_rejected.txt'
assert config['train']['pixel_opt']['loss_weight'] > 0
assert config['train']['total_iter'] in (2000, 4000)
assert config['path'].get('param_key_g', 'params_ema') == 'params_ema'
assert config['logger']['tb_logdir'] == 'tb_logger/probes'
assert config['logger']['use_tb_logger'] is True
assert config['logger']['use_swanlab'] is True
assert config['logger']['swanlab']['project'] == 'dehaze-probes'
assert config['logger']['swanlab']['mode'] == 'online'
assert config['logger']['save_checkpoint_freq'] > 0
assert Path(config['datasets']['train']['exclude_file']).is_file()
assert Path('datasets/OWI/pseudo_bila_base_metadata.json').is_file()
assert Path('research/018_photometric_pt/pseudo_bila_audit_summary.json').is_file()
experiment = Path(config['path']['experiments_root']) / config['name']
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

mkdir "$output"
sha256sum "$config" basicsr/archs/maritime_lora_arch.py basicsr/models/maritime_lora_model.py \
    basicsr/data/unpaired_real_dehaze_dataset.py research/018_photometric_pt/tools/generate_pseudo_bila.py \
    research/018_photometric_pt/tools/audit_pseudo_bila.py > "$output/source.sha256"
sha256sum experiments/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth > "$output/pretrain.sha256"
cp "$config" "$output/probe.yml"
cp research/018_photometric_pt/pseudo_bila_audit_summary.json "$output/pseudo_audit_summary.json"
git rev-parse HEAD > "$output/revision.txt"

export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="$gpu" PYTHONFAULTHANDLER=1 HF_HUB_OFFLINE=1
setsid -f bash -c '
    config=$1
    output=$2
    resume_flag=$3
    cpu_affinity=$4
    exec >>"$output/console.log" 2>&1
    printf "开始 %s，GPU %s，cpu_affinity=%s，resume=%s\n" \
        "$(date -Is)" "$CUDA_VISIBLE_DEVICES" "$cpu_affinity" "${resume_flag:-none}"
    cmd=(taskset -c "$cpu_affinity" "$HOME/miniconda3/envs/basicsr/bin/python" -u basicsr/train.py -opt "$config")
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
' pseudo "$config" "$output" "$resume_flag" "$cpu_affinity" </dev/null >/dev/null 2>&1

printf '已启动 %s，GPU %s，日志 %s/console.log\n' "$exp_name" "$gpu" "$output"
