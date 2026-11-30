#!/usr/bin/env bash
set -euo pipefail

# 018 续训探针启动脚本（015e EMA 权重初始化 + 原图只读 + 断点/源文件哈希 + SwanLab 桥接）
# 用法：
#   CPU_AFFINITY=0-7,12-31 bash research/018_photometric_pt/launch_probe.sh <gpu> <config> <output_dir> [min_free_mib] [--auto_resume]

gpu=$1
config=$2
output=$3
minimum_free=${4:-18500}
resume_flag=${5:-}
cpu_affinity=${CPU_AFFINITY:-0-7,12-31}
python="$HOME/miniconda3/envs/basicsr/bin/python"

IFS=',' read -ra gpu_list <<< "$gpu"
ngpu=${#gpu_list[@]}

if [[ -n "$resume_flag" && "$resume_flag" != "--auto_resume" ]]; then
    printf '第 5 参数仅支持留空或 --auto_resume，收到：%s\n' "$resume_flag" >&2
    exit 1
fi

read -r master_port exp_name tb_dir < <("$python" - "$config" "$resume_flag" "$ngpu" <<'PY'
import sys
from pathlib import Path
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
resume_mode = sys.argv[2] == '--auto_resume'
ngpu = int(sys.argv[3])
assert config['name'].startswith('probe_018'), 'Probe config name must start with probe_018'
assert int(config['num_gpu']) == ngpu, f'Config num_gpu={config["num_gpu"]} != requested GPUs ({ngpu})'
eff_bs = int(config['num_gpu']) * int(config['datasets']['train']['batch_size_per_gpu'])
assert eff_bs == 16, f'Effective batch size must be 16, got {eff_bs}'
assert config['path'].get('experiments_root') == 'experiments/probes'
assert config['logger'].get('tb_logdir') == 'tb_logger/probes'
assert config['logger'].get('swanlab', {}).get('project') == 'dehaze-probes'
assert config['logger'].get('use_tb_logger')
assert not config['logger'].get('use_swanlab')
assert config['logger'].get('save_checkpoint_freq', 0) > 0, 'save_checkpoint_freq must be enabled for resume safety'
assert config['path'].get('resume_state') is None
assert config['path'].get('param_key_g') == 'params_ema'
assert config['path'].get('pretrain_network_g') == 'experiments/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth'
assert config['train'].get('total_iter') == 8000
assert config['train']['optim_g'].get('lr') == 5e-5
assert config['datasets']['train'].get('use_rot') is False
assert config['datasets']['val_4'].get('name') == 'OWI-val100'
experiment = Path(config['path']['experiments_root']) / config['name']
if resume_mode:
    states = list((experiment / 'training_states').glob('*.state'))
    assert states, f'No .state checkpoints found for --auto_resume under {experiment / "training_states"}'
else:
    assert not experiment.exists(), f'Experiment already exists (pass --auto_resume to continue): {experiment}'
print(config.get('dist_params', {}).get('port', 29550), config['name'], config['logger']['tb_logdir'])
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

if [[ -z "$resume_flag" && -d "$tb_dir/$exp_name" ]]; then
    mv "$tb_dir/$exp_name" "$tb_dir/${exp_name}_archived_$(date +%Y%m%d_%H%M%S)"
fi

mkdir "$output"
sha256sum "$config" basicsr/archs/maritime_sfnet_arch.py basicsr/models/maritime_sf_model.py \
    basicsr/models/sr_model.py basicsr/data/paired_image_dataset.py basicsr/data/transforms.py > "$output/source.sha256"
sha256sum research/011_wavelet_unet/protocol_v2_20261118/confirm_011p_backbone_draft/train_manifest.txt \
    research/017_maritime_lora/owi_val100_manifest.txt > "$output/data_manifest.sha256"
sha256sum experiments/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth > "$output/pretrain.sha256"
cp "$config" "$output/probe.yml"
git rev-parse HEAD > "$output/revision.txt"
bash research/011_wavelet_unet/tools/start_swanlab_bridge.sh \
    "$config" "$PWD/tb_logger/probes" "$output/exit_code" "$output/swanlab"
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="$gpu" PYTHONFAULTHANDLER=1
if (( ngpu > 1 )); then
    export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
    export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
fi
setsid -f bash -c '
    config=$1
    output=$2
    resume_flag=$3
    ngpu=$4
    master_port=$5
    cpu_affinity=$6
    exec >>"$output/console.log" 2>&1
    printf "开始 %s，GPU %s (ngpu=%s, port=%s, cpu_affinity=%s, nccl_p2p_disable=%s)，resume=%s\n" \
        "$(date -Is)" "$CUDA_VISIBLE_DEVICES" "$ngpu" "$master_port" "${cpu_affinity:-all}" "${NCCL_P2P_DISABLE:-default}" "${resume_flag:-none}"
    cmd=()
    if [[ -n "$cpu_affinity" ]]; then
        cmd+=(taskset -c "$cpu_affinity")
    fi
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
        if [[ -f "$output/swanlab/pid" ]]; then
            swan_pid=$(cat "$output/swanlab/pid")
            for _ in $(seq 1 90); do
                kill -0 "$swan_pid" 2>/dev/null || break
                sleep 2
            done
        fi
        rm -f "$output/pid" "$output/exit_code" "$output/swanlab/pid" "$output/swanlab/exit_code"
    fi
    exit "$status"
' probe "$config" "$output" "$resume_flag" "$ngpu" "$master_port" "$cpu_affinity" </dev/null >/dev/null 2>&1
printf '已启动 %s，GPU %s (ngpu=%s, cpu_affinity=%s)，日志 %s/console.log\n' "$config" "$gpu" "$ngpu" "${cpu_affinity:-all}" "$output"
