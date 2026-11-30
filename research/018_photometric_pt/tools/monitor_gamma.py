"""Stop 018b only after two concordant negative validation points, then launch 018d."""
import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RUN_A = REPO_ROOT / 'research/018_photometric_pt/run_018a_control'
RUN_B = REPO_ROOT / 'research/018_photometric_pt/run_018b_gamma'
RUN_D = REPO_ROOT / 'research/018_photometric_pt/run_018d_pseudo_lora'
DECISION = REPO_ROOT / 'research/018_photometric_pt/gamma_monitor_decision.json'


def latest_metrics(log_path):
    records = {}
    current_iter = None
    section = None
    for line in log_path.read_text(errors='replace').splitlines():
        match = re.search(r'iter:\s+([\d,]+)', line)
        if match:
            current_iter = int(match.group(1).replace(',', ''))
        if 'Saving models and training states' in line and current_iter is not None:
            records[current_iter] = {}
            section = None
        elif 'Validation OWH-Dense' in line:
            section = 'dense'
        elif 'Validation OWH-Mist' in line:
            section = 'mist'
        elif 'Validation OWH-Moderate' in line:
            section = 'moderate'
        elif 'Validation OWI-val100' in line:
            section = 'real'
        elif line.strip().startswith('#') and section and current_iter in records:
            match = re.search(r'#\s+(psnr|ssim|fade|niqe|brisque):\s+([\d.]+)', line)
            if match:
                records[current_iter][f'{section}_{match.group(1)}'] = float(match.group(2))
    return records


def is_negative(record_a, record_b):
    required = ('real_fade', 'dense_psnr')
    if not all(key in record_a and key in record_b for key in required):
        return False
    fade_worse = record_b['real_fade'] > 1.10 * record_a['real_fade']
    dense_worse = record_b['dense_psnr'] < record_a['dense_psnr'] - 0.30
    return fade_worse and dense_worse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-now', action='store_true')
    parser.add_argument('--timeout-seconds', type=int, default=10800)
    parser.add_argument('--poll-seconds', type=int, default=60)
    args = parser.parse_args()
    deadline = time.monotonic() + args.timeout_seconds
    decision = {'status': 'waiting', 'threshold': 'FADE > 1.10x and Dense PSNR drop > 0.30 at two consecutive validations'}
    while True:
        records_a = latest_metrics(RUN_A / 'console.log')
        records_b = latest_metrics(RUN_B / 'console.log')
        common = sorted(set(records_a) & set(records_b))
        negative_points = []
        for iteration in common:
            if iteration >= 4000 and is_negative(records_a[iteration], records_b[iteration]):
                negative_points.append(iteration)
        complete_common = [
            iteration for iteration in common
            if 'real_fade' in records_a[iteration] and 'real_fade' in records_b[iteration]
            and 'dense_psnr' in records_a[iteration] and 'dense_psnr' in records_b[iteration]
        ]
        latest = max(complete_common) if complete_common else None
        if negative_points:
            latest_negative = max(negative_points)
            decision.update({
                'status': 'stop_018b', 'iter': latest_negative,
                'control': records_a[latest_negative], 'gamma': records_b[latest_negative],
                'negative_points': negative_points,
            })
            break
        if latest is not None and latest >= 4000:
            decision.update({'status': 'continue_018b', 'iter': latest,
                             'control': records_a[latest], 'gamma': records_b[latest]})
            break
        if args.check_now:
            decision.update({'status': 'waiting_for_second_validation', 'latest': latest})
            break
        if time.monotonic() >= deadline:
            decision['status'] = 'timeout'
            break
        time.sleep(args.poll_seconds)

    DECISION.write_text(json.dumps(decision, indent=2) + '\n')
    print(json.dumps(decision, indent=2), flush=True)
    if decision['status'] != 'stop_018b':
        return

    pid = int((RUN_B / 'pid').read_text())
    os.kill(pid, signal.SIGTERM)
    for _ in range(120):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(1)
    output = RUN_B / 'stopped_by_monitor.txt'
    output.write_text('018b stopped after two concordant negative validations; checkpoints preserved.\n')
    for _ in range(120):
        free_mib = int(subprocess.check_output([
            'nvidia-smi', '-i', '1', '--query-gpu=memory.free', '--format=csv,noheader,nounits'
        ], text=True).strip())
        if free_mib >= 18000:
            break
        time.sleep(1)
    if RUN_D.exists():
        raise FileExistsError(f'Refusing to overwrite {RUN_D}')
    subprocess.run([
        'bash', str(REPO_ROOT / 'research/018_photometric_pt/launch_pseudo_lora.sh'),
        '1', str(REPO_ROOT / 'research/018_photometric_pt/probe_018d_pseudo_lora.yml'), str(RUN_D),
    ], cwd=REPO_ROOT, check=True)
    decision['launched_018d'] = str(RUN_D.relative_to(REPO_ROOT))
    DECISION.write_text(json.dumps(decision, indent=2) + '\n')


if __name__ == '__main__':
    main()
