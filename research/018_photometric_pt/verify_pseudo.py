"""Validate screened pseudo-pair data and the 018d supervised-LoRA training path."""
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_ROOT = REPO_ROOT / 'research/018_photometric_pt'
CONFIG = WORK_ROOT / 'probe_018d_pseudo_lora.yml'
SMOKE_ROOT = WORK_ROOT / 'smoke_018d_run'


def main():
    from basicsr.data import build_dataset

    summary = json.loads((WORK_ROOT / 'pseudo_bila_audit_summary.json').read_text())
    assert summary['n_input'] == 1858
    assert summary['n_accepted'] + summary['n_rejected'] == 1858
    assert summary['n_accepted'] == 1609 and summary['n_rejected'] == 249
    assert 'nt_103.jpg' in (WORK_ROOT / 'pseudo_bila_rejected.txt').read_text().splitlines()
    original = yaml.safe_load(CONFIG.read_text())
    dataset = build_dataset(original['datasets']['train'])
    assert len(dataset) == summary['n_accepted']
    sample = dataset[0]
    assert sample['gt'].shape == sample['lq'].shape
    assert sample['gt'].shape == (3, 480, 480)
    assert 'pseudo_bila_base' in sample['gt_path']
    assert all('nt_103.jpg' not in path for path in dataset.lq_paths)
    print(f'Pseudo dataset: {len(dataset)} accepted aligned pairs; shapes and rejection file: PASS')

    if SMOKE_ROOT.exists():
        raise FileExistsError(f'Remove old smoke directory first: {SMOKE_ROOT}')
    SMOKE_ROOT.mkdir()
    cfg = copy.deepcopy(original)
    cfg['name'] = 'smoke_018d_verify'
    cfg['datasets']['train']['crop_size'] = 64
    cfg['datasets']['train']['batch_size_per_gpu'] = 1
    cfg['datasets']['train']['num_worker_per_gpu'] = 0
    cfg['datasets']['val_4'] = cfg['datasets'].pop('val')
    (WORK_ROOT / 'smoke_real_manifest.txt').write_text('nt_106.jpg\nnt_14.jpg\n')
    cfg['datasets']['val_4']['meta_info_file'] = str(WORK_ROOT / 'smoke_real_manifest.txt')
    cfg['datasets'].pop('val_2')
    cfg['path']['experiments_root'] = str(SMOKE_ROOT / 'experiments')
    cfg['train']['total_iter'] = 2
    cfg['train']['warmup_iter'] = 1
    cfg['train']['scheduler']['periods'] = [2]
    cfg['val']['val_freq'] = 2
    cfg['logger']['print_freq'] = 1
    cfg['logger']['save_checkpoint_freq'] = 2
    cfg['logger']['use_tb_logger'] = False
    cfg['logger']['use_swanlab'] = False
    config_path = SMOKE_ROOT / 'smoke.yml'
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = os.environ.copy()
    env.update({'CUDA_VISIBLE_DEVICES': '1', 'OMP_NUM_THREADS': '1', 'HF_HUB_OFFLINE': '1'})
    try:
        with (SMOKE_ROOT / 'console.log').open('w') as log:
            subprocess.run([
                'taskset', '-c', '0-7,12-31', sys.executable, '-u',
                str(REPO_ROOT / 'basicsr/train.py'), '-opt', str(config_path),
            ], cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        console = (SMOKE_ROOT / 'console.log').read_text()
        assert 'l_pix:' in console
        latest = SMOKE_ROOT / 'experiments/smoke_018d_verify/models/net_g_latest.pth'
        assert latest.is_file()
        checkpoint = torch.load(latest, map_location='cpu')
        assert 'params_ema' in checkpoint
        report = {
            'accepted_pairs': len(dataset), 'rejected_pairs': summary['n_rejected'],
            'dataset_gt_alignment': 'pass', 'supervised_lora_smoke': 'pass',
            'ema_checkpoint': 'pass', 'smoke_artifacts_cleaned': True,
        }
        (WORK_ROOT / 'pseudo_verification.json').write_text(json.dumps(report, indent=2) + '\n')
        print('Two-iter supervised pseudo-LoRA forward/backward/save/reload: PASS')
    finally:
        shutil.rmtree(SMOKE_ROOT, ignore_errors=True)
        (WORK_ROOT / 'smoke_real_manifest.txt').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
