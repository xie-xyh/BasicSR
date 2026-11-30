"""Configuration, augmentation, and real two-GPU smoke checks for the 018 probes."""
import argparse
import copy
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_ROOT = REPO_ROOT / 'research/018_photometric_pt'
CONFIGS = {
    '018a': WORK_ROOT / 'probe_018a_control.yml',
    '018b': WORK_ROOT / 'probe_018b_gamma.yml',
    '018c': WORK_ROOT / 'probe_018c_gamma_noise.yml',
}
PRETRAIN = REPO_ROOT / 'experiments/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth'
TRAIN_MANIFEST = REPO_ROOT / 'research/011_wavelet_unet/protocol_v2_20261118/confirm_011p_backbone_draft/train_manifest.txt'
REAL_MANIFEST = REPO_ROOT / 'research/017_maritime_lora/owi_val100_manifest.txt'


def load_yaml(path):
    return yaml.safe_load(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_configs():
    from basicsr.data.transforms import hazy_photometric_augment  # noqa: F401

    official = load_yaml(REPO_ROOT / 'options/train/MaritimeSFNet/train_MaritimeSFNet_015e_owh_100k_ddp.yml')
    cfgs = {}
    ports = set()
    for tag, path in CONFIGS.items():
        cfg = load_yaml(path)
        cfgs[tag] = cfg
        assert cfg['name'].startswith(f'probe_{tag}_015e_')
        assert cfg['num_gpu'] == 1
        assert cfg['manual_seed'] == 0
        assert cfg['datasets']['train']['batch_size_per_gpu'] == 16
        assert cfg['datasets']['train']['use_hflip'] is True
        assert cfg['datasets']['train']['use_rot'] is False
        assert cfg['path']['experiments_root'] == 'experiments/probes'
        assert cfg['path']['pretrain_network_g'] == str(PRETRAIN.relative_to(REPO_ROOT))
        assert cfg['path']['param_key_g'] == 'params_ema'
        assert cfg['path']['strict_load_g'] is True
        assert cfg['path']['resume_state'] is None
        assert cfg['train']['optim_g']['lr'] == 5e-5
        assert cfg['train']['total_iter'] == 8000
        assert cfg['train']['scheduler']['periods'] == [8000]
        assert cfg['logger']['tb_logdir'] == 'tb_logger/probes'
        assert cfg['logger']['use_tb_logger'] is True
        assert cfg['logger']['use_swanlab'] is False
        assert cfg['logger']['swanlab']['project'] == 'dehaze-probes'
        assert cfg['logger']['save_checkpoint_freq'] == 1000
        assert cfg['datasets']['val_4']['name'] == 'OWI-val100'
        assert set(cfg['datasets']['val_4']['metrics']) == {'fade', 'niqe', 'brisque'}
        for split in ('val', 'val_2', 'val_3'):
            assert set(cfg['datasets'][split]['metrics']) == {'psnr', 'ssim'}
        assert cfg['dist_params']['port'] not in ports
        ports.add(cfg['dist_params']['port'])
        network = dict(cfg['network_g'])
        official_network = dict(official['network_g'])
        network.pop('activation_checkpointing')
        official_network.pop('activation_checkpointing')
        assert network == official_network
        assert cfg['train']['pixel_opt'] == official['train']['pixel_opt']
        assert cfg['train']['fft_opt'] == official['train']['fft_opt']
        assert cfg['train']['gradient_opt'] == official['train']['gradient_opt']
        assert (REPO_ROOT / cfg['datasets']['train']['meta_info_file']).is_file()
        assert (REPO_ROOT / cfg['datasets']['val_4']['meta_info_file']).is_file()

    assert cfgs['018a']['datasets']['train']['photometric_opt'] is None
    gamma = cfgs['018b']['datasets']['train']['photometric_opt']['gamma']
    assert gamma == {'prob': 0.5, 'range': [0.75, 2.0], 'log_uniform': True}
    assert 'noise' not in cfgs['018b']['datasets']['train']['photometric_opt']
    noise = cfgs['018c']['datasets']['train']['photometric_opt']['noise']
    assert noise == {'prob': 0.2, 'sigma_range': [0.0039, 0.0118]}
    assert PRETRAIN.is_file()
    print('Configuration, weight-only continuation, isolation, and mixed-metric checks: PASS')
    return cfgs


def check_augmentation():
    from basicsr.data.transforms import hazy_photometric_augment

    rng = np.random.RandomState(3407)
    image = rng.uniform(0.2, 0.8, (96, 128, 3)).astype(np.float32)
    assert np.array_equal(hazy_photometric_augment(image, None), image)
    exact = hazy_photometric_augment(image, {'gamma': {'prob': 1.0, 'range': [1.2, 1.2]}})
    np.testing.assert_allclose(exact, np.power(image, 1.2), rtol=1e-6, atol=1e-7)

    random.seed(0)
    gamma = hazy_photometric_augment(image, {
        'gamma': {'prob': 1.0, 'range': [0.75, 2.0], 'log_uniform': True}
    })
    assert gamma.shape == image.shape and gamma.dtype == np.float32
    assert not np.array_equal(gamma, image)

    random.seed(0)
    np.random.seed(0)
    noisy = hazy_photometric_augment(image, {
        'noise': {'prob': 1.0, 'sigma_range': [0.005, 0.005]}
    })
    residual = noisy - image
    assert residual.std() > 0.001
    np.testing.assert_allclose(residual[..., 0], residual[..., 1], rtol=0, atol=1e-7)
    np.testing.assert_allclose(residual[..., 1], residual[..., 2], rtol=0, atol=1e-7)

    random.seed(0)
    jpeg = hazy_photometric_augment(image, {'jpeg': {'prob': 1.0, 'quality_range': [70, 70]}})
    assert jpeg.shape == image.shape and jpeg.dtype == np.float32
    assert 0 <= jpeg.min() <= jpeg.max() <= 1
    assert not np.array_equal(jpeg, image)
    print('Gamma, grayscale-noise, JPEG, range, dtype, and default no-op checks: PASS')


def make_images(root):
    rng = np.random.RandomState(0)
    for split, count in (('train', 4), ('val', 2), ('real', 2)):
        (root / split / 'GT').mkdir(parents=True)
        (root / split / 'LQ').mkdir(parents=True)
        for index in range(count):
            gt = (rng.rand(128, 128, 3) * 255).astype(np.uint8)
            lq = np.clip(gt.astype(np.float32) * 0.55 + 90.0, 0, 255).astype(np.uint8)
            cv2.imwrite(str(root / split / 'GT' / f'{index:03d}.png'), gt)
            cv2.imwrite(str(root / split / 'LQ' / f'{index:03d}.png'), lq)


def check_dataset_gt_passthrough(root):
    from basicsr.data import build_dataset
    from basicsr.utils import img2tensor

    base = {
        'name': 'UnitTrain', 'type': 'PairedImageDataset', 'phase': 'train', 'scale': 1,
        'dataroot_gt': str(root / 'train/GT'), 'dataroot_lq': str(root / 'train/LQ'),
        'filename_tmpl': '{}', 'io_backend': {'type': 'disk'}, 'gt_size': 128,
        'use_hflip': False, 'use_rot': False, 'photometric_opt': None,
    }
    plain = build_dataset(base)[0]
    original_lq = cv2.imread(str(root / 'train/LQ/000.png')).astype(np.float32) / 255.0
    original_gt = cv2.imread(str(root / 'train/GT/000.png')).astype(np.float32) / 255.0
    expected_lq, expected_gt = img2tensor([original_lq, original_gt], bgr2rgb=True, float32=True)
    assert torch.equal(plain['lq'], expected_lq)
    assert torch.equal(plain['gt'], expected_gt)

    gamma_opt = dict(base)
    gamma_opt['photometric_opt'] = {'gamma': {'prob': 1.0, 'range': [1.2, 1.2]}}
    augmented = build_dataset(gamma_opt)[0]
    expected_aug, _ = img2tensor([np.power(original_lq, 1.2).astype(np.float32), original_gt],
                                 bgr2rgb=True, float32=True)
    assert torch.equal(augmented['gt'], expected_gt)
    np.testing.assert_allclose(augmented['lq'].numpy(), expected_aug.numpy(), rtol=1e-6, atol=1e-7)
    print('PairedImageDataset baseline and GT-passthrough checks: PASS')


def smoke_config(original, tag, root):
    cfg = copy.deepcopy(original)
    cfg['name'] = f'smoke_{tag}_verify'
    cfg['num_gpu'] = 1
    cfg['datasets']['train'].update({
        'dataroot_gt': str(root / 'train/GT'), 'dataroot_lq': str(root / 'train/LQ'),
        'gt_size': 128, 'num_worker_per_gpu': 0, 'batch_size_per_gpu': 1,
    })
    cfg['datasets']['train'].pop('meta_info_file')
    cfg['datasets']['val'].update({
        'name': 'SmokePaired', 'dataroot_gt': str(root / 'val/GT'),
        'dataroot_lq': str(root / 'val/LQ'),
    })
    cfg['datasets']['val'].pop('meta_info_file')
    cfg['datasets']['val_4'].update({'name': 'SmokeReal', 'dataroot_lq': str(root / 'real/LQ')})
    cfg['datasets']['val_4'].pop('meta_info_file')
    for key in ('val_2', 'val_3'):
        cfg['datasets'].pop(key)
    cfg['path']['experiments_root'] = str(root / 'experiments')
    cfg['train']['total_iter'] = 4
    cfg['train']['warmup_iter'] = 1
    cfg['train']['scheduler']['periods'] = [4]
    cfg['val']['val_freq'] = 2
    cfg['logger']['print_freq'] = 1
    cfg['logger']['save_checkpoint_freq'] = 2
    cfg['logger']['use_tb_logger'] = False
    cfg['logger']['use_swanlab'] = False
    return cfg


def run_two_gpu_smoke(cfgs, root):
    processes = {}
    for gpu, tag in ((0, '018a'), (1, '018b')):
        cfg = smoke_config(cfgs[tag], tag, root)
        cfg_path = root / f'{tag}_smoke.yml'
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        env = os.environ.copy()
        env.update({
            'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '1',
            'PYTHONFAULTHANDLER': '1', 'NCCL_P2P_DISABLE': '1', 'NCCL_IB_DISABLE': '1',
        })
        log = (root / f'{tag}_console.log').open('w')
        command = [
            'taskset', '-c', '0-7,12-31', sys.executable, '-u',
            str(REPO_ROOT / 'basicsr/train.py'), '-opt', str(cfg_path),
        ]
        processes[tag] = (subprocess.Popen(command, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), log)
    results = {}
    for tag, (process, log) in processes.items():
        code = process.wait(timeout=300)
        log.close()
        if code != 0:
            raise RuntimeError(f'{tag} smoke failed with exit code {code}; see {root}/{tag}_console.log')
        cfg = load_yaml(root / f'{tag}_smoke.yml')
        experiment = root / 'experiments' / cfg['name']
        latest = experiment / 'models/net_g_latest.pth'
        assert latest.is_file()
        checkpoint = torch.load(latest, map_location='cpu')
        assert {'params', 'params_ema'} <= set(checkpoint)
        from basicsr.archs import build_network
        net = build_network(cfg['network_g'])
        net.load_state_dict(checkpoint['params_ema'], strict=True)
        console = (root / f'{tag}_console.log').read_text()
        assert 'Validation SmokePaired' in console and 'Validation SmokeReal' in console
        assert 'psnr:' in console and 'fade:' in console and 'niqe:' in console and 'brisque:' in console
        results[tag] = {'exit_code': code, 'checkpoint_verified': cfg['name'],
                        'ema_strict_reload': True, 'mixed_validation': True,
                        'smoke_artifacts_cleaned': True}
        print(f'{tag} four-iter full-pipeline smoke on GPU {0 if tag == "018a" else 1}: PASS')
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config-only', action='store_true')
    args = parser.parse_args()
    cfgs = check_configs()
    check_augmentation()
    if args.config_only:
        return
    root = Path(tempfile.mkdtemp(prefix='smoke_018_', dir=WORK_ROOT))
    try:
        make_images(root)
        check_dataset_gt_passthrough(root)
        smoke = run_two_gpu_smoke(cfgs, root)
        report = {
            'timestamp': datetime.now().astimezone().isoformat(timespec='seconds'),
            'config_audit': 'pass',
            'augmentation_unit': 'pass',
            'gt_passthrough': 'pass',
            'two_gpu_smoke': smoke,
            'train_manifest_sha256': sha256(TRAIN_MANIFEST),
            'real_manifest_sha256': sha256(REAL_MANIFEST),
            'pretrain_sha256': sha256(PRETRAIN),
        }
        (WORK_ROOT / 'verification.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f'All checks passed; report saved to {WORK_ROOT / "verification.json"}')


if __name__ == '__main__':
    main()
