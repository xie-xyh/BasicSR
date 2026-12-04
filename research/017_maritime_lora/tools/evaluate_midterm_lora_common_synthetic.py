#!/usr/bin/env python3
"""Re-evaluate PV-LoRA on the same leakage-free common split as the compared methods."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim

SUBSETS = ['Dense', 'Moderate', 'Mist']
METHODS = {
    'PV-LoRA-Balanced': {
        'config': 'options/train/MaritimeLoRA/train_MaritimeLoRA_017n_paired_coop3_veil.yml',
        'ckpt': 'experiments/017n_MaritimeLoRA_PairedCoOp3_Veil_015e_2400_B4G1/models/net_g_latest.pth',
    },
    'PV-LoRA-Strong': {
        'config': 'options/train/MaritimeLoRA/train_MaritimeLoRA_017o_paired_coop3_veil_cos.yml',
        'ckpt': 'experiments/017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_2400_B4G1/models/net_g_latest.pth',
    },
}


def find_image(directory, stem):
    candidates = [p for p in directory.glob(f'{stem}.*') if p.suffix.lower() in {'.png', '.jpg', '.jpeg'}]
    if len(candidates) != 1:
        raise ValueError(f'Expected one image for {directory}/{stem}, found {len(candidates)}')
    return candidates[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo-root', type=Path, default=None)
    parser.add_argument('--output-root', type=Path, default=Path('results/_midterm_selection/common_lora'))
    args = parser.parse_args()
    repo = args.repo_root or next(p for p in Path(__file__).resolve().parents if (p / 'basicsr').is_dir())
    repo = repo.resolve()
    helper_path = repo / 'research/017_maritime_lora/tools/eval_017_realtest.py'
    spec = importlib.util.spec_from_file_location('eval_017_realtest', helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_root = repo / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    for method, setting in METHODS.items():
        net, _ = helper._load_lora_model(
            Path(setting['config']), Path(setting['ckpt']), 'params_ema', device)
        records = []
        for subset in SUBSETS:
            common_csv = repo / f'results/_midterm_selection/common_bench/{subset}_common_fair.csv'
            with common_csv.open(newline='') as f:
                common_rows = list(csv.DictReader(f))
            for index, row in enumerate(common_rows, 1):
                stem = row['stem']
                lq_path = find_image(repo / f'datasets/OWH/{subset}/test/hazy', stem)
                gt_path = find_image(repo / f'datasets/OWH/{subset}/test/clear', stem)
                lq = cv2.imread(str(lq_path), cv2.IMREAD_COLOR)
                gt = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
                output = helper._infer_one(net, lq, device)
                if output.shape != gt.shape:
                    raise ValueError(f'{method}/{subset}/{stem}: output {output.shape}, GT {gt.shape}')
                records.append({
                    'method': method,
                    'subset': subset,
                    'stem': stem,
                    'psnr': float(calculate_psnr(output, gt, crop_border=0, input_order='HWC', test_y_channel=False)),
                    'ssim': float(calculate_ssim(output, gt, crop_border=0, input_order='HWC', test_y_channel=False)),
                })
                print(f'{method} {subset} {index}/{len(common_rows)} {stem}', flush=True)

        method_dir = output_root / method
        method_dir.mkdir(parents=True, exist_ok=True)
        with (method_dir / 'common_per_image.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['method', 'subset', 'stem', 'psnr', 'ssim'])
            writer.writeheader()
            writer.writerows(records)
        subset_summary = {}
        for subset in SUBSETS:
            selected = [r for r in records if r['subset'] == subset]
            subset_summary[subset] = {
                'n': len(selected),
                'psnr': float(np.mean([r['psnr'] for r in selected])),
                'ssim': float(np.mean([r['ssim'] for r in selected])),
            }
        summary = {
            'method': method,
            'protocol': 'RGB native resolution; crop_border=0; macro mean over Dense/Moderate/Mist',
            'config': setting['config'],
            'ckpt': setting['ckpt'],
            'param_key': 'params_ema',
            'subsets': subset_summary,
            'macro_psnr': float(np.mean([v['psnr'] for v in subset_summary.values()])),
            'macro_ssim': float(np.mean([v['ssim'] for v in subset_summary.values()])),
        }
        (method_dir / 'eval_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary), flush=True)
        del net
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
