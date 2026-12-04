#!/usr/bin/env python3
"""Assemble the verified synthetic and Real-Test metrics used by the quantitative slide."""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'quantitative_results'
SYNTHETIC = ROOT / 'visual_comparisons/metrics'
SUBSETS = ['Dense', 'Moderate', 'Mist']
METHOD_KEYS = ['Hazy', 'DCP', 'AOD-Net', 'GridDehazeNet', 'FFA-Net', 'DehazeFormer', 'Dehamer', 'Ours_015e']
LABELS = {
    'Hazy': 'Hazy Input',
    'DCP': 'DCP',
    'AOD-Net': 'AOD-Net',
    'GridDehazeNet': 'GridDehazeNet',
    'FFA-Net': 'FFA-Net',
    'DehazeFormer': 'DehazeFormer',
    'Dehamer': 'Dehamer',
    'Ours_015e': 'ASF-Net (015e)',
}
REAL_HAZY = {
    'FADE': 4.3725,
    'NIQE': 5.9878,
    'BRISQUE': 47.58,
    'MUSIQ': 53.23,
    'MANIQA': 0.3899,
    'CLIP_IQA': 0.4862,
}
OWN_REAL = {
    'ASF-Net (015e)': '015e_MaritimeSFNetV2_100k_base_realtest.json',
    'PV-LoRA-Balanced (017n)': '017n_MaritimeLoRA_PairedCoOp3_Veil_015e_2400_B4G1_realtest.json',
    'PV-LoRA-Strong (017o)': '017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_2400_B4G1_realtest.json',
}


def read_json(path):
    return json.loads(path.read_text())


def synthetic_rows():
    data = {}
    for subset in SUBSETS:
        with (SYNTHETIC / f'{subset}_common_fair.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        for key in METHOD_KEYS:
            data.setdefault(key, {})[subset] = {
                'n': len(rows),
                'psnr': sum(float(r[f'psnr_{key}']) for r in rows) / len(rows),
                'ssim': sum(float(r[f'ssim_{key}']) for r in rows) / len(rows),
            }
    output = {}
    for key, subsets in data.items():
        output[LABELS[key]] = {
            'PSNR': sum(v['psnr'] for v in subsets.values()) / 3,
            'SSIM': sum(v['ssim'] for v in subsets.values()) / 3,
            'subsets': subsets,
        }
    return output


def main():
    rows = []
    synthetic = synthetic_rows()
    for label in LABELS.values():
        if label == 'Hazy Input':
            real = REAL_HAZY
        elif label == 'ASF-Net (015e)':
            real = read_json(RESULTS / 'own_real' / OWN_REAL[label])
        elif label in {'AOD-Net', 'GridDehazeNet', 'FFA-Net', 'Dehamer'}:
            variants = [read_json(RESULTS / 'realtest_nr_variants' / f'{label}_{subset}' / 'eval_summary.json') for subset in SUBSETS]
            if any(v['n_real'] != 500 for v in variants):
                raise ValueError(f'{label}: each density variant must contain 500 Real-Test images')
            real = {k: sum(v[k] for v in variants) / 3 for k in REAL_HAZY}
        else:
            real = read_json(RESULTS / 'realtest_nr' / label / 'eval_summary.json')
            if real['n_real'] != 500:
                raise ValueError(f'{label}: expected 500 Real-Test images, found {real["n_real"]}')
        rows.append({'Method': label, **synthetic[label], **{k: real[k] for k in REAL_HAZY}})

    for label, filename in list(OWN_REAL.items())[1:]:
        method = label.split(' ')[0]
        common = read_json(RESULTS / 'common_lora' / method / 'eval_summary.json')
        real = read_json(RESULTS / 'own_real' / filename)
        if real['n_real'] != 500 or sum(v['n'] for v in common['subsets'].values()) != 280:
            raise ValueError(f'{label}: incomplete evaluation')
        rows.append({
            'Method': label,
            'PSNR': common['macro_psnr'],
            'SSIM': common['macro_ssim'],
            'subsets': common['subsets'],
            **{k: real[k] for k in REAL_HAZY},
        })

    for row in rows:
        for key, value in row.items():
            if key not in {'Method', 'subsets'} and not math.isfinite(value):
                raise ValueError(f'{row["Method"]}/{key}: non-finite value')
        if set(row['subsets']) != set(SUBSETS):
            raise ValueError(f'{row["Method"]}: missing synthetic subset')
    fields = ['Method', 'PSNR', 'SSIM', *REAL_HAZY]
    with (ROOT / 'quantitative_comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row[k] for k in fields} for row in rows)
    subset_fields = ['Method']
    for subset in ['Mist', 'Moderate', 'Dense']:
        subset_fields.extend([f'{subset}_PSNR', f'{subset}_SSIM'])
    subset_fields.extend(REAL_HAZY)
    with (ROOT / 'quantitative_comparison_by_subset.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=subset_fields)
        writer.writeheader()
        for row in rows:
            detail = {'Method': row['Method'], **{k: row[k] for k in REAL_HAZY}}
            for subset in ['Mist', 'Moderate', 'Dense']:
                detail[f'{subset}_PSNR'] = row['subsets'][subset]['psnr']
                detail[f'{subset}_SSIM'] = row['subsets'][subset]['ssim']
            writer.writerow(detail)
    provenance = {
        'synthetic': 'visual_comparisons/metrics/{Dense,Moderate,Mist}_common_fair.csv and common_lora/*/eval_summary.json',
        'real_baselines': 'quantitative_results/realtest_nr*/**/eval_summary.json; six metrics re-evaluated on native RGB images',
        'real_multi_density': 'AOD-Net, GridDehazeNet, FFA-Net and Dehamer = macro mean of Dense/Moderate/Mist model results',
        'real_own': 'quantitative_results/own_real/*.json',
        'real_hazy': 'research/017_maritime_lora/README.md, Real-Test 500-image baseline table',
        'aggregation': 'synthetic = separate per-subset arithmetic means plus macro-mean reference; real = arithmetic mean over 500 images',
    }
    (RESULTS / 'provenance.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + '\n')
    for row in rows:
        print(row['Method'], *(f'{row[k]:.4f}' for k in fields[1:]))


if __name__ == '__main__':
    main()
