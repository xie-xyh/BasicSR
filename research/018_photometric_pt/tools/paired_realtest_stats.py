"""Paired full-set contrasts against 015e, with fixed-seed bootstrap intervals."""
import csv
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
METRICS = [
    ('fade', 'FADE', -1.0),
    ('niqe', 'NIQE', -1.0),
    ('brisque', 'BRISQUE', -1.0),
    ('musiq', 'MUSIQ', 1.0),
    ('maniqa', 'MANIQA', 1.0),
    ('clipiqa', 'CLIP-IQA', 1.0),
]


def read_rows(path):
    with path.open(newline='') as handle:
        return {row['name']: row for row in csv.DictReader(handle)}


def main():
    comparison_path = REPO_ROOT / 'research/018_photometric_pt/evaluation_comparison.json'
    entries = json.loads(comparison_path.read_text())
    base_path = REPO_ROOT / entries[0]['source']
    base = read_rows(base_path.parent / 'realtest_per_image.csv')
    assert entries[0]['n_real'] == len(base) == 500
    rng = np.random.default_rng(20261201)
    bootstrap_indices = rng.integers(0, len(base), size=(5000, len(base)))
    result = {
        'protocol': 'Paired per-image improvement relative to 015e; positive is better for every signed delta',
        'n_real': len(base), 'bootstrap_samples': 5000, 'seed': 20261201,
        'interval': 'Percentile 95% CI for the paired mean; descriptive, not a claim of GT fidelity',
        'models': [],
    }
    markdown = [
        '# 500 图逐图配对统计', '',
        '所有 Δ 均按“正数更好”统一方向；区间为固定种子 5,000 次配对 bootstrap 的均值 95% 区间，不是有 GT 的真实保真度证明。', '',
        '| 模型 | ΔFADE [95% CI] | ΔNIQE | ΔBRISQUE | ΔMUSIQ | F/N/B 同改善 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for entry in entries[1:]:
        source = REPO_ROOT / entry['source']
        candidate = read_rows(source.parent / 'realtest_per_image.csv')
        assert set(candidate) == set(base) and len(candidate) == 500
        model = {'label': entry['label'], 'source': entry['source'], 'metrics': {}}
        for key, label, direction in METRICS:
            delta = np.array([
                direction * (float(candidate[name][key]) - float(base[name][key]))
                for name in sorted(base)
            ])
            means = delta[bootstrap_indices].mean(axis=1)
            model['metrics'][label] = {
                'mean_signed_improvement': float(delta.mean()),
                'ci95': [float(value) for value in np.quantile(means, [0.025, 0.975])],
                'n_improved': int((delta > 0).sum()),
                'improved_fraction': float((delta > 0).mean()),
            }
        all_three = np.mean([
            all(float(candidate[name][key]) < float(base[name][key]) for key in ('fade', 'niqe', 'brisque'))
            for name in sorted(base)
        ])
        model['all_fade_niqe_brisque_improved_fraction'] = float(all_three)
        result['models'].append(model)
        fade = model['metrics']['FADE']
        markdown.append(
            f'| {entry["label"]} | {fade["mean_signed_improvement"]:+.4f} '
            f'[{fade["ci95"][0]:+.4f}, {fade["ci95"][1]:+.4f}] | '
            f'{model["metrics"]["NIQE"]["mean_signed_improvement"]:+.4f} | '
            f'{model["metrics"]["BRISQUE"]["mean_signed_improvement"]:+.4f} | '
            f'{model["metrics"]["MUSIQ"]["mean_signed_improvement"]:+.4f} | {all_three:.1%} |')
    output_json = REPO_ROOT / 'research/018_photometric_pt/paired_realtest_statistics.json'
    output_md = REPO_ROOT / 'research/018_photometric_pt/paired_realtest_statistics.md'
    output_json.write_text(json.dumps(result, indent=2) + '\n')
    output_md.write_text('\n'.join(markdown) + '\n')
    print(f'Saved {output_json} and {output_md}')


if __name__ == '__main__':
    main()
