"""Audit teacher pseudo labels using only training-pool color/exposure statistics."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def image_stats(rgb):
    image = rgb.astype(np.float32) / 255.0
    luma = image @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    return {
        'luma_mean': float(luma.mean()),
        'luma_std': float(luma.std()),
        'sat_mean': float((image.max(axis=2) - image.min(axis=2)).mean()),
        'b_r': float((image[..., 2] - image[..., 0]).mean()),
        'dark_clip_pct': float((image < 0.02).mean() * 100.0),
    }


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', type=Path, default=REPO_ROOT / 'datasets/OWI/train')
    parser.add_argument('--pseudo-dir', type=Path, default=REPO_ROOT / 'datasets/OWI/pseudo_bila_base')
    parser.add_argument('--output-dir', type=Path, default=REPO_ROOT / 'research/018_photometric_pt')
    args = parser.parse_args()

    source_paths = {
        path.stem: path for path in args.input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    }
    pseudo_paths = {
        path.stem: path for path in args.pseudo_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    }
    missing = sorted(set(source_paths) - set(pseudo_paths))
    if missing:
        raise RuntimeError(f'Missing {len(missing)} pseudo targets, e.g. {missing[:5]}')

    rows = []
    for stem, source_path in sorted(source_paths.items()):
        pseudo_path = pseudo_paths[stem]
        source = read_rgb(source_path)
        pseudo = read_rgb(pseudo_path)
        if source.shape != pseudo.shape:
            raise ValueError(f'Size mismatch: {source_path} vs {pseudo_path}')
        src = image_stats(source)
        out = image_stats(pseudo)
        delta_l1 = float(np.abs(source.astype(np.float32) - pseudo.astype(np.float32)).mean() / 255.0)
        rows.append({
            'lq_name': source_path.name,
            'pseudo_name': pseudo_path.name,
            'delta_l1': delta_l1,
            'luma_change': out['luma_mean'] - src['luma_mean'],
            'contrast_change': out['luma_std'] - src['luma_std'],
            'sat_change': out['sat_mean'] - src['sat_mean'],
            'b_r_shift': out['b_r'] - src['b_r'],
            'teacher_dark_clip_pct': out['dark_clip_pct'],
        })

    def robust_limit(values, floor, cap):
        values = np.abs(np.asarray(values, dtype=np.float64))
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        return min(max(median + 4 * 1.4826 * mad, floor), cap)

    limits = {
        'abs_luma_change': robust_limit([r['luma_change'] for r in rows], 0.15, 0.30),
        'abs_sat_change': robust_limit([r['sat_change'] for r in rows], 0.06, 0.15),
        'abs_b_r_shift': robust_limit([r['b_r_shift'] for r in rows], 0.06, 0.10),
        'dark_clip_pct': min(max(float(np.percentile([r['teacher_dark_clip_pct'] for r in rows], 99)), 1.0), 3.0),
    }
    for row in rows:
        reasons = []
        if abs(row['luma_change']) > limits['abs_luma_change']:
            reasons.append('luma_outlier')
        if abs(row['sat_change']) > limits['abs_sat_change']:
            reasons.append('saturation_outlier')
        if abs(row['b_r_shift']) > limits['abs_b_r_shift']:
            reasons.append('blue_or_warm_color_outlier')
        if row['teacher_dark_clip_pct'] > limits['dark_clip_pct']:
            reasons.append('dark_clip_outlier')
        row['reject_reason'] = ';'.join(reasons)
        row['accepted'] = int(not reasons)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / 'pseudo_bila_audit.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    accepted = [r['lq_name'] for r in rows if r['accepted']]
    rejected = [r['lq_name'] for r in rows if not r['accepted']]
    (args.output_dir / 'pseudo_bila_accepted.txt').write_text('\n'.join(accepted) + '\n')
    (args.output_dir / 'pseudo_bila_rejected.txt').write_text('\n'.join(rejected) + ('\n' if rejected else ''))
    summary = {
        'n_input': len(rows), 'n_accepted': len(accepted), 'n_rejected': len(rejected),
        'limits': limits,
        'rule': 'Reject any sample outside all four robust/absolute gates; no real-test statistics used',
        'audit_csv': str(csv_path.relative_to(REPO_ROOT)),
        'exclude_file': str((args.output_dir / 'pseudo_bila_rejected.txt').relative_to(REPO_ROOT)),
        'rejected_examples': [r for r in rows if not r['accepted']][:20],
    }
    (args.output_dir / 'pseudo_bila_audit_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'rejected_examples'}, indent=2, ensure_ascii=False))
    print('First rejected:', rejected[:20])


if __name__ == '__main__':
    main()
