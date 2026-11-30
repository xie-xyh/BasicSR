"""Plot real and synthetic validation curves for the 018 control/Gamma probes."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[3]
INPUT = REPO_ROOT / 'research/018_photometric_pt/validation_history.csv'
OUTPUT = REPO_ROOT / 'results/018_photometric_pt/validation_curves.png'


def main():
    with INPUT.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'No validation records found in {INPUT}')
    models = sorted({row['model'] for row in rows})
    series = {}
    for model in models:
        selected = [row for row in rows if row['model'] == model]
        series[model] = {
            'iteration': [int(row['iteration']) for row in selected],
            'real_fade': [float(row['real_fade']) for row in selected],
            'dense_psnr': [float(row['dense_psnr']) for row in selected],
            'mist_psnr': [float(row['mist_psnr']) for row in selected],
            'moderate_psnr': [float(row['moderate_psnr']) for row in selected],
        }
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    panels = [
        ('real_fade', 'OWI-val100 FADE (lower is better)'),
        ('dense_psnr', 'OWH Dense internal-v2 PSNR (higher is better)'),
        ('mist_psnr', 'OWH Mist internal-v2 PSNR'),
        ('moderate_psnr', 'OWH Moderate internal-v2 PSNR'),
    ]
    colors = {'018a': '#1f77b4', '018b': '#d62728'}
    for ax, (key, title) in zip(axes.flat, panels):
        for model, values in series.items():
            ax.plot(values['iteration'], values[key], marker='o', label=model,
                    color=colors.get(model), linewidth=1.8, markersize=4)
        ax.set_title(title)
        ax.set_xlabel('Iteration')
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle('018a control vs 018b hazy-only Gamma')
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180)
    print(f'Saved {OUTPUT}')


if __name__ == '__main__':
    main()
