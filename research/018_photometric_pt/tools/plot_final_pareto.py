"""Plot the real-test versus synthetic-retention trade-off from completed summaries."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[3]
INPUT = REPO_ROOT / 'research/018_photometric_pt/evaluation_comparison.json'
OUTPUT = REPO_ROOT / 'results/018_photometric_pt/real_synthetic_pareto.png'
STYLE = {
    '015e frozen base': ('#202020', 's', (-12, 10), 'right', '015e base'),
    '017n CLIP conservative': ('#16855b', '*', (-10, 10), 'right', '017n balanced'),
    '017o CLIP strong': ('#be3c35', '*', (8, -16), 'left', '017o strong'),
    '017q zero-shot calibrated': ('#4878b0', 'o', (8, 8), 'left', '017q zero-shot'),
    '018a control @8k': ('#777777', '^', (8, 14), 'left', '018a @8k'),
    '018a control @6k': ('#999999', '^', (8, -18), 'left', '018a @6k'),
    '018e pseudo conservative @2k': ('#c88422', 'D', (-10, -20), 'right', '018e pseudo @2k'),
}


def main():
    rows = json.loads(INPUT.read_text())
    if len(rows) != 7:
        raise RuntimeError(f'Expected seven complete evaluations including 018a@8k, got {len(rows)}')
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    for row in rows:
        color, marker, offset, align, label = STYLE[row['label']]
        size = 180 if marker == '*' else 70
        ax.scatter(row['FADE'], row['syn_dense_psnr'], s=size, marker=marker,
                   color=color, edgecolor='white', linewidth=0.6, zorder=3)
        ax.annotate(label, (row['FADE'], row['syn_dense_psnr']),
                    xytext=offset, textcoords='offset points', fontsize=9, color=color, ha=align)
    ax.set_xlabel('Real maritime FADE on 500 images (lower is better)')
    ax.set_ylabel('Dense internal-v2 PSNR on 94 pairs (higher is better)')
    ax.set_title('Real–synthetic trade-off: no single setting dominates every use case')
    ax.grid(alpha=0.22, linestyle='--')
    ax.set_xlim(1.65, 2.70)
    ax.set_ylim(23.95, 27.20)
    fig.text(0.01, 0.012,
             'Same eval_017_realtest.py protocol. Dense-v2 is an internal validation subset, not the official 2,711-pair test.',
             fontsize=8, color='#555555')
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=200)
    print(f'Saved {OUTPUT}')


if __name__ == '__main__':
    main()
