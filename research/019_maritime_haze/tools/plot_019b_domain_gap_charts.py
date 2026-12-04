#!/usr/bin/env python3
"""Generate publication-grade 6-panel summary figure for 019b training & Sim-to-Real domain gap."""
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / 'research/019_maritime_haze'
FIG_DIR = OUT_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_training_curves():
    """Load 019b (from merged scalars json) and 019a (from README/SwanLab table)."""
    c_019b_val = {
        10: (26.3572, 0.9484), 20: (27.2963, 0.9525), 30: (27.8421, 0.9543),
        40: (27.9661, 0.9547), 50: (27.9827, 0.9547), 60: (28.0140, 0.9546),
        70: (27.9773, 0.9546), 80: (27.9997, 0.9548), 90: (28.0375, 0.9548),
        100: (28.0305, 0.9548),
    }
    c_019a_val = {
        10: (23.3401, 0.9332), 20: (24.4286, 0.9417), 30: (24.6997, 0.9439),
        40: (24.9054, 0.9452), 50: (24.9970, 0.9460), 60: (24.9817, 0.9457),
        70: (25.1646, 0.9463), 80: (25.1431, 0.9459), 90: (25.0088, 0.9448),
        100: (25.0411, 0.9451),
    }
    return c_019a_val, c_019b_val


def main():
    summary = json.load(open(OUT_DIR / 'eval_019b_domain_gap_summary.json', 'r', encoding='utf-8'))
    paired = summary['paired_cross_domain']
    owh_r = summary['owh_real_test_500_rgb']
    mh_r = summary['maritimehaze_real_test_2000_rgb']

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.5,
        'axes.titlesize': 11,
        'axes.titleweight': 'bold',
        'axes.grid': True,
        'grid.alpha': 0.28,
        'grid.linestyle': '--',
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    C_HAZY = '#7f8c8d'
    C_015E = '#d95f02'
    C_019A = '#7570b3'
    C_019B = '#1b9e77'

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.6), dpi=180)
    fig.patch.set_facecolor('white')
    fig.suptitle(
        '019b MaritimeSFNet-V2 (gt512, r=[512,768]) Training, Cross-Domain Synthetic & Sim-to-Real Domain Gap Analysis',
        fontsize=14, fontweight='bold', y=0.985, color='#16243b',
    )

    # --- Panel A: 100k Validation Curve (019b vs 019a) ---
    ax = axes[0, 0]
    c_a, c_b = load_training_curves()
    xs = sorted(c_b.keys())
    ax.plot(xs, [c_a[x][0] for x in xs], 'o--', color=C_019A, lw=2.0, ms=5.5, label='019a (gt256, 5.4% FoV)')
    ax.plot(xs, [c_b[x][0] for x in xs], 's-', color=C_019B, lw=2.5, ms=6.0, label='019b (gt512, r=[512,768])')
    ax.axvline(15, color='#95a5a6', ls=':', lw=1.4, label='15k B16G1→B8G2 DDP switch')
    ax.annotate('Best 28.04 dB\n(@90k)', xy=(90, 28.0375), xytext=(62, 27.15),
                arrowprops=dict(arrowstyle='->', color=C_019B, lw=1.2), fontsize=8.5, fontweight='bold', color=C_019B)
    ax.annotate('Peak 25.16 dB (@70k)\nFinal 25.04 dB', xy=(70, 25.1646), xytext=(45, 23.6),
                arrowprops=dict(arrowstyle='->', color=C_019A, lw=1.2), fontsize=8.5, color=C_019A)
    ax.set_title('(A) 100k Validation Curve (MaritimeHaze-val-fast320)')
    ax.set_xlabel('Training Iteration (×1k)')
    ax.set_ylabel('PSNR (dB) ↑')
    ax.set_ylim(22.8, 28.8)
    ax.legend(loc='lower right', fontsize=8.2, framealpha=0.92)

    # --- Panel B: 2x2 Synthetic Cross-Domain PSNR ---
    ax = axes[0, 1]
    e019a_mh = json.load(open(OUT_DIR / 'eval_019a_results.json', 'r', encoding='utf-8'))
    mh_015e = paired['maritimehaze_test_1600']['015e']
    mh_019b = paired['maritimehaze_test_1600']['019b']
    owh_syn = paired['owh_common_fair_280']

    cats = ['MH-1600\nAll', 'MH\nDense', 'MH\nModerate', 'MH\nMist', 'MH\nNearClr', 'OWH-280\nCommon']
    v_015e = [
        mh_015e['overall_paired_test']['psnr'],
        mh_015e['per_regime']['dense_seafog']['psnr'],
        mh_015e['per_regime']['moderate_seafog']['psnr'],
        mh_015e['per_regime']['light_mist']['psnr'],
        mh_015e['per_regime']['near_clear_guard']['psnr'],
        owh_syn['015e']['macro_avg']['psnr'],
    ]
    v_019a = [
        e019a_mh['overall_paired_test']['psnr'],
        e019a_mh['per_regime']['dense_seafog']['psnr'],
        e019a_mh['per_regime']['moderate_seafog']['psnr'],
        e019a_mh['per_regime']['light_mist']['psnr'],
        e019a_mh['per_regime']['near_clear_guard']['psnr'],
        owh_syn['019a']['macro_avg']['psnr'],
    ]
    v_019b = [
        mh_019b['overall_paired_test']['psnr'],
        mh_019b['per_regime']['dense_seafog']['psnr'],
        mh_019b['per_regime']['moderate_seafog']['psnr'],
        mh_019b['per_regime']['light_mist']['psnr'],
        mh_019b['per_regime']['near_clear_guard']['psnr'],
        owh_syn['019b']['macro_avg']['psnr'],
    ]
    x = np.arange(len(cats))
    w = 0.26
    b1 = ax.bar(x - w, v_015e, w, color=C_015E, label='015e (Old OWH)')
    b2 = ax.bar(x, v_019a, w, color=C_019A, label='019a (MH gt256)')
    b3 = ax.bar(x + w, v_019b, w, color=C_019B, label='019b (MH gt512)')
    for bars in (b1, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f'{h:.1f}', ha='center', va='bottom', fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.4)
    ax.set_ylabel('PSNR (dB) ↑')
    ax.set_ylim(14, 39)
    ax.set_title('(B) 2×2 Cross-Domain Synthetic Evaluation (PSNR)')
    ax.legend(loc='upper left', fontsize=8.0, ncol=3, framealpha=0.92)

    # --- Panel C: OWH/real-test (500) Relative Improvement vs Hazy Input ---
    ax = axes[0, 2]
    m_specs = [
        ('FADE↓', 'fade', -1),
        ('NIQE↓', 'niqe', -1),
        ('BRISQUE↓', 'brisque', -1),
        ('MUSIQ↑', 'musiq', +1),
        ('MANIQA↑', 'maniqa', +1),
        ('CLIP-IQA↑', 'clipiqa', +1),
    ]
    h_m = owh_r['hazy']['means']
    x = np.arange(len(m_specs))
    w = 0.25
    for i, (arm, col, lbl) in enumerate([('015e', C_015E, '015e (Old OWH)'), ('019a', C_019A, '019a (MH gt256)'), ('019b', C_019B, '019b (MH gt512)')]):
        vals = []
        for _, key, sign in m_specs:
            base = h_m[key]
            cur = owh_r[arm]['means'][key]
            pct = sign * (cur - base) / abs(base) * 100.0
            vals.append(pct)
        bars = ax.bar(x + (i - 1) * w, vals, w, color=col, label=lbl)
        if arm in ('015e', '019b'):
            for bar, val in zip(bars, vals):
                va = 'bottom' if val >= 0 else 'top'
                dy = 0.8 if val >= 0 else -1.0
                ax.text(bar.get_x() + bar.get_width() / 2, val + dy, f'{val:+.1f}%', ha='center', va=va, fontsize=6.8)
    ax.axhline(0, color='#2c3e50', lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in m_specs], fontsize=8.3)
    ax.set_ylabel('Relative Gain vs Hazy Input (%) ↑ better')
    ax.set_ylim(-16, 48)
    ax.set_title('(C) OWH/real-test (500) NR-IQA Gain vs Hazy Input')
    ax.legend(loc='upper right', fontsize=8.0, framealpha=0.92)

    # --- Panel D: OWH/real-test Stratified by Fog Density (MUSIQ & NIQE) ---
    ax = axes[1, 0]
    csv_root = REPO_ROOT / 'results/019b_domain_gap_eval/owh_real500'
    owh_rows = {arm: {r['name']: r for r in csv.DictReader(open(csv_root / f'{arm}.csv'))} for arm in ['hazy', '015e', '019a', '019b']}
    names = sorted(owh_rows['hazy'].keys())
    strata = [
        ('Light\n(<2.5)', [n for n in names if float(owh_rows['hazy'][n]['fade']) < 2.5]),
        ('Moderate\n(2.5–4.5)', [n for n in names if 2.5 <= float(owh_rows['hazy'][n]['fade']) < 4.5]),
        ('Dense\n(4.5–7.0)', [n for n in names if 4.5 <= float(owh_rows['hazy'][n]['fade']) < 7.0]),
        ('Extreme\n(≥7.0)', [n for n in names if float(owh_rows['hazy'][n]['fade']) >= 7.0]),
    ]
    sx = np.arange(len(strata))
    mus_015e = [np.mean([float(owh_rows['015e'][n]['musiq']) for n in sub]) for _, sub in strata]
    mus_019b = [np.mean([float(owh_rows['019b'][n]['musiq']) for n in sub]) for _, sub in strata]
    niq_015e = [np.mean([float(owh_rows['015e'][n]['niqe']) for n in sub]) for _, sub in strata]
    niq_019b = [np.mean([float(owh_rows['019b'][n]['niqe']) for n in sub]) for _, sub in strata]

    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    l1 = ax.plot(sx, mus_015e, 'o--', color=C_015E, lw=2.0, label='015e MUSIQ ↑')
    l2 = ax.plot(sx, mus_019b, 's-', color=C_019B, lw=2.4, label='019b MUSIQ ↑')
    l3 = ax2.plot(sx, niq_015e, '^:', color='#e67e22', lw=1.8, alpha=0.85, label='015e NIQE ↓')
    l4 = ax2.plot(sx, niq_019b, 'd-', color='#16a085', lw=1.8, alpha=0.85, label='019b NIQE ↓')
    for i in range(len(strata)):
        d_m = mus_019b[i] - mus_015e[i]
        ax.text(sx[i], max(mus_019b[i], mus_015e[i]) + 0.55, f'{d_m:+.2f}', ha='center', fontsize=8.0, color=C_019B, fontweight='bold')
    ax.set_xticks(sx)
    ax.set_xticklabels([f'{lbl}\nn={len(sub)}' for lbl, sub in strata], fontsize=8.3)
    ax.set_ylabel('MUSIQ ↑', color='#1b4f72')
    ax2.set_ylabel('NIQE ↓ (lower better)', color='#7d6608')
    ax.set_ylim(44, 61)
    ax2.set_ylim(4.0, 7.6)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc='lower left', fontsize=7.8, ncol=2, framealpha=0.92)
    ax.set_title('(D) OWH/real-test by Fog Density: 019b Leads Hardest Fog')

    # --- Panel E: Physical Fidelity & Tail Artifact Risk (OWH/real-test 500) ---
    ax = axes[1, 1]
    def _p95_abs(arm, key):
        return float(np.percentile([abs(float(owh_rows[arm][n][key])) for n in names], 95))
    def _mean_v(arm, key):
        return float(np.mean([float(owh_rows[arm][n][key]) for n in names]))

    art_labels = ['Sky Cast\n|Δ(B-R)|×100', 'Sky Cast\np95×100', 'Dark Clip\nMean (%)', 'Bright Clip\nMean (%)', 'Smooth HF\nGrain']
    a_015e = [
        _mean_v('015e', 'sky_b_minus_r_delta') * 100,
        _p95_abs('015e', 'sky_b_minus_r_delta') * 100,
        _mean_v('015e', 'dark_clip_pct'),
        _mean_v('015e', 'bright_clip_pct'),
        _mean_v('015e', 'smooth_hf'),
    ]
    a_019a = [
        _mean_v('019a', 'sky_b_minus_r_delta') * 100,
        _p95_abs('019a', 'sky_b_minus_r_delta') * 100,
        _mean_v('019a', 'dark_clip_pct'),
        _mean_v('019a', 'bright_clip_pct'),
        _mean_v('019a', 'smooth_hf'),
    ]
    a_019b = [
        _mean_v('019b', 'sky_b_minus_r_delta') * 100,
        _p95_abs('019b', 'sky_b_minus_r_delta') * 100,
        _mean_v('019b', 'dark_clip_pct'),
        _mean_v('019b', 'bright_clip_pct'),
        _mean_v('019b', 'smooth_hf'),
    ]
    # Normalize each bar group to 015e = 100% so all 5 physical risks fit on one crisp scale!
    x = np.arange(len(art_labels))
    w = 0.25
    r_015e = [100.0] * len(art_labels)
    r_019a = [100.0 * a_019a[i] / a_015e[i] for i in range(len(art_labels))]
    r_019b = [100.0 * a_019b[i] / a_015e[i] for i in range(len(art_labels))]
    b1 = ax.bar(x - w, r_015e, w, color=C_015E, label='015e (100% baseline)')
    b2 = ax.bar(x, r_019a, w, color=C_019A, label='019a (MH gt256)')
    b3 = ax.bar(x + w, r_019b, w, color=C_019B, label='019b (MH gt512)')
    for i, bar in enumerate(b3):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f'{h:.0f}%\n({a_019b[i]:.2f})', ha='center', va='bottom', fontsize=7.1, fontweight='bold', color=C_019B)
    for i, bar in enumerate(b1):
        ax.text(bar.get_x() + bar.get_width() / 2, 102.5, f'{a_015e[i]:.2f}', ha='center', va='bottom', fontsize=6.9, color=C_015E)
    ax.set_xticks(x)
    ax.set_xticklabels(art_labels, fontsize=8.0)
    ax.set_ylabel('Relative Artifact / Distortion Level (% of 015e) ↓')
    ax.set_ylim(0, 125)
    ax.set_title('(E) Physical Fidelity: Color Cast, Clipping & Noise ↓')
    ax.legend(loc='upper right', fontsize=7.8, framealpha=0.92)

    # --- Panel F: Unseen Camera vs In-Train-Source Camera Domain Effect (dL1 & ΔMUSIQ) ---
    ax = axes[1, 2]
    src_list = [
        ('foggy_shipinsseg_realfog', 'foggy_ship*\n(Unseen)', True),
        ('__OWH_REAL__', 'OWH-real*\n(Unseen)', True),
        ('lars_v1', 'lars_v1\n(In-Train)', False),
        ('mvtd_keyframes', 'mvtd\n(In-Train)', False),
        ('waterscenes_mini', 'watersc.\n(In-Train)', False),
        ('owh_mixed_clear', 'owh_mix\n(In-Train)', False),
        ('wsodd', 'wsodd\n(In-Train)', False),
        ('wutdet_partA', 'wutdet\n(In-Train)', False),
    ]
    dl1_ratios = []
    dmusiq_vals = []
    colors_f = []
    for key, lbl, unseen in src_list:
        if key == '__OWH_REAL__':
            m15 = owh_r['015e']['means']
            m19 = owh_r['019b']['means']
        else:
            m15 = mh_r['015e']['per_source'][key]['means']
            m19 = mh_r['019b']['per_source'][key]['means']
        dl1_ratios.append(m19['dL1_vs_hazy'] / max(1e-6, m15['dL1_vs_hazy']) * 100.0)
        dmusiq_vals.append(m19['musiq'] - m15['musiq'])
        colors_f.append('#1b9e77' if unseen else '#5d6d7e')

    x = np.arange(len(src_list))
    bars = ax.bar(x, dl1_ratios, 0.56, color=colors_f, alpha=0.88)
    ax.axhline(100, color=C_015E, ls='--', lw=1.2, label='015e strength (100%)')
    for i, (bar, r, dm) in enumerate(zip(bars, dl1_ratios, dmusiq_vals)):
        ax.text(bar.get_x() + bar.get_width() / 2, r + 2.5, f'{r:.0f}%\nΔM{dm:+.1f}', ha='center', va='bottom', fontsize=7.0,
                fontweight='bold' if i < 2 else 'normal', color='#145a32' if i < 2 else '#2c3e50')
    ax.axvline(1.5, color='#c0392b', ls=':', lw=1.4)
    ax.text(0.5, 118, 'Unseen Cameras', ha='center', fontsize=8.2, fontweight='bold', color='#1b9e77')
    ax.text(4.5, 118, 'In-Train-GT Sources (ISP Shortcut)', ha='center', fontsize=8.2, fontweight='bold', color='#5d6d7e')
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in src_list], fontsize=7.5)
    ax.set_ylabel('019b / 015e Dehazing Strength Ratio (dL1 %) ')
    ax.set_ylim(0, 128)
    ax.set_title('(F) Unseen vs In-Train-Source Real Cameras (N=2,500)')
    ax.legend(loc='lower left', fontsize=8.0, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_fig = FIG_DIR / '07_019b_training_and_domain_gap_charts.png'
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)
    print(f'[plot] Saved {out_fig}', flush=True)


if __name__ == '__main__':
    main()
