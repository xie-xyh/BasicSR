"""Curate publication-grade Top-10 dehazing showcase images per OWH synthetic subset
with strictly separated physical haze-density tiers (Mist vs Moderate vs Dense).

Selection objective:
    1. Physically distinguishable haze-density progression across Mist (Light),
       Moderate (Medium), and Dense (Heavy) using four strictly non-overlapping
       input-haze bands separated by explicit guard gaps:
         - Effective Koschmieder haze opacity  alpha = 1 - Cov(I, J) / Var(J)
         - Contrast attenuation                c_att = 1 - std(I) / std(J)
         - Input PSNR_in and SSIM_in
    2. Top-tier restored output quality ("去雾之后很好") + strong restoration gain
       ("去雾对比震撼") + rich maritime scene structure + positive gain over 004a.

Outputs under `<results_dir>/top10_paper_showcase/`:
    - all_2711_metrics.csv
    - top10_summary.csv
    - SELECTION_LOGIC.md
    - overview_<subset>_top10.png (annotated 10-row contact sheet)
    - overview_density_progression_top3.png (cross-tier Light->Moderate->Dense sheet)
    - <subset>/rank01_<stem>/{01_hazy.png, 02_014d.png, 03_gt.png, [04_004a.png], triplet_annotated.png}
"""
import argparse
import csv
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
import yaml
from torchvision.transforms.functional import normalize

from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim
from basicsr.utils import img2tensor

REPO_ROOT = Path(__file__).resolve().parents[3]

# Strictly non-overlapping haze-density bands with guard gaps across all four input axes:
#   Mist:     alpha [0.32, 0.48], c_att [0.25, 0.44], PSNR_in [14.8, 18.8], SSIM_in [0.81, 0.91]
#   Moderate: alpha [0.58, 0.71], c_att [0.48, 0.64], PSNR_in [11.5, 13.8], SSIM_in [0.70, 0.78]
#   Dense:    alpha [0.79, 1.00], c_att [0.70, 1.00], PSNR_in [ 0.0, 11.2], SSIM_in [0.00, 0.69]
DENSITY_BANDS = {
    'OWH-Mist-test': {
        'label': 'Light Haze (Mist)',
        'alpha': (0.32, 0.48),
        'alpha_center': 0.41,
        'c_att': (0.25, 0.44),
        'psnr_in': (14.8, 18.8),
        'ssim_in': (0.81, 0.91),
        'pout_pct': 55,
        'sout_pct': 55,
        'struct_pct': 30,
    },
    'OWH-Moderate-test': {
        'label': 'Medium Haze (Moderate)',
        'alpha': (0.58, 0.71),
        'alpha_center': 0.65,
        'c_att': (0.48, 0.64),
        'psnr_in': (11.5, 13.8),
        'ssim_in': (0.70, 0.78),
        'pout_pct': 50,
        'sout_pct': 50,
        'struct_pct': 30,
    },
    'OWH-Dense-test': {
        'label': 'Heavy Haze (Dense)',
        'alpha': (0.79, 1.00),
        'alpha_center': None,  # monotonic: denser is better inside Dense
        'c_att': (0.70, 1.00),
        'psnr_in': (0.0, 11.2),
        'ssim_in': (0.0, 0.69),
        'pout_pct': 50,
        'sout_pct': 50,
        'struct_pct': 30,
    },
}


def _read_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f'Cannot read image: {path}')
    return img


def _gt_structure_score(gt_bgr: np.ndarray) -> float:
    """Mean Sobel gradient magnitude + 85th-percentile edge strength (filters flat sky/sea)."""
    gray = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    return float(0.5 * grad_mag.mean() + 0.5 * np.percentile(grad_mag, 85))


def _physical_haze_metrics(lq_bgr: np.ndarray, gt_bgr: np.ndarray) -> tuple[float, float]:
    """Paired Koschmieder optical haze opacity alpha=1-t_eff and contrast attenuation."""
    gt_f = gt_bgr.astype(np.float32) / 255.0
    lq_f = lq_bgr.astype(np.float32) / 255.0
    g_m, l_m = float(gt_f.mean()), float(lq_f.mean())
    cov = float(np.mean((lq_f - l_m) * (gt_f - g_m)))
    var = float(np.mean((gt_f - g_m) ** 2)) + 1e-8
    t_eff = float(np.clip(cov / var, 0.0, 1.0))
    alpha = 1.0 - t_eff
    c_att = float(1.0 - np.clip(float(lq_f.std()) / (float(gt_f.std()) + 1e-8), 0.0, 1.0))
    return alpha, c_att


def _eval_one_pair(args):
    subset, gt_path, lq_path, out_path, base_path = args
    gt = _read_bgr(gt_path)
    lq = _read_bgr(lq_path)
    out = _read_bgr(out_path)
    h, w = gt.shape[:2]
    if lq.shape[:2] != (h, w):
        h, w = min(h, lq.shape[0]), min(w, lq.shape[1])
        gt, lq = gt[:h, :w], lq[:h, :w]
    if out.shape[:2] != (h, w):
        out = out[:h, :w]

    psnr_in = float(calculate_psnr(lq, gt, crop_border=0, test_y_channel=False))
    ssim_in = float(calculate_ssim(lq, gt, crop_border=0, test_y_channel=False))
    psnr_out = float(calculate_psnr(out, gt, crop_border=0, test_y_channel=False))
    ssim_out = float(calculate_ssim(out, gt, crop_border=0, test_y_channel=False))
    mse_in = float(np.mean(((lq.astype(np.float32) - gt.astype(np.float32)) / 255.0) ** 2))
    mse_out = float(np.mean(((out.astype(np.float32) - gt.astype(np.float32)) / 255.0) ** 2))
    err_red = float(1.0 - mse_out / max(mse_in, 1e-12))
    struct_gt = _gt_structure_score(gt)
    alpha, c_att = _physical_haze_metrics(lq, gt)

    psnr_base = None
    ssim_base = None
    if base_path is not None and base_path.is_file():
        base = _read_bgr(base_path)[:h, :w]
        psnr_base = float(calculate_psnr(base, gt, crop_border=0, test_y_channel=False))
        ssim_base = float(calculate_ssim(base, gt, crop_border=0, test_y_channel=False))

    return {
        'subset': subset,
        'stem': gt_path.stem,
        'filename': gt_path.name,
        'height': h,
        'width': w,
        'haze_opacity': alpha,
        'contrast_atten': c_att,
        'psnr_in': psnr_in,
        'ssim_in': ssim_in,
        'psnr_out': psnr_out,
        'ssim_out': ssim_out,
        'delta_psnr': psnr_out - psnr_in,
        'delta_ssim': ssim_out - ssim_in,
        'mse_reduction_pct': err_red * 100.0,
        'gt_structure': struct_gt,
        'psnr_004a': psnr_base,
        'ssim_004a': ssim_base,
        'delta_vs_004a': (psnr_out - psnr_base) if psnr_base is not None else None,
        'gt_path': str(gt_path),
        'lq_path': str(lq_path),
        'out_path': str(out_path),
        'base_path': str(base_path) if (base_path is not None and base_path.is_file()) else '',
    }


def _minmax(vals: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(vals)), float(np.max(vals))
    if hi - lo < 1e-12:
        return np.zeros_like(vals, dtype=np.float64)
    return (vals - lo) / (hi - lo)


@torch.no_grad()
def _compute_lpips_pair(loss_fn, img_path: Path, gt_path: Path) -> float:
    im = _read_bgr(img_path).astype(np.float32) / 255.0
    gt = _read_bgr(gt_path).astype(np.float32) / 255.0
    h, w = min(im.shape[0], gt.shape[0]), min(im.shape[1], gt.shape[1])
    im, gt = im[:h, :w], gt[:h, :w]
    t_im, t_gt = img2tensor([im, gt], bgr2rgb=True, float32=True)
    normalize(t_im, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], inplace=True)
    normalize(t_gt, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], inplace=True)
    return float(loss_fn(t_im.unsqueeze(0).cuda(), t_gt.unsqueeze(0).cuda()).item())


def _put_fitted_text(canvas: np.ndarray, text: str, x: int, y: int, max_w: int,
                     base_scale: float, color: tuple, thickness: int) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = base_scale
    while scale > 0.30:
        (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
        if tw <= max_w:
            break
        scale -= 0.03
    cv2.putText(canvas, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _annotate_panel(img: np.ndarray, title: str, subtitle: str, target_w: int = 480) -> np.ndarray:
    h, w = img.shape[:2]
    scale = target_w / float(w)
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (target_w, new_h), interpolation=cv2.INTER_AREA)
    bar_h = 54
    canvas = np.full((new_h + bar_h, target_w, 3), 248, dtype=np.uint8)
    canvas[bar_h:, :] = resized
    max_w = target_w - 16
    _put_fitted_text(canvas, title, 8, 22, max_w, 0.56, (20, 20, 20), 2)
    _put_fitted_text(canvas, subtitle, 8, 44, max_w, 0.46, (45, 75, 130), 1)
    return canvas


def _make_triplet(row: dict, target_w: int = 480) -> np.ndarray:
    lq = _read_bgr(Path(row['lq_path']))
    out = _read_bgr(Path(row['out_path']))
    gt = _read_bgr(Path(row['gt_path']))
    rank_prefix = f"#{row['rank']:02d} " if 'rank' in row else ''
    p1 = _annotate_panel(
        lq, f"{rank_prefix}Hazy ({row['stem']} | opacity {row['haze_opacity']:.2f})",
        f"PSNR {row['psnr_in']:.2f} | SSIM {row['ssim_in']:.3f} | LPIPS {row['lpips_in']:.3f} | Catt {row['contrast_atten']:.2f}",
        target_w=target_w)
    v4_tag = f" | +{row['delta_vs_004a']:.2f} vs 004a" if row.get('delta_vs_004a') is not None else ''
    p2 = _annotate_panel(
        out, f"014d (+{row['delta_psnr']:.2f} dB{v4_tag})",
        f"PSNR {row['psnr_out']:.2f} | SSIM {row['ssim_out']:.4f} | LPIPS {row['lpips_out']:.3f}",
        target_w=target_w)
    p3 = _annotate_panel(
        gt, "Ground Truth (Clear)",
        f"{row['width']}x{row['height']} | MSE -{row['mse_reduction_pct']:.1f}%",
        target_w=target_w)
    sep = np.full((p1.shape[0], 8, 3), 255, dtype=np.uint8)
    return np.concatenate([p1, sep, p2, sep, p3], axis=1)


def _pad_to_width(img: np.ndarray, width: int) -> np.ndarray:
    if img.shape[1] >= width:
        return img
    pad = np.full((img.shape[0], width - img.shape[1], 3), 255, dtype=np.uint8)
    return np.concatenate([img, pad], axis=1)


def _density_fit_values(rows: list[dict], band: dict) -> np.ndarray:
    alphas = np.array([r['haze_opacity'] for r in rows], dtype=np.float64)
    center = band['alpha_center']
    if center is None:
        return alphas  # Dense: higher opacity preferred
    half_w = max(0.5 * (band['alpha'][1] - band['alpha'][0]), 1e-6)
    return 1.0 - np.abs(alphas - center) / half_w


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--official-cfg',
        default='options/test/MaritimeSFNet/test_MaritimeSFNet_014d_owh_official.yml',
        type=Path)
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--baseline-004a-dir', default='results/004a_dense_eval/visualization', type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / args.official_cfg).read_text())
    exp_name = cfg['name']
    suffix = cfg['val'].get('suffix') or exp_name
    results_dir = REPO_ROOT / 'results' / exp_name
    showcase_dir = results_dir / 'top10_paper_showcase'
    showcase_dir.mkdir(parents=True, exist_ok=True)

    # Map subset -> 004a dir if present
    base_root = REPO_ROOT / args.baseline_004a_dir
    base_map = {}
    if base_root.is_dir():
        for sub_dir in base_root.iterdir():
            if sub_dir.is_dir():
                name_low = sub_dir.name.lower()
                if 'dense' in name_low:
                    base_map['OWH-Dense-test'] = sub_dir
                elif 'mist' in name_low:
                    base_map['OWH-Mist-test'] = sub_dir
                elif 'moderate' in name_low:
                    base_map['OWH-Moderate-test'] = sub_dir

    all_rows = []
    for _, ds in sorted(cfg['datasets'].items()):
        subset = ds['name']
        gt_dir = REPO_ROOT / ds['dataroot_gt']
        lq_dir = REPO_ROOT / ds['dataroot_lq']
        out_dir = results_dir / 'visualization' / subset
        gt_files = sorted(p for p in gt_dir.iterdir() if p.is_file())

        tasks = []
        base_sub = base_map.get(subset)
        for gt_p in gt_files:
            lq_p = lq_dir / gt_p.name
            out_p = out_dir / f'{gt_p.stem}_{suffix}.png'
            if not out_p.is_file():
                out_p = out_dir / f'{gt_p.stem}.png'
            base_p = None
            if base_sub is not None:
                cands = list(base_sub.glob(f'{gt_p.stem}_*')) or list(base_sub.glob(f'{gt_p.stem}.*'))
                if cands:
                    base_p = cands[0]
            tasks.append((subset, gt_p, lq_p, out_p, base_p))

        print(f'Scoring {subset} ({len(tasks)} pairs)...', flush=True)
        with ThreadPoolExecutor(max_workers=12) as ex:
            rows = list(ex.map(_eval_one_pair, tasks))
        all_rows.extend(rows)

    # Write full 2,711 metrics table (now including physical haze_opacity and contrast_atten)
    csv_fields = [
        'subset', 'stem', 'filename', 'width', 'height',
        'haze_opacity', 'contrast_atten',
        'psnr_in', 'ssim_in', 'psnr_out', 'ssim_out',
        'delta_psnr', 'delta_ssim', 'mse_reduction_pct', 'gt_structure',
        'psnr_004a', 'ssim_004a', 'delta_vs_004a',
    ]
    with (showcase_dir / 'all_2711_metrics.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction='ignore')
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    loss_fn = lpips.LPIPS(net='vgg').cuda().eval()
    top10_all = []
    subset_stats = {}
    progression_blocks = []

    ordered_subsets = ('OWH-Mist-test', 'OWH-Moderate-test', 'OWH-Dense-test')
    for subset in ordered_subsets:
        band = DENSITY_BANDS[subset]
        rows = [r for r in all_rows if r['subset'] == subset]
        psnr_out_arr = np.array([r['psnr_out'] for r in rows])
        ssim_out_arr = np.array([r['ssim_out'] for r in rows])
        struct_arr = np.array([r['gt_structure'] for r in rows])

        q_out_min = float(np.percentile(psnr_out_arr, band['pout_pct']))
        q_ssim_min = float(np.percentile(ssim_out_arr, band['sout_pct']))
        q_struct_min = float(np.percentile(struct_arr, band['struct_pct']))

        a_lo, a_hi = band['alpha']
        c_lo, c_hi = band['c_att']
        pin_lo, pin_hi = band['psnr_in']
        sin_lo, sin_hi = band['ssim_in']

        pool = [
            r for r in rows
            if min(r['height'], r['width']) >= 400
            and a_lo <= r['haze_opacity'] <= a_hi
            and c_lo <= r['contrast_atten'] <= c_hi
            and pin_lo <= r['psnr_in'] <= pin_hi
            and sin_lo <= r['ssim_in'] <= sin_hi
            and r['psnr_out'] >= q_out_min
            and r['ssim_out'] >= q_ssim_min
            and r['gt_structure'] >= q_struct_min
            and (r['delta_vs_004a'] is None or r['delta_vs_004a'] > 0.0)
        ]
        if len(pool) < args.topk:
            raise RuntimeError(f'{subset} pool too small ({len(pool)} < {args.topk}); inspect bands.')

        # Preliminary rank (cap at 40) for exact LPIPS(VGG) perceptual refinement
        d_psnr = _minmax(np.array([r['delta_psnr'] for r in pool]))
        p_out = _minmax(np.array([r['psnr_out'] for r in pool]))
        s_out = _minmax(np.array([r['ssim_out'] for r in pool]))
        d_ssim = _minmax(np.array([r['delta_ssim'] for r in pool]))
        st_gt = _minmax(np.array([r['gt_structure'] for r in pool]))
        dfit = _minmax(_density_fit_values(pool, band))
        prelim = 0.30 * d_psnr + 0.25 * p_out + 0.18 * s_out + 0.10 * d_ssim + 0.09 * st_gt + 0.08 * dfit
        order = np.argsort(-prelim)[:min(40, len(pool))]
        shortlist = [pool[i] for i in order]

        for r in shortlist:
            r['lpips_in'] = _compute_lpips_pair(loss_fn, Path(r['lq_path']), Path(r['gt_path']))
            r['lpips_out'] = _compute_lpips_pair(loss_fn, Path(r['out_path']), Path(r['gt_path']))
            r['delta_lpips'] = r['lpips_in'] - r['lpips_out']

        # Final perceptual-aware composite score inside strictly stratified shortlist
        f_dpsnr = _minmax(np.array([r['delta_psnr'] for r in shortlist]))
        f_pout = _minmax(np.array([r['psnr_out'] for r in shortlist]))
        f_sout = _minmax(np.array([r['ssim_out'] for r in shortlist]))
        f_dssim = _minmax(np.array([r['delta_ssim'] for r in shortlist]))
        f_lp_good = _minmax(np.array([-r['lpips_out'] for r in shortlist]))
        f_dlp = _minmax(np.array([r['delta_lpips'] for r in shortlist]))
        f_struct = _minmax(np.array([r['gt_structure'] for r in shortlist]))
        f_dfit = _minmax(_density_fit_values(shortlist, band))
        final_scores = (
            0.26 * f_dpsnr
            + 0.20 * f_pout
            + 0.15 * f_sout
            + 0.07 * f_dssim
            + 0.12 * f_lp_good
            + 0.07 * f_dlp
            + 0.07 * f_struct
            + 0.06 * f_dfit
        )
        for idx, r in enumerate(shortlist):
            r['composite_score'] = float(final_scores[idx])

        shortlist.sort(key=lambda x: x['composite_score'], reverse=True)
        selected = shortlist[:args.topk]

        subset_stats[subset] = {
            'total': len(rows),
            'band_alpha': [a_lo, a_hi],
            'band_c_att': [c_lo, c_hi],
            'band_psnr_in': [pin_lo, pin_hi],
            'band_ssim_in': [sin_lo, sin_hi],
            'gate_psnr_out_min': round(q_out_min, 3),
            'gate_ssim_out_min': round(q_ssim_min, 4),
            'gate_struct_min': round(q_struct_min, 4),
            'pool_size': len(pool),
            'selected_alpha_range': [round(min(r['haze_opacity'] for r in selected), 3),
                                     round(max(r['haze_opacity'] for r in selected), 3)],
            'selected_psnr_in_range': [round(min(r['psnr_in'] for r in selected), 2),
                                       round(max(r['psnr_in'] for r in selected), 2)],
        }

        sub_dir = showcase_dir / subset
        if sub_dir.exists():
            shutil.rmtree(sub_dir)
        sub_dir.mkdir(parents=True, exist_ok=True)

        overview_rows = []
        for rank, r in enumerate(selected, start=1):
            r['rank'] = rank
            top10_all.append(r)
            item_dir = sub_dir / f'rank{rank:02d}_{r["stem"]}'
            item_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(item_dir / '01_hazy.png'), _read_bgr(Path(r['lq_path'])))
            cv2.imwrite(str(item_dir / '02_014d.png'), _read_bgr(Path(r['out_path'])))
            cv2.imwrite(str(item_dir / '03_gt.png'), _read_bgr(Path(r['gt_path'])))
            if r['base_path']:
                cv2.imwrite(str(item_dir / '04_004a.png'), _read_bgr(Path(r['base_path'])))
            trip = _make_triplet(r, target_w=540)
            cv2.imwrite(str(item_dir / 'triplet_annotated.png'), trip)
            overview_rows.append(_make_triplet(r, target_w=460))

        # Assemble 10-row overview sheet for this subset
        max_w = max(im.shape[1] for im in overview_rows)
        header = np.full((48, max_w, 3), 235, dtype=np.uint8)
        _put_fitted_text(
            header,
            f"{subset} | {band['label']} | alpha {a_lo:.2f}-{a_hi:.2f} | Top-10 Showcase (014d 100k)",
            12, 32, max_w - 24, 0.78, (15, 25, 45), 2)
        sep_h = np.full((6, max_w, 3), 220, dtype=np.uint8)
        stacked = [header]
        for im in overview_rows:
            stacked.append(_pad_to_width(im, max_w))
            stacked.append(sep_h)
        overview = np.concatenate(stacked[:-1], axis=0)
        cv2.imwrite(str(showcase_dir / f'overview_{subset}_top10.png'), overview)
        print(f'Saved {subset} Top-{len(selected)} (pool={len(pool)}) -> {sub_dir}', flush=True)

        # Save Top-3 for cross-tier Light->Moderate->Dense progression verification sheet
        tier_bar = np.full((42, max_w, 3), 40, dtype=np.uint8)
        _put_fitted_text(
            tier_bar,
            f"{band['label'].upper()} ({subset}) | Opacity alpha {a_lo:.2f}-{a_hi:.2f} | PSNR_in {pin_lo:.1f}-{pin_hi:.1f} dB",
            12, 28, max_w - 24, 0.72, (255, 255, 255), 2)
        progression_blocks.append(tier_bar)
        for im in overview_rows[:3]:
            progression_blocks.append(_pad_to_width(im, max_w))
            progression_blocks.append(sep_h)

    # Write cross-tier density progression sheet (Mist #1-3 -> Moderate #1-3 -> Dense #1-3)
    prog_w = max(im.shape[1] for im in progression_blocks)
    prog_hdr = np.full((50, prog_w, 3), 235, dtype=np.uint8)
    _put_fitted_text(
        prog_hdr,
        'Density Progression Verification: Light (Mist) -> Medium (Moderate) -> Heavy (Dense) | 014d 100k',
        12, 33, prog_w - 24, 0.78, (15, 25, 45), 2)
    prog_img = np.concatenate([prog_hdr] + [_pad_to_width(b, prog_w) for b in progression_blocks[:-1]], axis=0)
    cv2.imwrite(str(showcase_dir / 'overview_density_progression_top3.png'), prog_img)

    # Write top10_summary.csv
    top_fields = [
        'subset', 'rank', 'stem', 'filename', 'width', 'height',
        'haze_opacity', 'contrast_atten',
        'psnr_in', 'psnr_out', 'delta_psnr',
        'ssim_in', 'ssim_out', 'delta_ssim',
        'lpips_in', 'lpips_out', 'delta_lpips',
        'mse_reduction_pct', 'gt_structure',
        'psnr_004a', 'delta_vs_004a', 'composite_score',
    ]
    with (showcase_dir / 'top10_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=top_fields, extrasaction='ignore')
        w.writeheader()
        for r in top10_all:
            w.writerow(r)

    # Write SELECTION_LOGIC.md
    lines = [
        '# 014d MaritimeSFNet (100k) 论文主图 Top-10 精选说明与汇总表（雾浓度分档隔离版）',
        '',
        '## 1. 选取逻辑（物理雾度严格分档 + 画质/增益联合排序）',
        '',
        'OWH 三个官方合成测试集（`Mist / Moderate / Dense`）的尾部存在明显雾度重叠：若仅在各子集内部取“输入最差”的长尾图，会把 `Mist` 选成中雾视觉、把 `Moderate` 选成浓雾视觉，导致三组主图并排展示时难以用肉眼区分轻/中/浓雾梯度。',
        '',
        '为此，本版先基于 Koschmieder 大气散射成对回归定量刻画每张图的**真实物理雾浓度**：',
        '- **有效雾遮蔽率** $\\hat{\\alpha} = 1 - \\hat{t} = 1 - \\mathrm{clip}(\\mathrm{Cov}(I, J)/\\mathrm{Var}(J), 0, 1)$（越接近 1 代表场景辐射被雾幕遮蔽越重）；',
        '- **全局对比度衰减** $C_{\\text{att}} = 1 - \\sigma(I)/\\sigma(J)$；',
        '- 联立输入参考指标 `PSNR_in` 与 `SSIM_in`，在三个雾度等级之间人为留出**严格非重叠隔离带（Guard Gap）**。',
        '',
        '### 阶段一：严格分档硬门槛（四维输入互不重叠 + 输出保真 + 海事纹理 + 优于 004a）',
        '',
        '| 子集（雾度等级） | 总图数 | 过门槛候选数 | 物理遮蔽率 $\\hat{\\alpha}$ | 对比度衰减 $C_{\\text{att}}$ | 输入 `PSNR_in` | 输入 `SSIM_in` | 输出 `PSNR_out >=` | 输出 `SSIM_out >=` | `GT_Struct >=` |',
        '|---|---:|---:|:---:|:---:|:---:|:---:|---:|---:|---:|',
    ]
    for sub in ordered_subsets:
        st = subset_stats[sub]
        lines.append(
            f"| {sub} | {st['total']} | {st['pool_size']} | "
            f"[{st['band_alpha'][0]:.2f}, {st['band_alpha'][1]:.2f}] | "
            f"[{st['band_c_att'][0]:.2f}, {st['band_c_att'][1]:.2f}] | "
            f"[{st['band_psnr_in'][0]:.1f}, {st['band_psnr_in'][1]:.1f}] dB | "
            f"[{st['band_ssim_in'][0]:.2f}, {st['band_ssim_in'][1]:.2f}] | "
            f"{st['gate_psnr_out_min']:.2f} dB | {st['gate_ssim_out_min']:.4f} | {st['gate_struct_min']:.4f} |"
        )
    lines.extend([
        '',
        '- 同时要求：分辨率 `min(H, W) >= 400`，且 `PSNR_014d > PSNR_004a`。',
        '- 三个等级之间的严格隔离带：`Mist -> Moderate` 间隔 $\\Delta\\hat{\\alpha}=+0.10$ / $\\Delta\\text{PSNR}_{\\text{in}}=-1.0\\text{ dB}$；`Moderate -> Dense` 间隔 $\\Delta\\hat{\\alpha}=+0.08$ / $\\Delta\\text{PSNR}_{\\text{in}}=-0.3\\text{ dB}$。',
        '',
        '### 阶段二：感知–像素–代表性联合综合排序（复核 LPIPS 后取 Top-10）',
        '对阶段一候选池逐图计算输入与输出的 **LPIPS (VGG)**，在池内做 Min-Max 归一化后按加权综合分排序：',
        '',
        '```text',
        'Score = 0.26 * norm(ΔPSNR) + 0.20 * norm(PSNR_out) + 0.15 * norm(SSIM_out)',
        '      + 0.07 * norm(ΔSSIM) + 0.12 * norm(-LPIPS_out) + 0.07 * norm(ΔLPIPS)',
        '      + 0.07 * norm(GT_Structure) + 0.06 * norm(Density_Fit)',
        '```',
        '其中 `Density_Fit` 对 `Mist`（中心 $\\hat{\\alpha}=0.41$）与 `Moderate`（中心 $\\hat{\\alpha}=0.65$）奖励贴近档位中心代表值，对 `Dense` 则单调奖励更极端高遮蔽浓雾。',
        '',
        '## 2. 各子集 Top-10 精选汇总（按轻雾 → 中雾 → 浓雾排列）',
        '',
    ])
    for subset in ordered_subsets:
        lines.append(f'### {subset} ({DENSITY_BANDS[subset]["label"]})')
        lines.append('')
        lines.append('| Rank | 图片名 | 尺寸 | 遮蔽率 α / 衰减 C | 输入 PSNR / SSIM / LPIPS | 014d PSNR / SSIM / LPIPS | 净提升 ΔPSNR / ΔSSIM / ΔLPIPS | MSE 消除率 | vs 004a |')
        lines.append('|---:|---|---|---:|---:|---:|---:|---:|---:|')
        for r in [x for x in top10_all if x['subset'] == subset]:
            v4 = f"+{r['delta_vs_004a']:.2f} dB" if r['delta_vs_004a'] is not None else '—'
            lines.append(
                f"| {r['rank']} | `{r['filename']}` | {r['width']}×{r['height']} | "
                f"{r['haze_opacity']:.2f} / {r['contrast_atten']:.2f} | "
                f"{r['psnr_in']:.2f} / {r['ssim_in']:.3f} / {r['lpips_in']:.3f} | "
                f"**{r['psnr_out']:.2f} / {r['ssim_out']:.4f} / {r['lpips_out']:.3f}** | "
                f"**+{r['delta_psnr']:.2f} dB** / +{r['delta_ssim']:.4f} / −{r['delta_lpips']:.3f} | "
                f"{r['mse_reduction_pct']:.1f}% | {v4} |"
            )
        lines.append('')

    (showcase_dir / 'SELECTION_LOGIC.md').write_text('\n'.join(lines) + '\n')
    print(f'All done! Wrote density-stratified showcase bundle to {showcase_dir}')
    print(json.dumps(subset_stats, indent=2))


if __name__ == '__main__':
    main()
