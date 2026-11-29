"""Curate publication-grade Top-10 dehazing showcase images per OWH synthetic subset.

Selection objective:
    Find images where the hazy input is severely degraded ("原图很差"), the
    restored output is crisp and faithful ("去雾之后很好"), the net restoration
    gain is dramatic, and the scene contains rich maritime structure suitable
    for paper main figures (filtering out trivial flat sky/water frames).

Outputs under `<results_dir>/top10_paper_showcase/`:
    - all_2711_metrics.csv
    - top10_summary.csv
    - SELECTION_LOGIC.md
    - overview_<subset>_top10.png (annotated 10-row contact sheet)
    - <subset>/rank01_<stem>/{01_hazy.png, 02_014d.png, 03_gt.png, [04_004a.png], triplet_annotated.png}
"""
import argparse
import csv
import json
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


def _read_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f'Cannot read image: {path}')
    return img


def _gt_structure_score(gt_bgr: np.ndarray) -> float:
    """Mean Sobel gradient magnitude + local detail energy of GT (filters flat sky/sea)."""
    gray = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    # Combine mean gradient and 85th-percentile edge strength so ship/port edges stand out
    return float(0.5 * grad_mag.mean() + 0.5 * np.percentile(grad_mag, 85))


def _eval_one_pair(args):
    subset, gt_path, lq_path, out_path, base_path = args
    gt = _read_bgr(gt_path)
    lq = _read_bgr(lq_path)
    out = _read_bgr(out_path)
    h, w = gt.shape[:2]
    if lq.shape[:2] != (h, w):
        gt = gt[:lq.shape[0], :lq.shape[1]]
        h, w = gt.shape[:2]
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
    _put_fitted_text(canvas, title, 8, 22, max_w, 0.58, (20, 20, 20), 2)
    _put_fitted_text(canvas, subtitle, 8, 44, max_w, 0.48, (45, 75, 130), 1)
    return canvas


def _make_triplet(row: dict, target_w: int = 480) -> np.ndarray:
    lq = _read_bgr(Path(row['lq_path']))
    out = _read_bgr(Path(row['out_path']))
    gt = _read_bgr(Path(row['gt_path']))
    rank_prefix = f"#{row['rank']:02d} " if 'rank' in row else ''
    p1 = _annotate_panel(
        lq, f"{rank_prefix}Hazy Input ({row['stem']})",
        f"PSNR {row['psnr_in']:.2f} | SSIM {row['ssim_in']:.4f} | LPIPS {row['lpips_in']:.3f}",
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

    # Write full 2,711 metrics table
    csv_fields = [
        'subset', 'stem', 'filename', 'width', 'height',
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

    for subset in ('OWH-Dense-test', 'OWH-Moderate-test', 'OWH-Mist-test'):
        rows = [r for r in all_rows if r['subset'] == subset]
        psnr_in_arr = np.array([r['psnr_in'] for r in rows])
        psnr_out_arr = np.array([r['psnr_out'] for r in rows])
        ssim_out_arr = np.array([r['ssim_out'] for r in rows])
        struct_arr = np.array([r['gt_structure'] for r in rows])

        # Stage 1 hard quality & visual-richness gates
        q_in_max = float(np.percentile(psnr_in_arr, 55))     # severe/heavy haze within subset
        q_out_min = float(np.percentile(psnr_out_arr, 65))   # top-tier restored PSNR
        q_ssim_min = float(np.percentile(ssim_out_arr, 65))  # top-tier restored SSIM
        q_struct_min = float(np.percentile(struct_arr, 35))  # non-trivial maritime structure

        pool = [
            r for r in rows
            if min(r['height'], r['width']) >= 400
            and r['psnr_in'] <= q_in_max
            and r['psnr_out'] >= q_out_min
            and r['ssim_out'] >= q_ssim_min
            and r['gt_structure'] >= q_struct_min
            and (r['delta_vs_004a'] is None or r['delta_vs_004a'] > 0.0)
        ]
        # Fallback relax if pool < 25
        if len(pool) < 25:
            q_in_max = float(np.percentile(psnr_in_arr, 65))
            q_out_min = float(np.percentile(psnr_out_arr, 55))
            q_ssim_min = float(np.percentile(ssim_out_arr, 55))
            pool = [
                r for r in rows
                if min(r['height'], r['width']) >= 400
                and r['psnr_in'] <= q_in_max
                and r['psnr_out'] >= q_out_min
                and r['ssim_out'] >= q_ssim_min
                and r['gt_structure'] >= q_struct_min
            ]

        # Preliminary rank to select top 40 for exact LPIPS(VGG) perceptual refinement
        d_psnr = _minmax(np.array([r['delta_psnr'] for r in pool]))
        p_out = _minmax(np.array([r['psnr_out'] for r in pool]))
        s_out = _minmax(np.array([r['ssim_out'] for r in pool]))
        d_ssim = _minmax(np.array([r['delta_ssim'] for r in pool]))
        st_gt = _minmax(np.array([r['gt_structure'] for r in pool]))
        prelim = 0.35 * d_psnr + 0.25 * p_out + 0.20 * s_out + 0.10 * d_ssim + 0.10 * st_gt
        order = np.argsort(-prelim)[:min(40, len(pool))]
        shortlist = [pool[i] for i in order]

        for r in shortlist:
            r['lpips_in'] = _compute_lpips_pair(loss_fn, Path(r['lq_path']), Path(r['gt_path']))
            r['lpips_out'] = _compute_lpips_pair(loss_fn, Path(r['out_path']), Path(r['gt_path']))
            r['delta_lpips'] = r['lpips_in'] - r['lpips_out']

        # Final perceptual-aware composite score inside shortlist
        f_dpsnr = _minmax(np.array([r['delta_psnr'] for r in shortlist]))
        f_pout = _minmax(np.array([r['psnr_out'] for r in shortlist]))
        f_sout = _minmax(np.array([r['ssim_out'] for r in shortlist]))
        f_dssim = _minmax(np.array([r['delta_ssim'] for r in shortlist]))
        f_lp_good = _minmax(np.array([-r['lpips_out'] for r in shortlist]))
        f_dlp = _minmax(np.array([r['delta_lpips'] for r in shortlist]))
        f_struct = _minmax(np.array([r['gt_structure'] for r in shortlist]))
        final_scores = (
            0.30 * f_dpsnr
            + 0.20 * f_pout
            + 0.15 * f_sout
            + 0.08 * f_dssim
            + 0.12 * f_lp_good
            + 0.08 * f_dlp
            + 0.07 * f_struct
        )
        for idx, r in enumerate(shortlist):
            r['composite_score'] = float(final_scores[idx])

        shortlist.sort(key=lambda x: x['composite_score'], reverse=True)
        selected = shortlist[:args.topk]

        subset_stats[subset] = {
            'total': len(rows),
            'gate_psnr_in_max': round(q_in_max, 3),
            'gate_psnr_out_min': round(q_out_min, 3),
            'gate_ssim_out_min': round(q_ssim_min, 4),
            'gate_struct_min': round(q_struct_min, 4),
            'pool_size': len(pool),
        }

        sub_dir = showcase_dir / subset
        sub_dir.mkdir(parents=True, exist_ok=True)
        overview_rows = []
        for rank, r in enumerate(selected, start=1):
            r['rank'] = rank
            top10_all.append(r)
            item_dir = sub_dir / f'rank{rank:02d}_{r["stem"]}'
            item_dir.mkdir(parents=True, exist_ok=True)
            # Save clean lossless PNGs ready for direct LaTeX inclusion
            cv2.imwrite(str(item_dir / '01_hazy.png'), _read_bgr(Path(r['lq_path'])))
            cv2.imwrite(str(item_dir / '02_014d.png'), _read_bgr(Path(r['out_path'])))
            cv2.imwrite(str(item_dir / '03_gt.png'), _read_bgr(Path(r['gt_path'])))
            if r['base_path']:
                cv2.imwrite(str(item_dir / '04_004a.png'), _read_bgr(Path(r['base_path'])))
            trip = _make_triplet(r, target_w=540)
            cv2.imwrite(str(item_dir / 'triplet_annotated.png'), trip)
            overview_rows.append(_make_triplet(r, target_w=460))

        # Assemble 10-row overview sheet
        max_w = max(im.shape[1] for im in overview_rows)
        header = np.full((48, max_w, 3), 235, dtype=np.uint8)
        _put_fitted_text(
            header,
            f'{subset} | Top-10 Paper Showcase (014d MaritimeSFNet 100k)',
            12, 32, max_w - 24, 0.85, (15, 25, 45), 2)
        sep_h = np.full((6, max_w, 3), 220, dtype=np.uint8)
        stacked = [header]
        for im in overview_rows:
            stacked.append(_pad_to_width(im, max_w))
            stacked.append(sep_h)
        overview = np.concatenate(stacked[:-1], axis=0)
        cv2.imwrite(str(showcase_dir / f'overview_{subset}_top10.png'), overview)
        print(f'Saved {subset} Top-{len(selected)} (pool={len(pool)}) -> {sub_dir}', flush=True)

    # Write top10_summary.csv
    top_fields = [
        'subset', 'rank', 'stem', 'filename', 'width', 'height',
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
        '# 014d MaritimeSFNet (100k) 论文主图 Top-10 精选说明与汇总表',
        '',
        '## 1. 选取逻辑（面向论文定性主图的四维联合筛选准则）',
        '',
        '为确保选出的图片兼具 **“原图重度退化（很差）→ 去雾后锐利通透（极佳）→ 净提升幅度巨大 → 场景富含海事结构且视觉说服力强”** 四项论文主图要求，避免出现“输入本就清晰”、“绝对画质仍差”或“纯白天空/无纹理水面刷高 PSNR”的伪高分图，采用**两阶段筛选**：',
        '',
        '### 阶段一：四重硬门槛过滤（按子集各自统计分位自适应划定）',
        '1. **分辨率门槛**：`min(H, W) >= 400`，排除低清小图；',
        '2. **原图重度退化门槛**：`PSNR_in <= 子集 55% 分位`，保证输入雾图视觉上明显灰白模糊、雾度偏重；',
        '3. **去雾后卓越画质门槛**：`PSNR_out >= 子集 65% 分位` 且 `SSIM_out >= 子集 65% 分位`，保证恢复图不仅提升大、而且绝对保真度位居子集前 35%；',
        '4. **海事场景结构丰富度门槛**：计算清晰 GT 的 Sobel 边缘梯度强度（`0.5 * mean(|∇GT|) + 0.5 * P85(|∇GT|)`），要求 `>= 子集 35% 分位`，剔除空旷纯天空/无目标平海面；若存在 `004a` 参照图，同时要求 `PSNR_014d > PSNR_004a`。',
        '',
        '### 阶段二：感知-像素联合综合得分排序（Top-40 复核 LPIPS 后取 Top-10）',
        '对阶段一候选池按初筛得分取前 40 张，逐一计算输入雾图与去雾图的 **LPIPS (VGG)** 感知距离，最终在候选池内做 Min-Max 归一化后按加权综合分排序：',
        '',
        '```text',
        'Score = 0.30 * norm(ΔPSNR) + 0.20 * norm(PSNR_out) + 0.15 * norm(SSIM_out)',
        '      + 0.08 * norm(ΔSSIM) + 0.12 * norm(-LPIPS_out) + 0.08 * norm(ΔLPIPS)',
        '      + 0.07 * norm(GT_Structure)',
        '```',
        '',
        '### 各子集实际筛选门槛统计',
        '',
        '| 子集 | 总图数 | 过门槛候选数 | `PSNR_in <=` | `PSNR_out >=` | `SSIM_out >=` | `GT_Struct >=` |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for sub, st in subset_stats.items():
        lines.append(
            f"| {sub} | {st['total']} | {st['pool_size']} | {st['gate_psnr_in_max']:.2f} dB | "
            f"{st['gate_psnr_out_min']:.2f} dB | {st['gate_ssim_out_min']:.4f} | {st['gate_struct_min']:.4f} |"
        )
    lines.append('')
    lines.append('## 2. 各子集 Top-10 精选汇总')
    lines.append('')
    for subset in ('OWH-Dense-test', 'OWH-Moderate-test', 'OWH-Mist-test'):
        lines.append(f'### {subset}')
        lines.append('')
        lines.append('| Rank | 图片名 | 尺寸 | 输入 PSNR / SSIM / LPIPS | 014d PSNR / SSIM / LPIPS | 净提升 ΔPSNR / ΔSSIM / ΔLPIPS | MSE 消除率 | vs 004a |')
        lines.append('|---:|---|---|---:|---:|---:|---:|---:|')
        for r in [x for x in top10_all if x['subset'] == subset]:
            v4 = f"+{r['delta_vs_004a']:.2f} dB" if r['delta_vs_004a'] is not None else '—'
            lines.append(
                f"| {r['rank']} | `{r['filename']}` | {r['width']}×{r['height']} | "
                f"{r['psnr_in']:.2f} / {r['ssim_in']:.4f} / {r['lpips_in']:.3f} | "
                f"**{r['psnr_out']:.2f} / {r['ssim_out']:.4f} / {r['lpips_out']:.3f}** | "
                f"**+{r['delta_psnr']:.2f} dB** / +{r['delta_ssim']:.4f} / −{r['delta_lpips']:.3f} | "
                f"{r['mse_reduction_pct']:.1f}% | {v4} |"
            )
        lines.append('')

    (showcase_dir / 'SELECTION_LOGIC.md').write_text('\n'.join(lines) + '\n')
    print(f'All done! Wrote showcase bundle to {showcase_dir}')
    print(json.dumps(subset_stats, indent=2))


if __name__ == '__main__':
    main()
