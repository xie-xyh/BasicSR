#!/usr/bin/env python3
"""Build crisp Global + 1:1 Native-Pixel comparison plates for 024 AutoResearch visual audit."""
import argparse
import csv
import os
from pathlib import Path
import cv2
import numpy as np

REPO = Path('/home/yxy/xyy/Learn/BasicSR')


def load_vis(vis_root: Path, arm: str, split_id: str, stem_or_name: str):
    d = vis_root / arm / split_id
    base = os.path.splitext(stem_or_name)[0]
    for cand in (d / (base + '.png'), d / (stem_or_name + '.png'), d / stem_or_name):
        if cand.is_file():
            img = cv2.imread(str(cand), cv2.IMREAD_COLOR)
            if img is not None:
                return img
    return None


def put_banner(img, text, bg=(22, 26, 34), fg=(245, 248, 255), h_bar=34):
    h, w = img.shape[:2]
    bar = np.full((h_bar, w, 3), bg, dtype=np.uint8)
    cv2.putText(bar, text, (8, h_bar - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.56, fg, 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def select_diagnostic_images(eval_dir: Path, split_id: str, hazy_arm: str, n_pick: int = 6):
    """Deterministically pick diverse high/mid/hard hazy scenes across sources."""
    cpath = eval_dir / f'{hazy_arm}__{split_id}.csv'
    rows = list(csv.DictReader(open(cpath, encoding='utf-8')))
    if split_id == 'owh_real_test':
        # Include classic 0419 sunset sky stress test + 5 diverse heavy/mid OWH real hazy frames
        want = ['0419', '0007', '0011', '0104', '0218', '0312']
        by_name = {r['name']: r for r in rows}
        picked = [by_name[k] for k in want if k in by_name]
        if len(picked) < n_pick:
            rest = sorted(rows, key=lambda r: float(r.get('fade', 0)), reverse=True)
            for r in rest:
                if r not in picked:
                    picked.append(r)
                if len(picked) >= n_pick:
                    break
        return picked[:n_pick]

    # For real_val / real_test: sort by FADE and pick stratified diverse sources (dense + mid + overcast)
    rows_sorted = sorted(rows, key=lambda r: float(r.get('fade', 0)), reverse=True)
    picked = []
    used_src = {}
    # quantiles across FADE range to include very dense, dense, moderate, and tricky sky scenes
    idxs = [int(q * (len(rows_sorted) - 1)) for q in (0.04, 0.14, 0.28, 0.45, 0.62, 0.78, 0.10, 0.35)]
    for idx in idxs:
        for delta in range(len(rows_sorted)):
            cand = rows_sorted[(idx + delta) % len(rows_sorted)]
            src = cand.get('source', '')
            if cand in picked:
                continue
            if used_src.get(src, 0) < 2 or delta > 20:
                picked.append(cand)
                used_src[src] = used_src.get(src, 0) + 1
                break
        if len(picked) >= n_pick:
            break
    return picked[:n_pick]


def pick_best_crop_box(img_bgr, crop_sz=320):
    """Pick an informative horizon/vessel 1:1 native-pixel crop centered around max vertical gradient + sky boundary."""
    h, w = img_bgr.shape[:2]
    cs = min(crop_sz, h, w)
    if h <= cs and w <= cs:
        return 0, 0, h, w
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    # Favor horizon / middle-upper band (y in 20%..75%) so we see BOTH sky boundary AND vessel/water detail!
    y_lo = max(0, int(0.15 * h))
    y_hi = min(h - cs, int(0.65 * h))
    if y_hi < y_lo:
        y_lo, y_hi = 0, max(0, h - cs)
    best_s, best_yx = -1.0, (y_lo, max(0, (w - cs) // 2))
    step = max(16, cs // 8)
    for y0 in range(y_lo, max(y_lo + 1, y_hi + 1), step):
        for x0 in range(0, max(1, w - cs + 1), step):
            s = float(mag[y0:y0 + cs, x0:x0 + cs].mean())
            if s > best_s:
                best_s = s
                best_yx = (y0, x0)
    return best_yx[0], best_yx[1], cs, cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vis-root', required=True)
    ap.add_argument('--eval-dir', required=True)
    ap.add_argument('--split', required=True)
    ap.add_argument('--arms', nargs='+', required=True, help='arm_id=Label pairs')
    ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--n-images', type=int, default=6)
    ap.add_argument('--thumb-w', type=int, default=420)
    ap.add_argument('--crop-sz', type=int, default=320)
    args = ap.parse_args()

    vis_root = Path(args.vis_root)
    eval_dir = Path(args.eval_dir)
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    arm_pairs = []
    for item in args.arms:
        if '=' in item:
            k, lbl = item.split('=', 1)
        else:
            k, lbl = item, item
        arm_pairs.append((k, lbl))

    hazy_arm = arm_pairs[0][0]
    picked = select_diagnostic_images(eval_dir, args.split, hazy_arm, n_pick=args.n_images)

    # Load per-image metric CSVs for annotations
    arm_metrics = {}
    for k, _ in arm_pairs:
        cp = eval_dir / f'{k}__{args.split}.csv'
        if cp.is_file():
            arm_metrics[k] = {r['name']: r for r in csv.DictReader(open(cp, encoding='utf-8'))}
        else:
            arm_metrics[k] = {}

    global_rows = []
    crop_rows = []
    for r in picked:
        nm = r['name']
        imgs = []
        for k, lbl in arm_pairs:
            im = load_vis(vis_root, k, args.split, nm)
            if im is None:
                raise RuntimeError(f'Missing vis image: {vis_root}/{k}/{args.split}/{nm}')
            imgs.append((k, lbl, im))

        # Global row (consistent aspect ratio)
        h0, w0 = imgs[0][2].shape[:2]
        tw = args.thumb_w
        th = max(140, int(round(h0 * tw / float(w0))))
        th = min(th, int(tw * 0.85))
        y0, x0, ch, cw = pick_best_crop_box(imgs[0][2], crop_sz=args.crop_sz)

        g_cells = []
        c_cells = []
        for idx, (k, lbl, im) in enumerate(imgs):
            m = arm_metrics.get(k, {}).get(nm, {})
            tag = f'{lbl}'
            if 'fade' in m:
                tag += f' F:{float(m["fade"]):.2f} N:{float(m["niqe"]):.2f} M:{float(m["musiq"]):.0f}'
            g_im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
            if idx == 0:
                # Draw red box showing exact 1:1 crop location on Hazy input
                sx, sy = tw / float(w0), th / float(h0)
                cv2.rectangle(g_im, (int(x0 * sx), int(y0 * sy)), (int((x0 + cw) * sx), int((y0 + ch) * sy)), (0, 220, 255), 2)
                cv2.putText(g_im, f'{nm[:32]} ({w0}x{h0})', (6, th - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            g_cells.append(put_banner(g_im, tag))

            # 1:1 native pixel crop (NO upscaling/downscaling — pure raw pixels!)
            crop = im[y0:y0 + ch, x0:x0 + cw].copy()
            if crop.shape[0] != args.crop_sz or crop.shape[1] != args.crop_sz:
                # Pad cleanly if image smaller than crop_sz (never rescale!)
                pad_b = max(0, args.crop_sz - crop.shape[0])
                pad_r = max(0, args.crop_sz - crop.shape[1])
                crop = cv2.copyMakeBorder(crop, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            c_cells.append(put_banner(crop, f'{lbl} [1:1]' if idx > 0 else f'{nm[:22]} [1:1]'))

        global_rows.append(np.hstack(g_cells))
        crop_rows.append(np.hstack(c_cells))

    global_plate = np.vstack(global_rows)
    crop_plate = np.vstack(crop_rows)
    p_glob = Path(f'{out_prefix}_global.jpg')
    p_crop = Path(f'{out_prefix}_1to1.png')
    cv2.imwrite(str(p_glob), global_plate, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    cv2.imwrite(str(p_crop), crop_plate)
    print(f'[SAVED] {p_glob} ({global_plate.shape[1]}x{global_plate.shape[0]})')
    print(f'[SAVED] {p_crop} ({crop_plate.shape[1]}x{crop_plate.shape[0]})')


if __name__ == '__main__':
    main()
