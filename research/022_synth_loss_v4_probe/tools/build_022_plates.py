#!/usr/bin/env python3
"""Build crisp side-by-side global & 1:1 native-pixel zoom comparison plates for Probe 022."""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_font(size: int):
    for p in (
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
        '/System/Library/Fonts/Helvetica.ttc',
    ):
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def read_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def fit_tile(img: np.ndarray, tw: int, th: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    rs = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.full((th, tw, 3), 22, dtype=np.uint8)
    y0, x0 = (th - nh) // 2, (tw - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = rs
    return canvas


def pick_auto_zoom_box(img: np.ndarray, crop_w: int, crop_h: int):
    """Pick an informative 1:1 crop containing horizon/ship edge + sky/water boundary."""
    h, w = img.shape[:2]
    cw, ch = min(crop_w, w), min(crop_h, h)
    if w <= cw and h <= ch:
        return 0, 0, cw, ch
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    best_score = -1.0
    best_xy = ((w - cw) // 2, (h - ch) // 2)
    # Focus on middle vertical band (avoid very top pure sky or very bottom border)
    ys = np.linspace(int(h * 0.12), max(int(h * 0.12), h - ch - int(h * 0.05)), 9, dtype=int)
    xs = np.linspace(int(w * 0.05), max(int(w * 0.05), w - cw - int(w * 0.05)), 9, dtype=int)
    for y in ys:
        for x in xs:
            patch_m = mag[y:y + ch, x:x + cw]
            patch_g = gray[y:y + ch, x:x + cw]
            # Reward strong edges + brightness contrast (e.g., ship mast against foggy sky)
            score = float(np.percentile(patch_m, 92)) * (0.5 + float(np.std(patch_g)) / 50.0)
            if score > best_score:
                best_score = score
                best_xy = (int(x), int(y))
    return best_xy[0], best_xy[1], cw, ch


def draw_label_bar(canvas_pil: Image.Image, text: str, x: int, y: int, w: int, h: int, bg=(28, 32, 38), fg=(245, 247, 250), size=16):
    draw = ImageDraw.Draw(canvas_pil)
    draw.rectangle([x, y, x + w - 1, y + h - 1], fill=bg)
    font = load_font(size)
    draw.text((x + 8, y + max(2, (h - size) // 2 - 1)), text, fill=fg, font=font)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--title', required=True)
    ap.add_argument('--mode', choices=['global', 'zoom'], default='global')
    ap.add_argument('--col', action='append', required=True, help='Label|dir_path')
    ap.add_argument('--item', action='append', required=True, help='DisplayTag|filename[|x,y,w,h]')
    ap.add_argument('--tile-w', type=int, default=384)
    ap.add_argument('--tile-h', type=int, default=256)
    ap.add_argument('--zoom-size', type=int, default=256)
    ap.add_argument('--out', required=True)
    ap.add_argument('--quality', type=int, default=94)
    args = ap.parse_args()

    cols = [tuple(c.split('|', 1)) for c in args.col]
    rows = []
    for raw in args.item:
        parts = raw.split('|')
        tag, fn = parts[0], parts[1]
        box = tuple(int(v) for v in parts[2].split(',')) if len(parts) >= 3 and parts[2] else None
        rows.append((tag, fn, box))

    pad = 6
    title_h = 38
    hdr_h = 28
    row_lbl_h = 22
    tw, th = args.tile_w, args.tile_h
    if args.mode == 'zoom':
        tw = max(tw, args.zoom_size)
        th = max(th, args.zoom_size)

    ncols = len(cols)
    nrows = len(rows)
    W = pad + ncols * (tw + pad)
    H = title_h + hdr_h + pad + nrows * (row_lbl_h + th + pad)

    canvas = Image.new('RGB', (W, H), (16, 18, 22))
    draw_label_bar(canvas, args.title, 0, 0, W, title_h, bg=(18, 24, 34), fg=(255, 224, 130), size=20)
    for ci, (clbl, _) in enumerate(cols):
        cx = pad + ci * (tw + pad)
        draw_label_bar(canvas, clbl, cx, title_h, tw, hdr_h, bg=(34, 42, 54), fg=(240, 245, 255), size=15)

    for ri, (tag, fn, box) in enumerate(rows):
        ry = title_h + hdr_h + pad + ri * (row_lbl_h + th + pad)
        # Resolve base image for auto zoom box
        ref_path = None
        for _, cdir in cols:
            for cand in (Path(cdir) / fn, Path(cdir) / (Path(fn).stem + '.png'), Path(cdir) / (Path(fn).stem + '.jpg')):
                if cand.is_file():
                    ref_path = str(cand)
                    break
            if ref_path:
                break
        if ref_path is None:
            raise FileNotFoundError(f'Missing {fn} in all columns')
        ref_img = read_rgb(ref_path)
        rh, rw = ref_img.shape[:2]
        if args.mode == 'zoom':
            if box is None:
                bx, by, bw, bh = pick_auto_zoom_box(ref_img, args.zoom_size, args.zoom_size)
            else:
                bx, by, bw, bh = box
                bx = max(0, min(bx, max(0, rw - 16)))
                by = max(0, min(by, max(0, rh - 16)))
                bw = min(bw, rw - bx)
                bh = min(bh, rh - by)
            rtxt = f'{tag}   [{rw}x{rh}]   1:1 crop ({bx},{by}) {bw}x{bh}'
        else:
            bx = by = bw = bh = 0
            rtxt = f'{tag}   [{rw}x{rh}]'
        draw_label_bar(canvas, rtxt, pad, ry, W - 2 * pad, row_lbl_h, bg=(24, 28, 34), fg=(195, 215, 235), size=13)

        for ci, (_, cdir) in enumerate(cols):
            cx = pad + ci * (tw + pad)
            fp = None
            for cand in (Path(cdir) / fn, Path(cdir) / (Path(fn).stem + '.png'), Path(cdir) / (Path(fn).stem + '.jpg')):
                if cand.is_file():
                    fp = str(cand)
                    break
            if fp is None:
                tile = np.full((th, tw, 3), 40, dtype=np.uint8)
            else:
                im = read_rgb(fp)
                if im.shape[:2] != (rh, rw):
                    im = cv2.resize(im, (rw, rh), interpolation=cv2.INTER_LINEAR)
                if args.mode == 'zoom':
                    crop = im[by:by + bh, bx:bx + bw]
                    if crop.shape[0] != th or crop.shape[1] != tw:
                        # Use nearest-neighbor for exact pixel-level honesty when upscaling tiny crops
                        tile = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_NEAREST if bw < tw else cv2.INTER_AREA)
                    else:
                        tile = crop
                else:
                    tile = fit_tile(im, tw, th)
            canvas.paste(Image.fromarray(tile), (cx, ry + row_lbl_h))

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    if outp.suffix.lower() in ('.jpg', '.jpeg'):
        canvas.save(str(outp), quality=args.quality, subsampling=0)
    else:
        canvas.save(str(outp), compress_level=6)
    print(f'[SAVED] {outp} ({W}x{H})')


if __name__ == '__main__':
    main()
