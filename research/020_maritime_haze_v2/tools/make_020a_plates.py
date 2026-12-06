#!/usr/bin/env python3
"""Generate global comparison plates + 1:1 native-pixel zoom crops for 020a probe audit."""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path("/home/xieyuhang/Learn/BasicSR")
TOOL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(TOOL_DIR))

from eval_020a_probe import DEFAULT_ARMS, infer_image, load_net


def _load_font(sz: int):
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if os.path.isfile(fp):
            return ImageFont.truetype(fp, sz)
    return ImageFont.load_default()


def _fit_box(rgb: np.ndarray, tw: int, th: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    sc = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
    rs = cv2.resize(rgb, (nw, nh), interpolation=interp)
    canvas = np.full((th, tw, 3), 24, dtype=np.uint8)
    y0 = (th - nh) // 2
    x0 = (tw - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = rs
    return canvas


def _make_grid(rows_data: list[tuple[str, list[tuple[str, np.ndarray]]]], out_path: Path, cell_w: int = 440, cell_h: int = 290, title: str = ""):
    ncols = len(rows_data[0][1])
    nrows = len(rows_data)
    pad = 8
    lbl_h = 26
    row_hdr_h = 24
    top_h = 40 if title else 8
    W = pad + ncols * (cell_w + pad)
    H = top_h + nrows * (row_hdr_h + lbl_h + cell_h + pad) + pad
    img = Image.new("RGB", (W, H), (18, 20, 24))
    drw = ImageDraw.Draw(img)
    f_title = _load_font(18)
    f_row = _load_font(13)
    f_col = _load_font(13)
    if title:
        drw.text((pad, 10), title, fill=(240, 244, 248), font=f_title)
    y = top_h
    for r_title, cols in rows_data:
        drw.text((pad, y + 3), r_title, fill=(255, 220, 120), font=f_row)
        y += row_hdr_h
        x = pad
        for c_lbl, c_rgb in cols:
            tile = _fit_box(c_rgb, cell_w, cell_h) if (c_rgb.shape[1] != cell_w or c_rgb.shape[0] != cell_h) else c_rgb
            drw.rectangle([x, y, x + cell_w, y + lbl_h], fill=(35, 39, 46))
            drw.text((x + 6, y + 5), c_lbl, fill=(230, 235, 240), font=f_col)
            img.paste(Image.fromarray(tile), (x, y + lbl_h))
            x += cell_w + pad
        y += lbl_h + cell_h + pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path), quality=95)
    print(f"[PLATE] Saved {out_path} ({W}x{H})", flush=True)


def _crop_native(rgb: np.ndarray, cy_frac: float, cx_frac: float, size: int = 320) -> np.ndarray:
    h, w = rgb.shape[:2]
    ch = min(size, h)
    cw = min(size, w)
    y0 = int(np.clip(round(h * cy_frac - ch / 2), 0, max(0, h - ch)))
    x0 = int(np.clip(round(w * cx_frac - cw / 2), 0, max(0, w - cw)))
    patch = rgb[y0:y0 + ch, x0:x0 + cw]
    if ch < size or cw < size:
        canvas = np.full((size, size, 3), 24, dtype=np.uint8)
        canvas[:ch, :cw] = patch
        return canvas
    return patch


def _read_csv_map(p: Path) -> dict[str, dict]:
    if not p.is_file():
        return {}
    out = {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["name"]] = r
    return out


def main():
    out_root = REPO_ROOT / "research/020_maritime_haze_v2/eval_probe"
    pdir = out_root / "plates"
    pdir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    arms = ["hazy", "015e", "019b", "probe_020a"]
    nets = {a: load_net(DEFAULT_ARMS[a], device) for a in arms}

    def run_all(rgb):
        return {a: (rgb if nets[a] is None else infer_image(nets[a], rgb, device)) for a in arms}

    # --- Plate 1: MaritimeHazeV2 real_hazy (diverse val/test/dense fog incl. fog-51) ---
    m_real = {a: _read_csv_map(out_root / "metrics_csv" / f"{a}__mhv2_real_all.csv") for a in arms}
    # Pick 6 representative real hazy images from val & test (plus dense foggy_shipinsseg)
    real_candidates = sorted(m_real["hazy"].keys())
    val_test = [k for k in real_candidates if k.startswith(("val/", "test/"))]
    # Sort val_test by hazy FADE descending for diverse density + source diversity
    def pick_real():
        picked = []
        seen_src = {}
        # Prefer fog-51 if present
        for k in real_candidates:
            if "fog-51" in k or "fog-DSC_0793" in k:
                picked.append(k)
                seen_src[k.split("/")[1]] = seen_src.get(k.split("/")[1], 0) + 1
                if len(picked) >= 1:
                    break
        ranked = sorted(val_test, key=lambda k: float(m_real["hazy"][k].get("fade", 0) or 0), reverse=True)
        # Pick dense, upper-mid, mid, light across different sources
        for frac in (0.02, 0.12, 0.28, 0.48, 0.72, 0.90):
            idx = min(len(ranked) - 1, int(frac * len(ranked)))
            for offset in range(len(ranked)):
                cand = ranked[(idx + offset) % len(ranked)]
                if cand in picked:
                    continue
                src = cand.split("/")[1]
                if seen_src.get(src, 0) >= 2 and offset < len(ranked) // 2:
                    continue
                picked.append(cand)
                seen_src[src] = seen_src.get(src, 0) + 1
                break
            if len(picked) >= 6:
                break
        return picked[:6]

    real_picks = pick_real()
    rows_real = []
    zoom_real_rows = []
    for k in real_picks:
        sp, rel = k.split("/", 1)
        fp = REPO_ROOT / "datasets/MaritimeHazeV2/real_hazy" / sp / rel
        hazy_rgb = cv2.cvtColor(cv2.imread(str(fp), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        preds = run_all(hazy_rgb)
        cols = []
        for a in arms:
            rm = m_real[a].get(k, {})
            lbl = f"{a} | F={float(rm.get('fade',0) or 0):.2f} M={float(rm.get('musiq',0) or 0):.1f} sHF={float(rm.get('smooth_hf',0) or 0):.2f}"
            cols.append((lbl, preds[a]))
        h, w = hazy_rgb.shape[:2]
        rows_real.append((f"{k} ({w}x{h})", cols))
        if len(zoom_real_rows) < 4:
            # Horizon/ship/sky 1:1 native 320x320 crop
            zcols = [(f"{a} 1:1 native", _crop_native(preds[a], 0.42, 0.50, 320)) for a in arms]
            zoom_real_rows.append((f"1:1 NATIVE (sky/horizon/ship) | {k}", zcols))

    _make_grid(rows_real, pdir / "P01_mhv2_real_hazy_global.jpg", cell_w=460, cell_h=300,
               title="MaritimeHazeV2 real_hazy (Zero-Shot Stage-1): Hazy | 015e (100k) | 019b (100k) | probe_020a (5k)")
    _make_grid(zoom_real_rows, pdir / "P02_mhv2_real_hazy_1to1_zoom.png", cell_w=320, cell_h=320,
               title="MaritimeHazeV2 real_hazy — 1:1 Native-Pixel Audit Crops (sand-grain / halo / sky cast)")

    # --- Plate 3: OWH/real-test (incl. classic 446, 247 + diverse density) ---
    m_owh = {a: _read_csv_map(out_root / "metrics_csv" / f"{a}__owh_real_test.csv") for a in arms}
    owh_keys = sorted(m_owh["hazy"].keys())
    owh_ranked = sorted(owh_keys, key=lambda k: float(m_owh["hazy"][k].get("fade", 0) or 0), reverse=True)
    owh_picks = []
    for want in ("446.png", "446.jpg", "247.png", "247.jpg"):
        if want in m_owh["hazy"] and want not in owh_picks:
            owh_picks.append(want)
    for frac in (0.03, 0.20, 0.45, 0.70, 0.90):
        cand = owh_ranked[min(len(owh_ranked) - 1, int(frac * len(owh_ranked)))]
        if cand not in owh_picks:
            owh_picks.append(cand)
        if len(owh_picks) >= 6:
            break
    rows_owh = []
    zoom_owh = []
    for k in owh_picks[:6]:
        fp = REPO_ROOT / "datasets/OWH/real-test" / k
        hazy_rgb = cv2.cvtColor(cv2.imread(str(fp), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        preds = run_all(hazy_rgb)
        cols = []
        for a in arms:
            rm = m_owh[a].get(k, {})
            lbl = f"{a} | F={float(rm.get('fade',0) or 0):.2f} M={float(rm.get('musiq',0) or 0):.1f} dBR={float(rm.get('sky_b_minus_r_delta',0) or 0):+.2f}"
            cols.append((lbl, preds[a]))
        h, w = hazy_rgb.shape[:2]
        rows_owh.append((f"OWH/real-test/{k} ({w}x{h})", cols))
        if len(zoom_owh) < 3:
            zcols = [(f"{a} 1:1 native", _crop_native(preds[a], 0.40, 0.50, 320)) for a in arms]
            zoom_owh.append((f"1:1 NATIVE | OWH/real-test/{k}", zcols))

    _make_grid(rows_owh, pdir / "P03_owh_real_test_global.jpg", cell_w=460, cell_h=300,
               title="OWH/real-test (Zero-Shot): Hazy | 015e (100k) | 019b (100k) | probe_020a (5k)")
    _make_grid(zoom_owh, pdir / "P04_owh_real_test_1to1_zoom.png", cell_w=320, cell_h=320,
               title="OWH/real-test — 1:1 Native-Pixel Audit Crops")

    # --- Plate 5: MaritimeHazeV2/synthetic/test across all 5 tiers (+ dark_harbor / mtf=none) ---
    m_syn = {a: _read_csv_map(out_root / "metrics_csv" / f"{a}__mhv2_syn_test.csv") for a in arms}
    syn_picks = []
    tiers = [
        ("near_clear_guard", None, None),
        ("light_mist", "none", None),
        ("moderate_seafog", "none", "dark_harbor"),
        ("moderate_seafog", "two_scale", "real_manifold"),
        ("dense_seafog", "none", None),
        ("heavy_whiteout", None, None),
    ]
    for reg, mtf, air in tiers:
        cands = [
            k for k, r in m_syn["hazy"].items()
            if r["regime"] == reg
            and (mtf is None or r["mtf_mode"] == mtf)
            and (air is None or r["airlight_mode"] == air)
            and k not in syn_picks
        ]
        if not cands:
            cands = [k for k, r in m_syn["hazy"].items() if r["regime"] == reg and k not in syn_picks]
        if cands:
            cands.sort(key=lambda k: float(m_syn["probe_020a"].get(k, {}).get("psnr", 0) or 0))
            syn_picks.append(cands[len(cands) // 2])

    rows_syn = []
    for k in syn_picks:
        lq_rgb = cv2.cvtColor(cv2.imread(str(REPO_ROOT / "datasets/MaritimeHazeV2/synthetic/test/lq" / k)), cv2.COLOR_BGR2RGB)
        gt_rgb = cv2.cvtColor(cv2.imread(str(REPO_ROOT / "datasets/MaritimeHazeV2/synthetic/test/gt" / k)), cv2.COLOR_BGR2RGB)
        preds = run_all(lq_rgb)
        cols = []
        for a in arms:
            rm = m_syn[a].get(k, {})
            lbl = f"{a} | {float(rm.get('psnr',0) or 0):.2f}dB / {float(rm.get('ssim',0) or 0):.3f}"
            cols.append((lbl, preds[a]))
        cols.append(("GT (clear)", gt_rgb))
        meta = m_syn["hazy"][k]
        rows_syn.append((f"{meta['regime']} | mtf={meta['mtf_mode']} | A={meta['airlight_mode']} | {k[:60]}", cols))

    _make_grid(rows_syn, pdir / "P05_mhv2_syn_test_5tiers.jpg", cell_w=380, cell_h=250,
               title="MaritimeHazeV2 synthetic/test (5 Tiers + mtf=none / dark_harbor): Hazy | 015e | 019b | probe_020a | GT")


if __name__ == "__main__":
    main()
