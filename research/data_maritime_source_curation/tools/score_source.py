#!/usr/bin/env python3
"""Multi-signal maritime image curation & real-hazy harvesting scorer.

Per-image signals computed in a single pass (dual-GPU shardable):
  1. Integrity & geometry: width, height, min_side, aspect_ratio, file_bytes, sha256_16, dhash64, black_border_frac
  2. Photometric / sky / sharpness / haze physics:
       luma_mean, luma_std, luma_p05, luma_p50, luma_p95, dyn_range, dark_frac, very_dark_frac, overexp_frac,
       sat_mean, sat_p90, b_minus_r, ch_dispersion,
       sky_luma_mean, sky_sat_mean, sky_b_minus_r, sky_overexp_frac,
       dc_mean, top20_sharpness, fade_384
  3. Object detection (YOLO11m COCO):
       ship_count, ship_max_ratio, ship_union_ratio, non_maritime_obj_ratio, ship_boxes_json
  4. CLIP RN101 multi-axis semantic/weather probabilities + 016d maritime haze prompt + 512-d L2 embedding:
       p_maritime, p_night, p_rain, p_hazy_zs, p_overcast_vs_sunny, p_natural_hq,
       p_hazy_016d, p_art_016d
  5. Perceptual image quality (pyiqa MUSIQ):
       musiq
"""
import argparse
import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path

import clip
import cv2
import numpy as np
import pyfade
import pyiqa
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

NON_MARITIME_CLS = {0, 2, 5, 6, 7, 56, 57, 59, 62}  # person, car, bus, train, truck, chair, couch, bed, tv
BOAT_CLS = 8

# Multi-axis zero-shot maritime curation prompts (evaluated with frozen CLIP RN101)
PROMPT_AXES = {
    'maritime': {
        'pos': [
            'a natural outdoor photograph of the sea, ocean, harbor, coastline, or river water surface',
            'a maritime view over water with sea horizon, port, shoreline, or vessels',
            'a natural daytime photograph taken from a ship or shore looking across water',
        ],
        'neg': [
            'an indoor room, office, ship interior cabin, or enclosed drydock',
            'a top-down overhead satellite or aerial map photograph',
            'an urban road or street scene with cars and buildings and no water',
            'an extreme close-up of a metal wall or ship hull with no horizon and no water',
            'a synthetic 3D computer graphics rendering, cartoon, or video game screenshot',
        ],
    },
    'night': {
        'pos': [
            'a dark nighttime maritime photograph with black sky and artificial lights',
            'a dark night or late twilight outdoor scene',
        ],
        'neg': [
            'a daytime or overcast daylight outdoor maritime photograph',
            'a natural daylight view over water during the day',
        ],
    },
    'rain': {
        'pos': [
            'a rainy outdoor maritime photograph with visible rain streaks or heavy rain',
            'a wet camera lens covered with raindrops and water droplets',
        ],
        'neg': [
            'a dry daytime or cloudy outdoor maritime photograph without rain or lens droplets',
            'a clean camera view over the sea without rain streaks',
        ],
    },
    'hazy_zs': {
        'pos': [
            'a real-world hazy maritime photograph with thick sea fog and low visibility',
            'a foggy and misty sea or harbor scene obscured by atmospheric haze',
            'a dense haze maritime photo with washed-out distant ships and shoreline',
        ],
        'neg': [
            'a crystal clear, crisp, haze-free maritime photograph with high visibility',
            'a clear sharp sea or coastal photograph with distinct distant horizon and details',
            'a clean haze-free overcast or daylight maritime photo',
        ],
    },
    'overcast_vs_sunny': {
        'pos': [
            'a maritime photograph under overcast, cloudy, or soft neutral diffused daylight with grey or pale sky',
            'a cloudy day at sea with muted soft lighting and no harsh sun glare',
        ],
        'neg': [
            'a bright sunny maritime photograph under harsh direct sunlight with vivid deep blue sky and strong sun glare',
            'a bright tropical sunny beach or sea photo with intense blue sky and harsh sunlit contrast',
        ],
    },
    'natural_hq': {
        'pos': [
            'a sharp, clean, natural high-quality photograph',
            'a crisp, clear real-world camera photograph with natural textures',
        ],
        'neg': [
            'a blurry, out-of-focus, heavily compressed, pixelated, low-quality image',
            'a noisy low-resolution CCTV screenshot with text overlays or artifacts',
        ],
    },
}


def compute_dhash64(gray: np.ndarray) -> str:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return f'{bits:016x}'


def compute_cpu_stats(path_str: str):
    out = {'path': path_str, 'readable': 0}
    try:
        st = os.stat(path_str)
        out['file_bytes'] = int(st.st_size)
        with open(path_str, 'rb') as f:
            raw = f.read()
        out['sha256_16'] = hashlib.sha256(raw).hexdigest()[:16]
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            return out, None
        h, w = bgr.shape[:2]
        if h < 16 or w < 16:
            return out, None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out['readable'] = 1
        out['width'] = int(w)
        out['height'] = int(h)
        out['min_side'] = int(min(h, w))
        out['aspect_ratio'] = round(float(w) / float(h), 4)

        # Standardized max-side 512 image for scale-consistent photometry, DC, sharpness & FADE
        scale = min(1.0, 384.0 / float(max(h, w)))
        if scale < 1.0:
            rgb_s = cv2.resize(rgb, (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
                               interpolation=cv2.INTER_AREA)
        else:
            rgb_s = rgb

        rgb_f = rgb_s.astype(np.float32) / 255.0
        y = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
        out['dhash64'] = compute_dhash64((y * 255.0).astype(np.uint8))

        # Black/white border check (top/bottom/left/right 5%)
        bh = max(1, int(rgb_s.shape[0] * 0.05))
        bw = max(1, int(rgb_s.shape[1] * 0.05))
        borders = np.concatenate([
            y[:bh, :].ravel(), y[-bh:, :].ravel(),
            y[:, :bw].ravel(), y[:, -bw:].ravel(),
        ])
        out['black_border_frac'] = round(float(((borders < 0.03) | (borders > 0.985)).mean()), 4)

        q05, q50, q95 = np.percentile(y, [5, 50, 95])
        out['luma_mean'] = round(float(y.mean()), 4)
        out['luma_std'] = round(float(y.std()), 4)
        out['luma_p05'] = round(float(q05), 4)
        out['luma_p50'] = round(float(q50), 4)
        out['luma_p95'] = round(float(q95), 4)
        out['dyn_range'] = round(float(q95 - q05), 4)
        out['dark_frac'] = round(float((y < 0.12).mean()), 4)
        out['very_dark_frac'] = round(float((y < 0.06).mean()), 4)
        out['overexp_frac'] = round(float((y > 0.96).mean()), 4)

        mx = rgb_f.max(axis=2)
        mn = rgb_f.min(axis=2)
        sat = (mx - mn) / (mx + 1e-6)
        out['sat_mean'] = round(float(sat.mean()), 4)
        out['sat_p90'] = round(float(np.percentile(sat, 90)), 4)
        out['b_minus_r'] = round(float((rgb_f[:, :, 2] - rgb_f[:, :, 0]).mean()), 4)
        out['ch_dispersion'] = round(float((mx - mn).mean()), 4)

        # Top 30% sky proxy stats
        sky_h = max(4, int(rgb_f.shape[0] * 0.30))
        sky_rgb = rgb_f[:sky_h, :, :]
        sky_y = y[:sky_h, :]
        sky_sat = sat[:sky_h, :]
        out['sky_luma_mean'] = round(float(sky_y.mean()), 4)
        out['sky_sat_mean'] = round(float(sky_sat.mean()), 4)
        out['sky_b_minus_r'] = round(float((sky_rgb[:, :, 2] - sky_rgb[:, :, 0]).mean()), 4)
        out['sky_overexp_frac'] = round(float((sky_y > 0.96).mean()), 4)

        # Dark channel (15x15 on 512px)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        dc = cv2.erode(mn, k)
        out['dc_mean'] = round(float(dc.mean()), 4)

        # Top-20% 8x8 cell sharpness (Laplacian variance on 512px-normalized gray)
        lap = cv2.Laplacian(y, cv2.CV_32F)
        sh, sw = y.shape
        gh, gw = max(1, sh // 8), max(1, sw // 8)
        cell_vars = []
        for r in range(8):
            for c in range(8):
                patch = lap[r * gh:(r + 1) * gh, c * gw:(c + 1) * gw]
                if patch.size > 16:
                    cell_vars.append(float(patch.var()))
        if cell_vars:
            cell_vars.sort(reverse=True)
            k_top = max(1, int(round(len(cell_vars) * 0.20)))
            out['top20_sharpness'] = round(float(np.mean(cell_vars[:k_top])), 6)
        else:
            out['top20_sharpness'] = 0.0

        # Scale-consistent FADE on max-side 512 RGB
        try:
            fade_val = float(pyfade.fade_array(rgb_s))
            if not np.isfinite(fade_val):
                fade_val = -1.0
        except Exception:
            fade_val = -1.0
        out['fade_384'] = round(fade_val, 4)

        # Prepare resized tensor for GPU models:
        # 1) CLIP 224x224 uint8
        rgb_224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        # 2) MUSIQ / YOLO max-side 640 letterbox or resize -> keep rgb_s (max 512) for MUSIQ (fast, consistent!)
        # Actually pad/resize to 384x512 or keep native aspect at max 512 for MUSIQ via batch-1 or fixed 384x512?
        # MUSIQ works on arbitrary size per image or uniform tensor; resizing to 384x512 keeps aspect close to 4:3/16:9 and allows fast batching!
        # Wait: let's preserve aspect ratio by resizing short side to 384 and center-cropping/padding? No, letterbox breaks MUSIQ borders!
        # Better: resize to (384, 512) if landscape else (512, 384) -> or for batched MUSIQ just resize to (384, 512) for landscape (99% maritime images)!
        # Even cleaner: keep rgb_512 and run MUSIQ in small buckets by (H,W) or resize to (384, 512) since MUSIQ uses multi-scale patches.
        rgb_musiq = cv2.resize(rgb, (512, 384), interpolation=cv2.INTER_AREA) if w >= h else cv2.resize(rgb, (384, 512), interpolation=cv2.INTER_AREA)
        # For YOLO, pass 640-max-side RGB numpy array
        scale_y = min(1.0, 640.0 / float(max(h, w)))
        rgb_yolo = cv2.resize(rgb, (max(32, int(round(w * scale_y))), max(32, int(round(h * scale_y)))),
                              interpolation=cv2.INTER_AREA) if scale_y < 1.0 else rgb

        return out, (rgb_224, rgb_musiq, rgb_yolo)
    except Exception:
        return out, None


class ImageScoreDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        meta, imgs = compute_cpu_stats(self.paths[idx])
        return meta, imgs


def collate_fn(batch):
    metas = [b[0] for b in batch]
    imgs = [b[1] for b in batch]
    return metas, imgs


def encode_prompt_bank(clip_model, device):
    bank = {}
    with torch.no_grad():
        for axis, spec in PROMPT_AXES.items():
            pos_tok = clip.tokenize(spec['pos'], truncate=True).to(device)
            neg_tok = clip.tokenize(spec['neg'], truncate=True).to(device)
            pos_f = F.normalize(clip_model.encode_text(pos_tok).float(), dim=-1)
            neg_f = F.normalize(clip_model.encode_text(neg_tok).float(), dim=-1)
            # Average normalized prompt prototypes per side
            pos_proto = F.normalize(pos_f.mean(dim=0, keepdim=True), dim=-1)
            neg_proto = F.normalize(neg_f.mean(dim=0, keepdim=True), dim=-1)
            bank[axis] = torch.cat([pos_proto, neg_proto], dim=0)  # [2, D]
    return bank


def load_016d_text_feats(clip_model, prompt_path, device):
    if not prompt_path or not os.path.exists(prompt_path):
        return None
    sd = torch.load(prompt_path, map_location='cpu')
    emb = None
    for k in ('module.embedding_prompt', 'embedding_prompt'):
        if k in sd:
            emb = sd[k]
            break
    if emb is None:
        return None
    # Encode learned prompt embeddings via CLIP RN101 text transformer
    with torch.no_grad():
        x = emb.to(device=device, dtype=torch.float32)
        # CoOp3 learned prompt: find EOT token index (standard 016d uses HazePromptLearner)
        # Use HazePromptLearner directly for exact compatibility!
        from basicsr.archs.haze_prompt_arch import HazePromptLearner
        learner = HazePromptLearner(
            clip_model='RN101',
            clip_download_root='/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/clip',
            context_length=8,
            prompt_init=prompt_path,
            temperature=30.0,
            precision='fp32',
        ).to(device)
        learner.eval()
        tf = learner.encode_text(normalize=True).detach().float()  # [3, 512]: [hazy, clean, artifact]
        del learner
        return tf


def list_images(input_dir, exclude_regex=None):
    root = Path(input_dir)
    ex_re = re.compile(exclude_regex) if exclude_regex else None
    paths = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith('.'))
        for fn in sorted(filenames):
            if fn.startswith('.'):
                continue
            ext = os.path.splitext(fn)[1].lower()
            if ext not in IMG_EXTS:
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root)
            if ex_re and ex_re.search(rel):
                continue
            paths.append((full, rel))
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-name', required=True)
    ap.add_argument('--input-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--exclude-regex', default=None)
    ap.add_argument('--yolo-weights', default='/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/yolo/yolo11m.pt')
    ap.add_argument('--clip-root', default='/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/clip')
    ap.add_argument('--prompt-016d', default='/home/xieyuhang/Learn/BasicSR/experiments/016d_HazePrompt_RN101_PairedCoOp3_OWH_4k_B16G1/haze_prompt.pth')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--num-workers', type=int, default=10)
    ap.add_argument('--shard-idx', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--max-images', type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    all_pairs = list_images(args.input_dir, args.exclude_regex)
    if args.max_images > 0:
        all_pairs = all_pairs[:args.max_images]
    shard_pairs = [p for i, p in enumerate(all_pairs) if i % args.num_shards == args.shard_idx]
    print(f'[{args.source_name}] shard {args.shard_idx}/{args.num_shards}: {len(shard_pairs)} / {len(all_pairs)} images', flush=True)
    if not shard_pairs:
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load models
    yolo = YOLO(args.yolo_weights)
    clip_model, _ = clip.load('RN101', device=device, download_root=args.clip_root)
    clip_model.eval().float()
    prompt_bank = encode_prompt_bank(clip_model, device)
    tf_016d = load_016d_text_feats(clip_model, args.prompt_016d, device)
    print(f'[{args.source_name}] Loaded YOLO11m + CLIP-RN101 + 016d({tf_016d is not None})', flush=True)

    musiq_metric = pyiqa.create_metric('musiq', device=device)
    clip_mean = CLIP_MEAN.to(device)
    clip_std = CLIP_STD.to(device)

    ds = ImageScoreDataset([p[0] for p in shard_pairs])
    rel_map = {p[0]: p[1] for p in shard_pairs}
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, collate_fn=collate_fn, persistent_workers=False)

    suffix = f'_s{args.shard_idx}of{args.num_shards}' if args.num_shards > 1 else ''
    csv_path = os.path.join(args.out_dir, f'{args.source_name}{suffix}.csv')
    emb_path = os.path.join(args.out_dir, f'{args.source_name}{suffix}_rn101.npy')

    fieldnames = [
        'source', 'rel_path', 'abs_path', 'readable', 'file_bytes', 'sha256_16', 'dhash64',
        'width', 'height', 'min_side', 'aspect_ratio', 'black_border_frac',
        'luma_mean', 'luma_std', 'luma_p05', 'luma_p50', 'luma_p95', 'dyn_range',
        'dark_frac', 'very_dark_frac', 'overexp_frac',
        'sat_mean', 'sat_p90', 'b_minus_r', 'ch_dispersion',
        'sky_luma_mean', 'sky_sat_mean', 'sky_b_minus_r', 'sky_overexp_frac',
        'dc_mean', 'top20_sharpness', 'fade_384',
        'ship_count', 'ship_max_ratio', 'ship_union_ratio', 'non_maritime_obj_ratio', 'ship_boxes_json',
        'p_maritime', 'p_night', 'p_rain', 'p_hazy_zs', 'p_overcast_vs_sunny', 'p_natural_hq',
        'p_hazy_016d', 'p_art_016d', 'musiq',
    ]

    rows = []
    embs = []
    processed = 0

    with torch.no_grad():
        for metas, imgs in dl:
            valid_idx = [i for i, m in enumerate(metas) if m.get('readable') == 1 and imgs[i] is not None]
            batch_embs = np.zeros((len(metas), 512), dtype=np.float16)

            if valid_idx:
                # 1. CLIP RN101 batch
                clip_np = np.stack([imgs[i][0] for i in valid_idx], axis=0)  # [N, 224, 224, 3]
                clip_t = torch.from_numpy(clip_np).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
                clip_t = (clip_t - clip_mean) / clip_std
                feats = F.normalize(clip_model.encode_image(clip_t).float(), dim=-1)  # [N, 512]
                feats_np = feats.cpu().numpy().astype(np.float16)

                axis_probs = {}
                for axis, proto in prompt_bank.items():
                    logits = 30.0 * (feats @ proto.t())  # [N, 2]
                    probs = logits.softmax(dim=-1)[:, 0].cpu().numpy()
                    axis_probs[axis] = probs

                if tf_016d is not None:
                    logits_16 = 30.0 * (feats @ tf_016d.t())  # [N, 3]: hazy, clean, art
                    p_hc = logits_16[:, :2].softmax(dim=-1)[:, 0].cpu().numpy()
                    p_art = logits_16.softmax(dim=-1)[:, 2].cpu().numpy()
                else:
                    p_hc = np.full(len(valid_idx), -1.0, dtype=np.float32)
                    p_art = np.full(len(valid_idx), -1.0, dtype=np.float32)

                # 2. MUSIQ batch (split by landscape vs portrait to batch cleanly)
                musiq_scores = np.zeros(len(valid_idx), dtype=np.float32)
                land_local = [k for k, i in enumerate(valid_idx) if imgs[i][1].shape[0] == 384]
                port_local = [k for k, i in enumerate(valid_idx) if imgs[i][1].shape[0] != 384]
                for group in (land_local, port_local):
                    if not group:
                        continue
                    m_np = np.stack([imgs[valid_idx[k]][1] for k in group], axis=0)
                    m_t = torch.from_numpy(m_np).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
                    sc = musiq_metric(m_t).detach().cpu().numpy().reshape(-1)
                    for k, val in zip(group, sc):
                        musiq_scores[k] = float(val)

                # 3. YOLO11m batch (ultralytics takes list of BGR numpy arrays!)
                yolo_inputs = [cv2.cvtColor(imgs[i][2], cv2.COLOR_RGB2BGR) for i in valid_idx]
                y_results = yolo.predict(yolo_inputs, imgsz=640, conf=0.25, verbose=False)

                for k, orig_i in enumerate(valid_idx):
                    m = metas[orig_i]
                    batch_embs[orig_i] = feats_np[k]
                    res = y_results[k]
                    yh, yw = imgs[orig_i][2].shape[:2]
                    img_area = float(yh * yw)

                    ship_boxes = []
                    non_mar_max = 0.0
                    mask = np.zeros((yh, yw), dtype=np.uint8)
                    if res.boxes is not None and len(res.boxes) > 0:
                        xyxy = res.boxes.xyxy.cpu().numpy()
                        clss = res.boxes.cls.cpu().numpy().astype(int)
                        confs = res.boxes.conf.cpu().numpy()
                        for box, c, cf in zip(xyxy, clss, confs):
                            x1, y1, x2, y2 = [float(v) for v in box]
                            x1c, y1c = max(0, int(round(x1))), max(0, int(round(y1)))
                            x2c, y2c = min(yw, int(round(x2))), min(yh, int(round(y2)))
                            area = max(0.0, float(x2c - x1c) * float(y2c - y1c)) / img_area
                            if c == BOAT_CLS:
                                ship_boxes.append((area, round(x1 / yw, 4), round(y1 / yh, 4),
                                                   round(x2 / yw, 4), round(y2 / yh, 4), round(float(cf), 3)))
                                if x2c > x1c and y2c > y1c:
                                    mask[y1c:y2c, x1c:x2c] = 1
                            elif c in NON_MARITIME_CLS:
                                if area > non_mar_max:
                                    non_mar_max = area

                    ship_boxes.sort(key=lambda x: x[0], reverse=True)
                    m['ship_count'] = len(ship_boxes)
                    m['ship_max_ratio'] = round(ship_boxes[0][0], 4) if ship_boxes else 0.0
                    m['ship_union_ratio'] = round(float(mask.mean()), 4) if ship_boxes else 0.0
                    m['non_maritime_obj_ratio'] = round(float(non_mar_max), 4)
                    m['ship_boxes_json'] = json.dumps([[b[1], b[2], b[3], b[4], b[5]] for b in ship_boxes[:5]])

                    m['p_maritime'] = round(float(axis_probs['maritime'][k]), 4)
                    m['p_night'] = round(float(axis_probs['night'][k]), 4)
                    m['p_rain'] = round(float(axis_probs['rain'][k]), 4)
                    m['p_hazy_zs'] = round(float(axis_probs['hazy_zs'][k]), 4)
                    m['p_overcast_vs_sunny'] = round(float(axis_probs['overcast_vs_sunny'][k]), 4)
                    m['p_natural_hq'] = round(float(axis_probs['natural_hq'][k]), 4)
                    m['p_hazy_016d'] = round(float(p_hc[k]), 4)
                    m['p_art_016d'] = round(float(p_art[k]), 4)
                    m['musiq'] = round(float(musiq_scores[k]), 2)

            for i, m in enumerate(metas):
                row = {k: m.get(k, '') for k in fieldnames}
                row['source'] = args.source_name
                row['abs_path'] = m['path']
                row['rel_path'] = rel_map[m['path']]
                rows.append(row)
            embs.append(batch_embs)
            processed += len(metas)
            if processed % 1000 < args.batch_size or processed == len(shard_pairs):
                dt = time.time() - t0
                print(f'[{args.source_name} s{args.shard_idx}] {processed}/{len(shard_pairs)} ({processed/max(dt,1e-3):.1f} img/s)', flush=True)

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    np.save(emb_path, np.concatenate(embs, axis=0))
    print(f'[{args.source_name} s{args.shard_idx}] SAVED {len(rows)} rows -> {csv_path} ({time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
