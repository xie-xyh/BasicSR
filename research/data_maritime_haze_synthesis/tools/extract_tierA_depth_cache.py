#!/usr/bin/env python3
"""Extract lossless 16-bit PNG relative disparity cache using Depth-Anything-V2-Large.

Caches full-resolution normalized disparity [0, 1] -> uint16 [0, 65535] under:
    datasets/MaritimeSourcePool/depth_cache_dav2_large/<source>/<stem>.png

Supports:
  - `--manifest <txt>`: extract only listed `<source>/<filename>` entries (e.g. 1,000-pair prototype)
  - `--all-clean-tierA`: extract all 9,996 clean-camera Tier-A maritime images
  - `--num-shards K --shard-id I`: clean multi-GPU parallel sharding (e.g., 2x RTX 3090)
  - Automatic resume: skips already-cached valid uint16 PNGs with matching (H, W)
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
EXCLUDED_TIER_A_SOURCES = {
    'marine_obj_insseg',
    'marishipinsseg',
    'mcships_lite',
    'small_shipinsseg',
    'multiaqua_sample',
    'ots_sea_clean',
}


def list_all_clean_tierA(pool_root: str):
    tA = os.path.join(pool_root, 'curated_clear/tierA_overcast_neutral')
    items = []
    for src in sorted(os.listdir(tA)):
        if src in EXCLUDED_TIER_A_SOURCES:
            continue
        sd = os.path.join(tA, src)
        if not os.path.isdir(sd):
            continue
        for fn in sorted(os.listdir(sd)):
            if os.path.splitext(fn)[1].lower() in IMG_EXTS:
                items.append(f'{src}/{fn}')
    return items


@torch.no_grad()
def infer_disp_01(model, processor, rgb_u8: np.ndarray, device) -> tuple:
    h, w = rgb_u8.shape[:2]
    pil = Image.fromarray(rgb_u8)
    inputs = processor(images=pil, return_tensors='pt').to(device)
    pred = model(**inputs).predicted_depth
    pred = F.interpolate(pred.unsqueeze(1), size=(h, w), mode='bicubic', align_corners=False).squeeze().float()
    arr = pred.cpu().numpy()
    p1, p99 = [float(x) for x in np.percentile(arr, [1.0, 99.0])]
    disp = np.clip((arr - p1) / (p99 - p1 + 1e-6), 0.0, 1.0).astype(np.float32)
    return disp, p1, p99


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-root', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool')
    ap.add_argument('--depth-model', default='/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/depth_anything_v2/Depth-Anything-V2-Large-hf')
    ap.add_argument('--cache-dir', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool/depth_cache_dav2_large')
    ap.add_argument('--manifest', default=None, help='Text file with one <source>/<filename> per line')
    ap.add_argument('--all-clean-tierA', action='store_true')
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard-id', type=int, default=0)
    args = ap.parse_args()

    if args.manifest:
        with open(args.manifest, 'r', encoding='utf-8') as f:
            rel_items = [ln.strip() for ln in f if ln.strip()]
    elif args.all_clean_tierA:
        rel_items = list_all_clean_tierA(args.pool_root)
    else:
        raise ValueError('Specify either --manifest <path> or --all-clean-tierA')

    shard_items = [it for idx, it in enumerate(rel_items) if idx % args.num_shards == args.shard_id]
    print(f'[depth-cache] shard {args.shard_id}/{args.num_shards}: {len(shard_items)} / {len(rel_items)} images', flush=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    proc = AutoImageProcessor.from_pretrained(args.depth_model)
    model = AutoModelForDepthEstimation.from_pretrained(args.depth_model).to(device).eval()

    tierA_root = os.path.join(args.pool_root, 'curated_clear/tierA_overcast_neutral')
    os.makedirs(args.cache_dir, exist_ok=True)
    log_path = os.path.join(args.cache_dir, f'depth_qa_shard{args.shard_id}.jsonl')

    t0 = time.time()
    n_done = 0
    n_skip = 0
    n_err = 0
    records = []

    for idx, rel in enumerate(shard_items):
        src, fn = rel.split('/', 1)
        stem = os.path.splitext(fn)[0]
        img_p = os.path.join(tierA_root, src, fn)
        out_dir = os.path.join(args.cache_dir, src)
        os.makedirs(out_dir, exist_ok=True)
        out_p = os.path.join(out_dir, f'{stem}.png')

        bgr = cv2.imread(img_p)
        if bgr is None:
            n_err += 1
            continue
        h, w = bgr.shape[:2]

        if os.path.isfile(out_p):
            existing = cv2.imread(out_p, cv2.IMREAD_UNCHANGED)
            if existing is not None and existing.dtype == np.uint16 and existing.shape[:2] == (h, w):
                n_skip += 1
                disp = existing.astype(np.float32) / 65535.0
                top20 = float(disp[:max(1, h // 5), :].mean())
                bot20 = float(disp[h - max(1, h // 5):, :].mean())
                records.append({
                    'rel': rel, 'h': h, 'w': w, 'cached': True,
                    'top20_disp': round(top20, 4), 'bot20_disp': round(bot20, 4),
                    'bot_minus_top': round(bot20 - top20, 4),
                })
                continue

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        disp, p1, p99 = infer_disp_01(model, proc, rgb, device)
        u16 = np.clip(np.round(disp * 65535.0), 0, 65535).astype(np.uint16)
        ok = cv2.imwrite(out_p, u16)
        if not ok:
            n_err += 1
            continue
        n_done += 1

        top20 = float(disp[:max(1, h // 5), :].mean())
        bot20 = float(disp[h - max(1, h // 5):, :].mean())
        records.append({
            'rel': rel, 'h': h, 'w': w, 'cached': False,
            'raw_p1': round(p1, 4), 'raw_p99': round(p99, 4),
            'top20_disp': round(top20, 4), 'bot20_disp': round(bot20, 4),
            'bot_minus_top': round(bot20 - top20, 4),
        })

        if (n_done + n_skip) % 100 == 0 or (idx + 1) == len(shard_items):
            dt = time.time() - t0
            rate = max(1, n_done) / max(dt, 1e-6)
            print(f'[depth-cache s{args.shard_id}] {idx+1}/{len(shard_items)} (new={n_done}, skip={n_skip}, err={n_err}) '
                  f'elapsed={dt:.1f}s ({rate:.2f} img/s)', flush=True)

    with open(log_path, 'w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    inv_cnt = sum(1 for r in records if r['bot_minus_top'] < 0.0)
    print(f'[depth-cache s{args.shard_id}] DONE in {time.time()-t0:.1f}s | new={n_done} skip={n_skip} err={n_err} '
          f'| inverted_vert_depth={inv_cnt}/{len(records)}', flush=True)


if __name__ == '__main__':
    main()
