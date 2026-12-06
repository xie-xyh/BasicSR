#!/usr/bin/env python3
"""Build lossless 16-bit Depth-Anything-V2-Large relative disparity cache for
datasets/MaritimeHazeV2/clear/ (5,806 images) -> datasets/MaritimeHazeV2/depth/.

Key practices from research/data_maritime_haze_synthesis & 019:
  1. Uses relative disparity DAv2-Large-hf (Metric-Outdoor collapses on open sea).
  2. Reuses verified uint16 (H, W)-matched cached maps from
     datasets/MaritimeSourcePool/depth_cache_dav2_large via zero-copy relative symlink
     ONLY for uncropped images (crop_pass == 0).
  3. Always RECOMPUTES depth on all lossless cropped PNGs (crop_pass > 0) so
     removed OSD/watermark borders do not skew p1/p99 disparity normalization.
  4. Uses FP16 autocast for ViT-L forward (019 verified MAE=0.000121 vs FP32) and
     FP32 bicubic resize + [p1, p99] normalization -> uint16 [0, 65535].
  5. Logs vertical depth monotonicity (bot20 - top20) for every single map.
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

ROOT = '/home/xieyuhang/Learn/BasicSR'


@torch.no_grad()
def infer_disp_01(model, processor, rgb_u8: np.ndarray, device, use_fp16: bool = True):
    h, w = rgb_u8.shape[:2]
    pil = Image.fromarray(rgb_u8)
    inputs = processor(images=pil, return_tensors='pt').to(device)
    if use_fp16 and device.type == 'cuda':
        with torch.cuda.amp.autocast(dtype=torch.float16):
            pred = model(**inputs).predicted_depth
    else:
        pred = model(**inputs).predicted_depth
    pred = F.interpolate(pred.float().unsqueeze(1), size=(h, w), mode='bicubic', align_corners=False).squeeze()
    arr = pred.cpu().numpy()
    p1, p99 = [float(x) for x in np.percentile(arr, [1.0, 99.0])]
    disp = np.clip((arr - p1) / (p99 - p1 + 1e-6), 0.0, 1.0).astype(np.float32)
    return disp, p1, p99


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=f'{ROOT}/datasets/MaritimeHazeV2/manifests/clear_manifest.csv')
    ap.add_argument('--clear-root', default=f'{ROOT}/datasets/MaritimeHazeV2/clear')
    ap.add_argument('--old-cache', default=f'{ROOT}/datasets/MaritimeSourcePool/depth_cache_dav2_large')
    ap.add_argument('--out-dir', default=f'{ROOT}/datasets/MaritimeHazeV2/depth')
    ap.add_argument('--log-dir', default=f'{ROOT}/research/020_maritime_haze_v2/logs')
    ap.add_argument('--depth-model', default=f'{ROOT}/experiments/pretrained_models/depth_anything_v2/Depth-Anything-V2-Large-hf')
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard-id', type=int, default=0)
    ap.add_argument('--no-fp16', action='store_true')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    with open(args.manifest, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    shard_rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_id]
    print(f'[DAv2 s{args.shard_id}/{args.num_shards}] Assigned {len(shard_rows)}/{len(rows)} images', flush=True)

    # First try reusing verified old cache for uncropped images (CPU-only fast scan)
    todo = []
    records = []
    n_reused = n_skip_exist = n_err = 0
    for r in shard_rows:
        rel = r['clear_rel_path']
        src = r['source']
        fn = os.path.basename(rel)
        stem = os.path.splitext(fn)[0]
        dst_dir = os.path.join(args.out_dir, src)
        os.makedirs(dst_dir, exist_ok=True)
        dst_p = os.path.join(dst_dir, f'{stem}.png')
        w, h = int(r['width']), int(r['height'])
        is_cropped = int(r['crop_pass']) > 0

        # Already exists in target dir?
        if os.path.exists(dst_p):
            ex = cv2.imread(dst_p, cv2.IMREAD_UNCHANGED)
            if ex is not None and ex.dtype == np.uint16 and ex.shape[:2] == (h, w):
                n_skip_exist += 1
                disp = ex.astype(np.float32) / 65535.0
                top20 = float(disp[:max(1, h // 5), :].mean())
                bot20 = float(disp[h - max(1, h // 5):, :].mean())
                records.append({
                    'clear_rel_path': rel, 'source': src, 'h': h, 'w': w, 'mode': 'existing',
                    'top20': round(top20, 4), 'bot20': round(bot20, 4), 'bot_minus_top': round(bot20 - top20, 4),
                    'std': round(float(disp.std()), 4),
                })
                continue
            else:
                os.unlink(dst_p)

        # Reuse old cache strictly for uncropped images with exact (h, w) uint16 match
        reused_ok = False
        if not is_cropped:
            cand_paths = [
                os.path.join(args.old_cache, src, f'{stem}.png'),
                os.path.join(args.old_cache, src, f"{os.path.splitext(r['orig_rel_path'].replace('/', '__'))[0]}.png"),
            ]
            for cp in cand_paths:
                if os.path.isfile(cp):
                    ex = cv2.imread(cp, cv2.IMREAD_UNCHANGED)
                    if ex is not None and ex.dtype == np.uint16 and ex.shape[:2] == (h, w):
                        rel_target = os.path.relpath(os.path.realpath(cp), start=dst_dir)
                        os.symlink(rel_target, dst_p)
                        n_reused += 1
                        disp = ex.astype(np.float32) / 65535.0
                        top20 = float(disp[:max(1, h // 5), :].mean())
                        bot20 = float(disp[h - max(1, h // 5):, :].mean())
                        records.append({
                            'clear_rel_path': rel, 'source': src, 'h': h, 'w': w, 'mode': 'symlink_cache',
                            'top20': round(top20, 4), 'bot20': round(bot20, 4), 'bot_minus_top': round(bot20 - top20, 4),
                            'std': round(float(disp.std()), 4),
                        })
                        reused_ok = True
                        break
        if not reused_ok:
            todo.append((r, dst_p, is_cropped))

    print(f'[DAv2 s{args.shard_id}] Reused={n_reused}, Existing={n_skip_exist}, NeedGPU={len(todo)}', flush=True)

    t0 = time.time()
    n_new = 0
    if todo:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        proc = AutoImageProcessor.from_pretrained(args.depth_model, local_files_only=True)
        model = AutoModelForDepthEstimation.from_pretrained(args.depth_model, local_files_only=True).to(device).eval()
        use_fp16 = not args.no_fp16

        for i, (r, dst_p, is_cropped) in enumerate(todo):
            rel = r['clear_rel_path']
            img_p = os.path.join(args.clear_root, rel)
            bgr = cv2.imread(img_p, cv2.IMREAD_COLOR)
            if bgr is None:
                n_err += 1
                continue
            h, w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            disp, p1, p99 = infer_disp_01(model, proc, rgb, device, use_fp16=use_fp16)
            u16 = np.clip(np.round(disp * 65535.0), 0, 65535).astype(np.uint16)
            ok = cv2.imwrite(dst_p, u16, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
            if not ok:
                n_err += 1
                continue
            n_new += 1
            top20 = float(disp[:max(1, h // 5), :].mean())
            bot20 = float(disp[h - max(1, h // 5):, :].mean())
            records.append({
                'clear_rel_path': rel, 'source': r['source'], 'h': h, 'w': w,
                'mode': 'computed_cropped' if is_cropped else 'computed_uncropped',
                'raw_p1': round(p1, 4), 'raw_p99': round(p99, 4),
                'top20': round(top20, 4), 'bot20': round(bot20, 4), 'bot_minus_top': round(bot20 - top20, 4),
                'std': round(float(disp.std()), 4),
            })
            if (i + 1) % 200 == 0 or (i + 1) == len(todo):
                dt = time.time() - t0
                print(f'[DAv2 s{args.shard_id}] GPU {i+1}/{len(todo)} ({n_new/max(dt,1e-6):.2f} img/s, elapsed={dt:.1f}s)', flush=True)

    log_p = os.path.join(args.log_dir, f'depth_qa_shard{args.shard_id}.jsonl')
    with open(log_p, 'w', encoding='utf-8') as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    inv = sum(1 for x in records if x['bot_minus_top'] < 0.0)
    flat = sum(1 for x in records if x['std'] < 0.05)
    print(f'[DAv2 s{args.shard_id}] DONE total={len(records)} reused={n_reused} new={n_new} err={n_err} '
          f'inverted={inv} flat={flat} gpu_sec={time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
