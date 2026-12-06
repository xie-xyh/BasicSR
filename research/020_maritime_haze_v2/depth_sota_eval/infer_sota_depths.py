#!/usr/bin/env python3
"""Isolated SOTA monocular depth inference script for MaritimeHazeV2 benchmark.

Strictly read-only on datasets/MaritimeHazeV2/clear; writes all outputs into
research/020_maritime_haze_v2/depth_sota_eval/depth_maps/<model>/.

Supports:
  - da3_mono       : depth-anything/DA3MONO-LARGE (ByteDance-Seed, 2025.11, Apache 2.0)
  - da3_metric     : depth-anything/DA3METRIC-LARGE (ByteDance-Seed, 2025.11, Apache 2.0, sky head)
  - depthpro2_l    : apple/DepthPro2-L (Apple, 2026.11, DINOv3-L 334M, AMLR non-commercial)
  - depthpro2_h    : apple/DepthPro2-H (Apple, 2026.11, DINOv3-H+ 872M, AMLR non-commercial)
  - moge2_vitl     : Ruicheng/moge-2-vitl-normal (MSRA/Tsinghua, 2025.07, MIT)
  - moge3_vitl     : Ruicheng/moge-3-vitl (MSRA/Tsinghua, 2026.07 NeurIPS 2026, MIT)

Every model writes:
  - disp_u16/<rel>.png : 16-bit uint16 relative disparity [0, 65535] (1=near, 0=far/sky),
                         exact drop-in format matching datasets/MaritimeHazeV2/depth/.
  - logz_u16/<rel>.png : 16-bit uint16 log1p(clip(z, 0, Z_CAP)) / log1p(Z_CAP) (65535=sky/inf),
                         preserving full native depth scale to ~0.014% relative precision.
  - sky_u8/<rel>.png   : uint8 native sky/invalid mask (255=sky/inf, 0=valid) if supported.
  - stats.json         : latency, peak VRAM, vertical monotonicity, focal stats.

Built-in GPU guard: checks probe_020a training log and free VRAM to avoid interfering
with concurrent training runs on shared RTX 3090 GPUs.
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = '/home/xieyuhang/Learn/BasicSR'
EVAL_ROOT = f'{ROOT}/research/020_maritime_haze_v2/depth_sota_eval'
REPOS = f'{EVAL_ROOT}/repos'
WEIGHTS = f'{EVAL_ROOT}/weights'
PYLIBS = f'{EVAL_ROOT}/pylibs'

Z_CAP = 10000.0
LOG_Z_CAP = math.log1p(Z_CAP)


def encode_logz_u16(z: np.ndarray, sky_mask: Optional[np.ndarray] = None) -> np.ndarray:
    zf = np.nan_to_num(z.astype(np.float32), nan=Z_CAP, posinf=Z_CAP, neginf=0.0)
    zf = np.clip(zf, 0.0, Z_CAP)
    u = np.log1p(zf) / LOG_Z_CAP
    u16 = np.clip(np.round(u * 65534.0), 0, 65534).astype(np.uint16)
    if sky_mask is not None:
        u16[sky_mask] = 65535
    u16[~np.isfinite(z)] = 65535
    return u16


def inv_to_disp01(inv_d: np.ndarray, sky_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float, float]:
    arr = np.nan_to_num(inv_d.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.maximum(arr, 0.0)
    if sky_mask is not None:
        arr = arr.copy()
        arr[sky_mask] = 0.0
    p1, p99 = [float(x) for x in np.percentile(arr, [1.0, 99.0])]
    if p99 <= p1 + 1e-10:
        # Fallback if scene is almost all sky
        valid = arr[arr > 0]
        if valid.size > 16:
            p1, p99 = 0.0, float(np.percentile(valid, 99.0))
        else:
            return np.zeros_like(arr, dtype=np.float32), p1, p99
    disp = np.clip((arr - p1) / (p99 - p1 + 1e-8), 0.0, 1.0).astype(np.float32)
    if sky_mask is not None:
        disp[sky_mask] = 0.0
    return disp, p1, p99


def check_probe_near_val(val_freq: int = 1000, buffer_before: int = 25, buffer_after: int = 5) -> Tuple[bool, int]:
    """Return (should_pause, latest_iter) if concurrent probe_020a is near validation."""
    logs = sorted(glob.glob(f'{ROOT}/experiments/probes/probe_020a*/train_*.log'))
    if not logs:
        return False, -1
    lp = logs[-1]
    try:
        # Check if modified within last 60s
        if time.time() - os.path.getmtime(lp) > 90:
            return False, -1
        with open(lp, 'rb') as f:
            f.seek(0, os.SEEK_END)
            sz = f.tell()
            f.seek(max(0, sz - 4096))
            tail = f.read().decode('utf-8', errors='ignore')
        ms = re.findall(r'iter:\s*([\d,]+)', tail)
        if not ms:
            return False, -1
        it = int(ms[-1].replace(',', ''))
        rem = it % val_freq
        if it > 0 and (rem >= val_freq - buffer_before or (rem <= buffer_after and 'Validation' in tail[-400:])):
            return True, it
        return False, it
    except Exception:
        return False, -1


def resize_max_side(rgb_u8: np.ndarray, max_side: int) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    m = max(h, w)
    if max_side <= 0 or m <= max_side:
        return rgb_u8
    scale = max_side / float(m)
    nh = max(32, int(round(h * scale)))
    nw = max(32, int(round(w * scale)))
    return cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA)


def load_da3(model_key: str, device: torch.device, process_res: int):
    import types
    for p in (PYLIBS, f'{REPOS}/depth-anything-3/src'):
        if p not in sys.path:
            sys.path.insert(0, p)
    # Stub unused export/pose_align modules (avoid moviepy/plyfile/open3d/evo for single-view inference)
    if 'depth_anything_3.utils.export' not in sys.modules:
        stub = types.ModuleType('depth_anything_3.utils.export')
        stub.export = lambda *a, **kw: None
        sys.modules['depth_anything_3.utils.export'] = stub
    if 'depth_anything_3.utils.pose_align' not in sys.modules:
        stub2 = types.ModuleType('depth_anything_3.utils.pose_align')
        stub2.align_poses_umeyama = lambda *a, **kw: None
        sys.modules['depth_anything_3.utils.pose_align'] = stub2
    if 'depth_anything_3.utils.gsply_helpers' not in sys.modules:
        stub3 = types.ModuleType('depth_anything_3.utils.gsply_helpers')
        sys.modules['depth_anything_3.utils.gsply_helpers'] = stub3
    from depth_anything_3.api import DepthAnything3

    wdir = f'{WEIGHTS}/DA3MONO-LARGE' if model_key == 'da3_mono' else f'{WEIGHTS}/DA3METRIC-LARGE'
    model = DepthAnything3.from_pretrained(wdir).to(device).eval()

    @torch.inference_mode()
    def run_one(rgb_u8: np.ndarray):
        h, w = rgb_u8.shape[:2]
        t0 = time.perf_counter()
        pred = model.inference(
            [rgb_u8],
            process_res=process_res,
            process_res_method='upper_bound_resize',
        )
        depth_small = torch.from_numpy(pred.depth[0]).float().unsqueeze(0).unsqueeze(0)
        depth_hw = F.interpolate(depth_small, size=(h, w), mode='bicubic', align_corners=False)[0, 0].numpy()
        depth_hw = np.maximum(depth_hw, 1e-4)

        sky_hw = None
        if pred.sky is not None:
            sky_small = torch.from_numpy(pred.sky[0].astype(np.float32)).unsqueeze(0).unsqueeze(0)
            sky_hw = F.interpolate(sky_small, size=(h, w), mode='bilinear', align_corners=False)[0, 0].numpy() >= 0.5
        if device.type == 'cuda':
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0

        inv_raw = 1.0 / np.clip(depth_hw, 1e-3, 1e6)
        disp_01, p1, p99 = inv_to_disp01(inv_raw, sky_mask=sky_hw)
        meta = {
            'raw_p5': round(float(np.percentile(depth_hw, 5)), 4),
            'raw_p95': round(float(np.percentile(depth_hw, 95)), 4),
            'sky_frac': round(float(sky_hw.mean()), 4) if sky_hw is not None else -1.0,
            'inv_p1': round(p1, 6), 'inv_p99': round(p99, 6),
        }
        return disp_01, depth_hw, sky_hw, ms, meta

    return model, run_one


def load_depthpro2(model_key: str, device: torch.device, max_side: int):
    import types
    p = f'{REPOS}/ml-depth-pro-2/src'
    if p not in sys.path:
        sys.path.insert(0, p)
    # Stub unused video/HEIF loaders (we pass RGB numpy arrays directly)
    for modname in ('av', 'pillow_heif'):
        if modname not in sys.modules:
            m = types.ModuleType(modname)
            if modname == 'av':
                m.VideoFrame = object
            if modname == 'pillow_heif':
                m.register_heif_opener = lambda: None
            sys.modules[modname] = m
    from depth_pro_2.model import DepthPro2, to_normalized_tensor
    from depth_pro_2.network.fov import FOVEstimator

    wdir = f'{WEIGHTS}/DepthPro2-H' if model_key == 'depthpro2_h' else f'{WEIGHTS}/DepthPro2-L'
    prec = torch.bfloat16 if (device.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
    model = DepthPro2.from_pretrained(wdir, precision=prec)
    fov_pt = f'{WEIGHTS}/depthpro2-fov.pt'
    has_fov = False
    if os.path.isfile(fov_pt) and os.path.getsize(fov_pt) > 90_000_000:
        try:
            fov_mod = FOVEstimator(prec)
            sd = torch.load(fov_pt, map_location='cpu', weights_only=True)
            fov_mod.load_state_dict(sd, strict=True)
            model.fov = fov_mod
            has_fov = True
            print(f'[{model_key}] Loaded standalone FOV estimator ({fov_pt})', flush=True)
        except Exception as e:
            print(f'[{model_key}] Warn: FOV load failed ({e}), running focal-normalized inverse depth', flush=True)
    if model_key == 'depthpro2_h' and device.type == 'cuda':
        # Cast encoder/decoder to bf16 on CPU BEFORE moving to GPU (~1.75 GB vs 3.5 GB fp32);
        # keep head and tiny 94MB fov in fp32 to match their internal autocast expectations.
        model.encoder.to(dtype=prec)
        model.decoder.to(dtype=prec)
        model.head.float()
    model = model.to(device).eval()

    @torch.inference_mode()
    def run_one(rgb_u8: np.ndarray):
        h, w = rgb_u8.shape[:2]
        inp_rgb = resize_max_side(rgb_u8, max_side)
        ih, iw = inp_rgb.shape[:2]
        t0 = time.perf_counter()
        x = to_normalized_tensor(inp_rgb, device=device)
        out = model.infer(x)
        inv_t = out['inverse_depth'].float().unsqueeze(0).unsqueeze(0)
        if (ih, iw) != (h, w):
            inv_hw = F.interpolate(inv_t, size=(h, w), mode='bicubic', align_corners=False)[0, 0].cpu().numpy()
        else:
            inv_hw = inv_t[0, 0].cpu().numpy()
        inv_hw = np.maximum(np.nan_to_num(inv_hw, nan=0.0, posinf=0.0, neginf=0.0), 0.0)

        f_px_est = None
        if out['focallength_px'] is not None:
            f_px_in = float(out['focallength_px'].float().item())
            f_px_est = f_px_in * (w / float(iw))
            # depth = f_px / (W * inverse_depth)
            with np.errstate(divide='ignore', invalid='ignore'):
                depth_hw = np.where(inv_hw > 1e-7, f_px_est / (float(w) * inv_hw), np.inf).astype(np.float32)
            sky_hw = (~np.isfinite(depth_hw)) | (depth_hw > 3000.0)
        else:
            # Canonical f/W = 0.85 fallback if FOV estimator unavailable
            with np.errstate(divide='ignore', invalid='ignore'):
                depth_hw = np.where(inv_hw > 1e-7, 0.85 / inv_hw, np.inf).astype(np.float32)
            sky_hw = (~np.isfinite(depth_hw)) | (inv_hw <= 1e-5)

        if device.type == 'cuda':
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0

        disp_01, p1, p99 = inv_to_disp01(inv_hw, sky_mask=sky_hw)
        finite_z = depth_hw[np.isfinite(depth_hw) & (depth_hw < 3000.0)]
        meta = {
            'infer_hw': [ih, iw],
            'has_fov': has_fov,
            'f_px': round(f_px_est, 2) if f_px_est is not None else -1.0,
            'z_p5': round(float(np.percentile(finite_z, 5)), 3) if finite_z.size > 10 else -1.0,
            'z_p95': round(float(np.percentile(finite_z, 95)), 3) if finite_z.size > 10 else -1.0,
            'sky_frac': round(float(sky_hw.mean()), 4),
        }
        return disp_01, depth_hw, sky_hw, ms, meta

    return model, run_one


def load_moge(model_key: str, device: torch.device, resolution_level: int, max_side: int):
    paths = [f'{REPOS}/MoGe', f'{REPOS}/utils3d-moge']
    if model_key == 'moge3_vitl':
        paths.append(f'{REPOS}/FlexGEMM')
    for p in paths:
        if p not in sys.path:
            sys.path.insert(0, p)

    if model_key == 'moge3_vitl':
        from moge.model.v3 import MoGeModel
        ckpt = f'{WEIGHTS}/moge-3-vitl/model.pt'
    else:
        from moge.model.v2 import MoGeModel
        ckpt = f'{WEIGHTS}/moge-2-vitl-normal/model.pt'

    model = MoGeModel.from_pretrained(ckpt).to(device).eval()

    @torch.inference_mode()
    def run_one(rgb_u8: np.ndarray):
        h, w = rgb_u8.shape[:2]
        inp_rgb = resize_max_side(rgb_u8, max_side)
        ih, iw = inp_rgb.shape[:2]
        t0 = time.perf_counter()
        img_t = torch.from_numpy(inp_rgb).permute(2, 0, 1).float().to(device) / 255.0
        if model_key == 'moge3_vitl':
            out = model.infer(img_t, resolution_level=resolution_level, apply_mask=True, refine_steps=3, use_fp16=True)
        else:
            out = model.infer(img_t, resolution_level=resolution_level, apply_mask=True, use_fp16=True)

        d_small = out['depth'].float()
        m_small = out['mask'].bool()
        sky_small = (~m_small) | (~torch.isfinite(d_small)) | (d_small <= 0)
        # Compute inverse depth at model output res before resizing so inf never blurs into NaN
        inv_small = torch.where(sky_small, torch.zeros_like(d_small), 1.0 / torch.clamp(torch.nan_to_num(d_small, nan=1e6, posinf=1e6), min=0.05))
        if (ih, iw) != (h, w):
            inv_hw = F.interpolate(inv_small.unsqueeze(0).unsqueeze(0), size=(h, w), mode='bicubic', align_corners=False)[0, 0].cpu().numpy()
            sky_hw = F.interpolate(sky_small.float().unsqueeze(0).unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False)[0, 0].cpu().numpy() >= 0.5
        else:
            inv_hw = inv_small.cpu().numpy()
            sky_hw = sky_small.cpu().numpy()

        inv_hw = np.maximum(np.nan_to_num(inv_hw, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        with np.errstate(divide='ignore', invalid='ignore'):
            depth_hw = np.where((~sky_hw) & (inv_hw > 1e-7), 1.0 / inv_hw, np.inf).astype(np.float32)

        if device.type == 'cuda':
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0

        disp_01, p1, p99 = inv_to_disp01(inv_hw, sky_mask=sky_hw)
        finite_z = depth_hw[np.isfinite(depth_hw)]
        fx_norm = float(out['intrinsics'][0, 0].float().item()) if 'intrinsics' in out else -1.0
        meta = {
            'infer_hw': [ih, iw],
            'fx_norm': round(fx_norm, 4),
            'z_p5': round(float(np.percentile(finite_z, 5)), 3) if finite_z.size > 10 else -1.0,
            'z_p95': round(float(np.percentile(finite_z, 95)), 3) if finite_z.size > 10 else -1.0,
            'sky_frac': round(float(sky_hw.mean()), 4),
        }
        return disp_01, depth_hw, sky_hw, ms, meta

    return model, run_one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['da3_mono', 'da3_metric', 'depthpro2_l', 'depthpro2_h', 'moge2_vitl', 'moge3_vitl'])
    ap.add_argument('--manifest', default=f'{EVAL_ROOT}/eval_manifest.json')
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--process-res', type=int, default=504, help='DA3 process_res (default 504, matches DAv2 518)')
    ap.add_argument('--max-side', type=int, default=1024, help='Max side cap for DepthPro2/MoGe for VRAM safety')
    ap.add_argument('--moge-res-level', type=int, default=9)
    ap.add_argument('--min-free-mib', type=int, default=1200, help='Pause if free GPU MiB drops below this before loading')
    ap.add_argument('--limit', type=int, default=0, help='Optional limit for dry-run')
    ap.add_argument('--tag', default='', help='Optional output subdir suffix')
    args = ap.parse_args()

    out_name = f'{args.model}{args.tag}'
    out_dir = f'{EVAL_ROOT}/depth_maps/{out_name}'
    disp_dir = f'{out_dir}/disp_u16'
    logz_dir = f'{out_dir}/logz_u16'
    sky_dir = f'{out_dir}/sky_u8'
    os.makedirs(disp_dir, exist_ok=True)
    os.makedirs(logz_dir, exist_ok=True)
    os.makedirs(sky_dir, exist_ok=True)

    with open(args.manifest) as f:
        mf = json.load(f)
    items = mf['union_images']
    if args.limit > 0:
        items = items[:args.limit]

    # Filter already completed
    todo = []
    for rel, img_p in items:
        stem_rel = os.path.splitext(rel)[0]
        dp = f'{disp_dir}/{stem_rel}.png'
        zp = f'{logz_dir}/{stem_rel}.png'
        if os.path.isfile(dp) and os.path.isfile(zp):
            continue
        todo.append((rel, img_p, stem_rel, dp, zp, f'{sky_dir}/{stem_rel}.png'))

    print(f'[{out_name}] Total={len(items)}, Todo={len(todo)}, GPU={args.gpu}', flush=True)
    if not todo:
        print(f'[{out_name}] Already complete.', flush=True)
        return

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        free_b, tot_b = torch.cuda.mem_get_info(device)
        print(f'[{out_name}] Pre-load GPU:{args.gpu} free={free_b/1048576:.0f}/{tot_b/1048576:.0f} MiB', flush=True)
        if free_b / 1048576 < args.min_free_mib:
            print(f'[{out_name}] ERROR: free VRAM {free_b/1048576:.0f} < min_free_mib {args.min_free_mib}', flush=True)
            sys.exit(2)
        torch.cuda.reset_peak_memory_stats(device)

    if args.model in ('da3_mono', 'da3_metric'):
        model, run_one = load_da3(args.model, device, args.process_res)
    elif args.model in ('depthpro2_l', 'depthpro2_h'):
        model, run_one = load_depthpro2(args.model, device, args.max_side)
    else:
        model, run_one = load_moge(args.model, device, args.moge_res_level, args.max_side)

    if device.type == 'cuda':
        free_b, _ = torch.cuda.mem_get_info(device)
        alloc_m = torch.cuda.memory_allocated(device) / 1048576
        print(f'[{out_name}] Loaded model: allocated={alloc_m:.0f} MiB, remaining_free={free_b/1048576:.0f} MiB', flush=True)

    records = []
    latencies = []
    t_start = time.time()
    for i, (rel, img_p, stem_rel, dp, zp, sp) in enumerate(todo):
        # Safety check: yield GPU before concurrent probe_020a hits val_freq
        if i % 10 == 0 and device.type == 'cuda':
            near_val, it = check_probe_near_val()
            if near_val:
                print(f'[{out_name}] Concurrent probe_020a at iter {it} (near val_freq=1000) — freeing GPU & waiting...', flush=True)
                model.cpu()
                torch.cuda.empty_cache()
                while True:
                    time.sleep(15)
                    nv, it2 = check_probe_near_val()
                    fb, _ = torch.cuda.mem_get_info(device)
                    if not nv and fb / 1048576 >= args.min_free_mib:
                        break
                model.to(device).eval()
                print(f'[{out_name}] Resumed after probe val (iter {it2})', flush=True)

        bgr = cv2.imread(img_p, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f'[{out_name}] WARN unreadable: {img_p}', flush=True)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        disp_01, depth_hw, sky_hw, ms, meta = run_one(rgb)

        os.makedirs(os.path.dirname(dp), exist_ok=True)
        os.makedirs(os.path.dirname(zp), exist_ok=True)
        cv2.imwrite(dp, np.clip(np.round(disp_01 * 65535.0), 0, 65535).astype(np.uint16), [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
        cv2.imwrite(zp, encode_logz_u16(depth_hw, sky_hw), [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
        if sky_hw is not None:
            os.makedirs(os.path.dirname(sp), exist_ok=True)
            cv2.imwrite(sp, (sky_hw.astype(np.uint8) * 255), [int(cv2.IMWRITE_PNG_COMPRESSION), 1])

        # Skip warmup first 2 images for latency stats
        if i >= 2:
            latencies.append(ms)
        top20 = float(disp_01[:max(1, h // 5), :].mean())
        bot20 = float(disp_01[h - max(1, h // 5):, :].mean())
        rec = {
            'rel': rel, 'h': h, 'w': w, 'ms': round(ms, 2),
            'top20': round(top20, 4), 'bot20': round(bot20, 4),
            'bot_minus_top': round(bot20 - top20, 4),
            'std': round(float(disp_01.std()), 4),
            **meta,
        }
        records.append(rec)

        if i < 3 or (i + 1) % 50 == 0 or (i + 1) == len(todo):
            pk = torch.cuda.max_memory_allocated(device) / 1048576 if device.type == 'cuda' else 0.0
            fb = torch.cuda.mem_get_info(device)[0] / 1048576 if device.type == 'cuda' else 0.0
            print(
                f'[{out_name}] {i+1:3d}/{len(todo)} {rel[:42]:42s} '
                f'{ms:6.1f}ms bot-top={bot20-top20:+.3f} peak={pk:.0f}MiB free={fb:.0f}MiB {meta}',
                flush=True,
            )

    peak_mib = torch.cuda.max_memory_allocated(device) / 1048576 if device.type == 'cuda' else 0.0
    stats = {
        'model': out_name,
        'n_computed': len(records),
        'total_wall_s': round(time.time() - t_start, 2),
        'latency_mean_ms': round(float(np.mean(latencies)), 2) if latencies else round(float(np.mean([r['ms'] for r in records])), 2),
        'latency_median_ms': round(float(np.median(latencies)), 2) if latencies else round(float(np.median([r['ms'] for r in records])), 2),
        'peak_vram_mib': round(peak_mib, 1),
        'mean_bot_minus_top': round(float(np.mean([r['bot_minus_top'] for r in records])), 4),
        'n_inverted': sum(1 for r in records if r['bot_minus_top'] < 0.0),
        'n_flat': sum(1 for r in records if r['std'] < 0.05),
        'args': vars(args),
        'records': records,
    }
    stats_p = f'{out_dir}/stats.json'
    if os.path.isfile(stats_p):
        try:
            old = json.load(open(stats_p))
            old_map = {r['rel']: r for r in old.get('records', [])}
            for r in records:
                old_map[r['rel']] = r
            stats['records'] = list(old_map.values())
            stats['n_total'] = len(stats['records'])
        except Exception:
            pass
    with open(stats_p, 'w') as f:
        json.dump(stats, f, indent=2)
    print(
        f'[{out_name}] DONE n={len(records)} mean_ms={stats["latency_mean_ms"]} '
        f'peak_vram={peak_mib:.0f}MiB bot-top={stats["mean_bot_minus_top"]:+.4f} inv={stats["n_inverted"]}',
        flush=True,
    )


if __name__ == '__main__':
    main()
