#!/usr/bin/env python3
"""Unified bit-for-bit DehazeBench-aligned evaluator for 022 Stage-1 & Stage-2 probes.

Strictly reuses `eval_020a_probe.py` inference (`infer_image`), NR cap, pyfade, and physical stats
(sHF, sky_dBR, dL1, dY, y_std, sat, dark%), adds `@640w` NIQE/BRISQUE, plus paired PSNR/SSIM/LPIPS
and `is_identity` / `near_clear` subgroup breakdown on `mhv2_syn_val200` and `mhv2_syn_test`.

Supported splits:
  - v4_real_val   (N=120, MaritimeRealHazy_V4/val)
  - v4_real_test  (N=150, MaritimeRealHazy_V4/test)
  - owh_real_test (N=500, OWH/real-test)
  - syn_val200    (N=200, MaritimeHazeV2/synthetic/val fast200 paired)
  - syn_test      (N=583, MaritimeHazeV2/synthetic/test paired)
"""
import os

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse
import concurrent.futures
import csv
import json
import multiprocessing
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyiqa
import torch
import yaml

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

REPO_ROOT = Path('/home/xieyuhang/Learn/BasicSR')
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'research/020_maritime_haze_v2/tools'))

from basicsr.archs import build_network
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim
import eval_020a_probe as ep

DEFAULT_OUT = REPO_ROOT / 'research/022_synth_loss_v4_probe/eval'


def _cpu_job_with_640(args):
    """Exact same pyfade (fade_array) + physical stats as eval_020a_probe."""
    cv2.setNumThreads(0)
    idx, out_rgb, hazy_rgb = args
    from pyfade import fade_array
    out_nr = ep._cap_for_nr(out_rgb)
    fade_val = float(fade_array(np.ascontiguousarray(out_nr)))
    phys = ep._compute_physical_stats(out_rgb, hazy_rgb)
    return idx, fade_val, phys


def list_items(split_id: str):
    if split_id in ('real_val', 'real_test', 'v4_real_val', 'v4_real_test'):
        sub = 'val' if split_id.endswith('_val') else 'test'
        root = REPO_ROOT / 'datasets/MaritimeRealHazy' / sub
        mlist = REPO_ROOT / 'datasets/MaritimeRealHazy/manifests' / f'{sub}.txt'
        items = []
        for ln in open(mlist, encoding='utf-8'):
            rel = ln.strip()
            if not rel:
                continue
            src = rel.split('/')[0]
            items.append({'name': rel.replace('/', '__'), 'rel': rel, 'source': src, 'lq': str(root / rel)})
        return False, items
    if split_id == 'owh_real_test':
        root = REPO_ROOT / 'datasets/OWH/real-test'
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in exts)
        return False, [{'name': p.stem, 'rel': p.name, 'source': 'owh_real_test', 'lq': str(p)} for p in files]
    if split_id in ('syn_val200', 'syn_test', 'syn_val200_m61', 'syn_test_m61'):
        is_m61 = split_id.endswith('_m61')
        sub = 'val' if 'val' in split_id else 'test'
        mfile = 'meta_info_val_fast200.txt' if 'val200' in split_id else 'meta_info_test.txt'
        lq_sub = 'lq_m61' if is_m61 else 'lq'
        base = REPO_ROOT / 'datasets/MaritimeHazeV2/synthetic'
        # Optional metadata CSV for is_identity / regime tags
        reg_map = {}
        mc = REPO_ROOT / f'datasets/MaritimeHazeV2/manifests/synthetic_{sub}_manifest.csv'
        if not mc.is_file():
            mc = base / sub / 'manifest.csv'
        if is_m61:
            jp = REPO_ROOT / f'datasets/MaritimeHazeV2/manifests/synthetic_{sub}_m61_params.jsonl'
            if jp.is_file():
                for ln in open(jp, encoding='utf-8'):
                    if ln.strip():
                        rr = json.loads(ln)
                        reg_map[rr['flat_name']] = (rr.get('regime', ''), str(rr.get('is_identity', 0)))
        elif mc.is_file():
            for r in csv.DictReader(open(mc, encoding='utf-8')):
                rk = r.get('rel_path') or r.get('lq_rel') or r.get('name') or ''
                reg_map[rk] = (r.get('regime', ''), str(r.get('is_identity', '0')))
                reg_map[os.path.splitext(rk)[0]] = (r.get('regime', ''), str(r.get('is_identity', '0')))
        items = []
        for ln in open(base / mfile, encoding='utf-8'):
            toks = ln.strip().split()
            if not toks:
                continue
            rel = toks[0]
            stem = os.path.splitext(rel)[0]
            reg, isid = reg_map.get(rel, reg_map.get(stem, ('', '0')))
            lq_p = base / sub / lq_sub / rel
            gt_p = base / sub / 'gt' / rel
            if not lq_p.is_file():
                for ext in ('.png', '.jpg', '.jpeg'):
                    cand = base / sub / lq_sub / (stem + ext)
                    if cand.is_file():
                        lq_p = cand; break
            items.append({'name': rel.replace('/', '__'), 'rel': rel, 'source': rel.split('/')[0], 'regime': reg, 'is_identity': isid, 'lq': str(lq_p), 'gt': str(gt_p)})
        return True, items
    raise ValueError(f'Unknown split: {split_id}')


def load_model_generic(kind: str, cfg_path: str, ckpt_path: str, param_key: str, device: torch.device):
    if kind == 'hazy':
        return None
    opt = yaml.safe_load(open(cfg_path, encoding='utf-8'))
    net_opt = dict(opt['network_g'])
    if kind == 'sfnet':
        net = build_network(net_opt)
        sd = torch.load(ckpt_path, map_location='cpu')
        if param_key and param_key in sd:
            sd = sd[param_key]
        elif 'params_ema' in sd:
            sd = sd['params_ema']
        elif 'params' in sd:
            sd = sd['params']
        net.load_state_dict(sd, strict=True)
        if hasattr(net, 'fold_reparam'):
            net.fold_reparam()
        return net.to(device).eval()
    if kind == 'lora':
        net = build_network(net_opt)
        sd = torch.load(ckpt_path, map_location='cpu')
        if param_key and param_key in sd:
            sd = sd[param_key]
        elif 'params_ema' in sd:
            sd = sd['params_ema']
        elif 'params' in sd:
            sd = sd['params']
        if hasattr(net, 'load_lora_state_dict') and len(sd) < 200:
            net.load_lora_state_dict(sd, strict=True)
        else:
            missing, unexpected = net.load_state_dict(sd, strict=False)
            if unexpected:
                print(f'  [WARN] unexpected keys: {unexpected[:5]}')
        return net.to(device).eval()
    raise ValueError(f'Unknown kind: {kind}')


def to_tensor_01(rgb_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb_u8)).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0


def eval_arm_split(arm_name, net, split_id, out_dir: Path, device, metrics_gpu, cpu_workers=4, save_vis_dir: Path = None):
    t0 = time.time()
    is_paired, items = list_items(split_id)
    n = len(items)
    if save_vis_dir is not None:
        save_vis_dir.mkdir(parents=True, exist_ok=True)

    recs = [None] * n
    if is_paired:
        for i, it in enumerate(items):
            lq_bgr = cv2.imread(it['lq'], cv2.IMREAD_COLOR)
            gt_bgr = cv2.imread(it['gt'], cv2.IMREAD_COLOR)
            lq_rgb = cv2.cvtColor(lq_bgr, cv2.COLOR_BGR2RGB)
            gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
            if net is None:
                out_rgb = lq_rgb
            else:
                out_rgb = ep.infer_image(net, lq_rgb, device)
            # BasicSR calculate_psnr/ssim operate on HWC [0, 255] uint8 RGB/BGR identically when test_y_channel=False
            psnr = float(calculate_psnr(out_rgb, gt_rgb, crop_border=0, test_y_channel=False))
            ssim = float(calculate_ssim(out_rgb, gt_rgb, crop_border=0, test_y_channel=False))
            with torch.no_grad():
                to_cap = ep._cap_for_nr(out_rgb)
                tg_cap = ep._cap_for_nr(gt_rgb)
                lp = float(metrics_gpu['lpips'](to_tensor_01(to_cap, device), to_tensor_01(tg_cap, device)).item())
            # Also detect exact near-identity pairs directly from lq vs gt PSNR if manifest missing
            in_psnr = float(calculate_psnr(lq_rgb, gt_rgb, crop_border=0, test_y_channel=False))
            is_id = 1 if (it['is_identity'] == '1' or in_psnr >= 42.0) else 0
            is_nc = 1 if (it['regime'] == 'near_clear_guard' or in_psnr >= 27.0) else 0
            recs[i] = {
                'name': it['name'], 'source': it['source'], 'regime': it['regime'],
                'is_identity': is_id, 'is_near_clear': is_nc, 'in_psnr': round(in_psnr, 3),
                'psnr': psnr, 'ssim': ssim, 'lpips': lp,
            }
            if (i + 1) % 100 == 0 or (i + 1) == n:
                print(f'  [{arm_name} | {split_id}] {i+1}/{n} PSNR={np.mean([r["psnr"] for r in recs[:i+1]]):.2f} SSIM={np.mean([r["ssim"] for r in recs[:i+1]]):.4f} LPIPS={np.mean([r["lpips"] for r in recs[:i+1]]):.4f}', flush=True)
        hazy_only = [r for r in recs if r['is_identity'] == 0]
        id_only = [r for r in recs if r['is_identity'] == 1]
        nc_only = [r for r in recs if r['is_near_clear'] == 1]
        summary = {
            'arm': arm_name, 'split': split_id, 'n': n, 'elapsed_sec': round(time.time() - t0, 1),
            'psnr': round(float(np.mean([r['psnr'] for r in recs])), 4),
            'ssim': round(float(np.mean([r['ssim'] for r in recs])), 5),
            'lpips': round(float(np.mean([r['lpips'] for r in recs])), 5),
            'hazy_n': len(hazy_only),
            'hazy_psnr': round(float(np.mean([r['psnr'] for r in hazy_only])), 4) if hazy_only else None,
            'identity_n': len(id_only),
            'identity_psnr': round(float(np.mean([r['psnr'] for r in id_only])), 4) if id_only else None,
            'near_clear_n': len(nc_only),
            'near_clear_psnr': round(float(np.mean([r['psnr'] for r in nc_only])), 4) if nc_only else None,
        }
    else:
        futs = {}
        mp_ctx = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers=cpu_workers, mp_context=mp_ctx, initializer=ep._init_cpu_worker) as pool:
            gpu_rows = [None] * n
            for i, it in enumerate(items):
                lq_bgr = cv2.imread(it['lq'], cv2.IMREAD_COLOR)
                lq_rgb = cv2.cvtColor(lq_bgr, cv2.COLOR_BGR2RGB)
                out_rgb = lq_rgb if net is None else ep.infer_image(net, lq_rgb, device)
                if save_vis_dir is not None:
                    stem = Path(it['name']).stem
                    cv2.imwrite(str(save_vis_dir / f'{stem}.png'), cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])
                fut = pool.submit(_cpu_job_with_640, (i, out_rgb.copy(), lq_rgb.copy()))
                futs[i] = fut

                out_nr = ep._cap_for_nr(out_rgb)
                t_nr = to_tensor_01(out_nr, device)
                oh, ow = out_rgb.shape[:2]
                if ow != 640:
                    nh640 = max(64, int(round(oh * 640.0 / ow)))
                    out_640 = cv2.resize(out_rgb, (640, nh640), interpolation=cv2.INTER_AREA if ow > 640 else cv2.INTER_CUBIC)
                else:
                    out_640 = out_rgb
                t_640 = to_tensor_01(out_640, device)

                with torch.no_grad():
                    niqe = float(metrics_gpu['niqe'](t_nr).item())
                    brisq = float(metrics_gpu['brisque'](t_nr).item())
                    niqe640 = float(metrics_gpu['niqe'](t_640).item())
                    brisq640 = float(metrics_gpu['brisque'](t_640).item())
                    musiq = float(metrics_gpu['musiq'](t_nr).item())
                    maniqa = float(metrics_gpu['maniqa'](t_nr).item())
                    clipiqa = float(metrics_gpu['clipiqa'](t_nr).item())
                gpu_rows[i] = {
                    'name': it['name'], 'source': it['source'],
                    'niqe': niqe, 'brisque': brisq, 'niqe_640w': niqe640, 'brisque_640w': brisq640,
                    'musiq': musiq, 'maniqa': maniqa, 'clipiqa': clipiqa,
                }
                # Drain periodically to cap RAM!
                if len(futs) >= cpu_workers * 4:
                    oldest = min(futs.keys())
                    idx_d, fv, ph = futs.pop(oldest).result()
                    r = dict(gpu_rows[idx_d]); r['fade'] = fv; r.update(ph)
                    recs[idx_d] = r
                if (i + 1) % 100 == 0 or (i + 1) == n:
                    print(f'  [{arm_name} | {split_id}] GPU {i+1}/{n} ({(i+1)/max(time.time()-t0,1e-3):.2f} img/s)', flush=True)
            for k in sorted(futs.keys()):
                idx_d, fv, ph = futs[k].result()
                r = dict(gpu_rows[idx_d]); r['fade'] = fv; r.update(ph)
                recs[idx_d] = r

        num_keys = [k for k in recs[0].keys() if isinstance(recs[0][k], (int, float))]
        means = {k: round(float(np.mean([r[k] for r in recs if np.isfinite(r[k])])), 4) for k in num_keys}
        by_src = {}
        for s in sorted({r['source'] for r in recs}):
            sr = [r for r in recs if r['source'] == s]
            by_src[s] = {
                'n': len(sr),
                'fade': round(float(np.mean([r['fade'] for r in sr])), 3),
                'niqe': round(float(np.mean([r['niqe'] for r in sr])), 3),
                'brisque': round(float(np.mean([r['brisque'] for r in sr])), 2),
                'brisque_640w': round(float(np.mean([r['brisque_640w'] for r in sr])), 2),
                'musiq': round(float(np.mean([r['musiq'] for r in sr])), 2),
                'dL1': round(float(np.mean([r.get('dL1_vs_hazy', 0.0) for r in sr])), 4),
                'sHF': round(float(np.mean([r.get('smooth_hf', 0.0) for r in sr])), 3),
            }
        summary = {'arm': arm_name, 'split': split_id, 'n': n, 'elapsed_sec': round(time.time() - t0, 1), 'means': means, 'by_source': by_src}
        print(
            f"  [DONE {arm_name} | {split_id}] FADE={means.get('fade',0):.3f} NIQE={means.get('niqe',0):.3f} "
            f"BRISQ={means.get('brisque',0):.2f} (@640={means.get('brisque_640w',0):.2f}) "
            f"MUSIQ={means.get('musiq',0):.2f} MANIQ={means.get('maniqa',0):.4f} CLIPQ={means.get('clipiqa',0):.4f} "
            f"dL1={means.get('dL1_vs_hazy',0):.4f} dY={means.get('dY_mean',0):+.4f} "
            f"y_std={means.get('y_std',0):.4f} sat={means.get('sat_mean',0):.4f} "
            f"sky_dBR={means.get('sky_b_minus_r_delta',0):+.4f} sHF={means.get('smooth_hf',0):.2f} "
            f"dark%={means.get('dark_clip_pct',0):.2f} ({summary['elapsed_sec']}s)",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    jpath = out_dir / f'{arm_name}__{split_id}.json'
    cpath = out_dir / f'{arm_name}__{split_id}.csv'
    with open(jpath, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with open(cpath, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader(); w.writerows(recs)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True, help='arm_name:kind:cfg:ckpt[:param_key] (comma or repeated)', action='append')
    ap.add_argument('--splits', nargs='+', required=True)
    ap.add_argument('--out-dir', default=str(DEFAULT_OUT))
    ap.add_argument('--save-vis-root', default='')
    ap.add_argument('--cpu-workers', type=int, default=4)
    ap.add_argument('--skip-existing', action='store_true')
    args = ap.parse_args()

    os.chdir(REPO_ROOT)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(args.out_dir)

    pr_splits = ('syn_val200', 'syn_test', 'syn_val200_m61', 'syn_test_m61')
    need_nr = any(s not in pr_splits for s in args.splits)
    need_pr = any(s in pr_splits for s in args.splits)
    metrics_gpu = {}
    if need_nr:
        metrics_gpu['niqe'] = pyiqa.create_metric('niqe', device=device)
        metrics_gpu['brisque'] = pyiqa.create_metric('brisque', device=device)
        metrics_gpu['musiq'] = pyiqa.create_metric('musiq', device=device)
        metrics_gpu['maniqa'] = pyiqa.create_metric('maniqa', device=device)
        metrics_gpu['clipiqa'] = pyiqa.create_metric('clipiqa', device=device)
    if need_pr:
        metrics_gpu['lpips'] = pyiqa.create_metric('lpips', device=device)
    print(f'[INIT] Loaded metrics={list(metrics_gpu.keys())} on {device}', flush=True)

    for raw in args.spec:
        parts = raw.split('|')
        arm_name, kind, cfg, ckpt = parts[0], parts[1], parts[2], parts[3]
        pkey = parts[4] if len(parts) > 4 else 'params_ema'
        todo_splits = [s for s in args.splits if not (args.skip_existing and (out_dir / f'{arm_name}__{s}.json').is_file())]
        if not todo_splits:
            print(f'[SKIP] {arm_name}: all requested splits already evaluated.')
            continue
        net = load_model_generic(kind, cfg, ckpt, pkey, device)
        for s in todo_splits:
            sv = (Path(args.save_vis_root) / arm_name / s) if args.save_vis_root else None
            eval_arm_split(arm_name, net, s, out_dir, device, metrics_gpu, cpu_workers=args.cpu_workers, save_vis_dir=sv)
        if net is not None:
            del net
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
