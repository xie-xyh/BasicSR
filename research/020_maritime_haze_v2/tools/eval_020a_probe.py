#!/usr/bin/env python3
"""Head-to-head evaluator for 020a probe vs 015e vs 019b (+ hazy input baseline).

Matches DehazeBench strict-RGB protocol:
  - FR (paired splits, native resolution): PSNR, SSIM, LPIPS (VGG), CIEDE2000
  - NR (real splits; optional --paired-nr on paired splits; >3MP capped to 2.5MP):
    FADE, NIQE, BRISQUE, MUSIQ, MANIQA, CLIP-IQA
  - Physical/artifact diagnostics (ALL splits):
    dL1_vs_hazy, dcp_drop, dY_mean, y_std, sky_b_minus_r_delta,
    dark_clip_pct, bright_clip_pct, sat_mean, smooth_hf
  - Stratified group breakdowns for MaritimeHazeV2 synthetic (regime, mtf_mode,
    airlight_mode, gamma_bucket, is_identity, source) and real_hazy (split, source).
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import concurrent.futures
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

REPO_ROOT = Path("/home/xieyuhang/Learn/BasicSR")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from basicsr.archs import build_network
from basicsr.metrics.psnr_ssim import calculate_ssim_pt

NETWORK_G_V2 = {
    "type": "MaritimeSFNet",
    "widths": [36, 72, 144],
    "depths": [3, 3, 8],
    "use_reparam": True,
    "use_cd": True,
    "channel_spatial_attn": True,
    "use_aniso_lk": True,
    "lfm_cutoff_img": 0.025,
    "lfm_edge_img": 0.01,
    "lfm_mod_grids": [8, 16],
    "lk_strip": 31,
    "lk_square": 15,
    "use_axial_global": True,
    "axial_kernel": 7,
    "fcsf_scene_context": True,
    "fcsf_alpha_bias": -1.2,
    "basr_symmetric": True,
    "basr_scene_gate": True,
    "basr_g_max": 6.0,
    "basr_refine": True,
    "use_l2_aniso_lk": True,
    "l2_lk_strip": 15,
    "l2_lk_square": 7,
    "use_mimo_input": True,
    "use_deep_supervision": False,
    "activation_checkpointing": None,
}

DEFAULT_ARMS = {
    "hazy": {"label": "Hazy Input", "ckpt": None, "param_key": None},
    "015e": {
        "label": "015e (OWH 100k EMA)",
        "ckpt": "experiments/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth",
        "param_key": "params_ema",
    },
    "019b": {
        "label": "019b (MH16k 100k EMA)",
        "ckpt": "experiments/019b_MaritimeSFNetV2_gt512_r512_768_MaritimeHaze16k_100k_B16G1/models/net_g_latest.pth",
        "param_key": "params_ema",
    },
    "probe_020a": {
        "label": "probe_020a (MHv2 M6+CR 5k EMA)",
        "ckpt": "experiments/probes/probe_020a_MaritimeSFNetV2_M6online_CR_MHv2_5k_B8G2/models/net_g_latest.pth",
        "param_key": "params_ema",
    },
    "probe_020a_raw": {
        "label": "probe_020a (MHv2 M6+CR 5k params)",
        "ckpt": "experiments/probes/probe_020a_MaritimeSFNetV2_M6online_CR_MHv2_5k_B8G2/models/net_g_latest.pth",
        "param_key": "params",
    },
}

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _init_cpu_worker():
    cv2.setNumThreads(0)


def _cap_for_nr(rgb_u8: np.ndarray) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    if h * w > 3_000_000:
        sc = (2_500_000.0 / float(h * w)) ** 0.5
        return cv2.resize(
            rgb_u8,
            (int(round(w * sc)), int(round(h * sc))),
            interpolation=cv2.INTER_AREA,
        )
    return rgb_u8


def _compute_physical_stats(out_rgb: np.ndarray, hazy_rgb: np.ndarray) -> dict:
    out_f = out_rgb.astype(np.float32) / 255.0
    haz_f = hazy_rgb.astype(np.float32) / 255.0
    if out_f.shape != haz_f.shape:
        haz_f = cv2.resize(haz_f, (out_f.shape[1], out_f.shape[0]), interpolation=cv2.INTER_AREA)

    y_out = 0.299 * out_f[..., 0] + 0.587 * out_f[..., 1] + 0.114 * out_f[..., 2]
    y_haz = 0.299 * haz_f[..., 0] + 0.587 * haz_f[..., 1] + 0.114 * haz_f[..., 2]

    hf = y_out - cv2.GaussianBlur(y_out, (5, 5), 1.0)
    sm = cv2.GaussianBlur(y_out, (9, 9), 2.0)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    mask = grad < np.percentile(grad, 40)
    smooth_hf = float(np.abs(hf[mask]).mean() * 1000.0) if mask.any() else float("nan")

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dcp = cv2.erode(out_f.min(axis=2), k)
    dcp_haz = cv2.erode(haz_f.min(axis=2), k)

    top_h = max(1, out_f.shape[0] // 4)
    sky_out = out_f[:top_h]
    sky_haz = haz_f[:top_h]
    sky_b_minus_r = float((sky_out[..., 2] - sky_out[..., 0]).mean())
    sky_b_minus_r_delta = float(
        ((sky_out[..., 2] - sky_out[..., 0]) - (sky_haz[..., 2] - sky_haz[..., 0])).mean()
    )

    return {
        "dL1_vs_hazy": float(np.abs(out_f - haz_f).mean()),
        "dY_mean": float((y_out - y_haz).mean()),
        "y_std": float(y_out.std()),
        "dcp_mean": float(dcp.mean()),
        "dcp_drop": float(dcp_haz.mean() - dcp.mean()),
        "dark_clip_pct": float((out_f < 0.02).mean() * 100.0),
        "bright_clip_pct": float((out_f > 0.98).mean() * 100.0),
        "sat_mean": float((out_f.max(axis=2) - out_f.min(axis=2)).mean()),
        "smooth_hf": smooth_hf,
        "sky_b_minus_r": sky_b_minus_r,
        "sky_b_minus_r_delta": sky_b_minus_r_delta,
    }


def _cpu_metrics_job(args_tuple):
    from pyfade import fade_array
    from skimage.color import deltaE_ciede2000, rgb2lab

    pred_u8, eval_nr_u8, hazy_u8, gt_u8, do_fade, do_de = args_tuple
    out = {}
    if do_fade:
        try:
            out["fade"] = float(fade_array(np.ascontiguousarray(eval_nr_u8)))
        except Exception:
            out["fade"] = float("nan")
    if do_de and gt_u8 is not None:
        try:
            out["ciede2000"] = float(deltaE_ciede2000(rgb2lab(pred_u8), rgb2lab(gt_u8)).mean())
        except Exception:
            out["ciede2000"] = float("nan")
    try:
        out.update(_compute_physical_stats(pred_u8, hazy_u8))
    except Exception:
        pass
    return out


def _forward_mod4(net: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    _, _, h, w = x.shape
    ph = (4 - h % 4) % 4
    pw = (4 - w % 4) % 4
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    y = net(x)
    if ph or pw:
        y = y[:, :, :h, :w]
    return y.clamp_(0.0, 1.0)


def _feather_mask_1d(length: int, left: int, right: int, device: torch.device) -> torch.Tensor:
    w = torch.ones(length, device=device, dtype=torch.float32)
    if left > 0:
        w[:left] = torch.linspace(0.0, 1.0, left + 2, device=device)[1:-1]
    if right > 0:
        w[-right:] = torch.linspace(1.0, 0.0, right + 2, device=device)[1:-1]
    return w


@torch.inference_mode()
def infer_image(
    net: torch.nn.Module,
    hazy_rgb: np.ndarray,
    device: torch.device,
    tile_mp: float = 3.5,
    tile_size: int = 1536,
    tile_pad: int = 128,
) -> np.ndarray:
    h, w = hazy_rgb.shape[:2]
    x = (
        torch.from_numpy(np.ascontiguousarray(hazy_rgb))
        .permute(2, 0, 1)
        .float()
        .div_(255.0)
        .unsqueeze(0)
        .to(device, non_blocking=True)
    )
    if h * w <= int(tile_mp * 1_000_000):
        y = _forward_mod4(net, x)
    else:
        step = tile_size - 2 * tile_pad
        acc = torch.zeros((1, 3, h, w), device=device, dtype=torch.float32)
        wsum = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)
        ys = list(range(0, max(1, h - tile_size + 1), step))
        if not ys or ys[-1] + tile_size < h:
            ys.append(max(0, h - tile_size))
        xs = list(range(0, max(1, w - tile_size + 1), step))
        if not xs or xs[-1] + tile_size < w:
            xs.append(max(0, w - tile_size))
        for y0 in ys:
            y1 = min(h, y0 + tile_size)
            for x0 in xs:
                x1 = min(w, x0 + tile_size)
                patch = x[:, :, y0:y1, x0:x1]
                out_p = _forward_mod4(net, patch)
                wy = _feather_mask_1d(
                    y1 - y0,
                    tile_pad if y0 > 0 else 0,
                    tile_pad if y1 < h else 0,
                    device,
                )
                wx = _feather_mask_1d(
                    x1 - x0,
                    tile_pad if x0 > 0 else 0,
                    tile_pad if x1 < w else 0,
                    device,
                )
                mask = (wy[:, None] * wx[None, :]).view(1, 1, y1 - y0, x1 - x0)
                acc[:, :, y0:y1, x0:x1] += out_p * mask
                wsum[:, :, y0:y1, x0:x1] += mask
        y = (acc / wsum.clamp_min_(1e-6)).clamp_(0.0, 1.0)
    out = y.squeeze(0).permute(1, 2, 0).mul_(255.0).round_().to(torch.uint8).cpu().numpy()
    return out


def list_split_items(split_id: str) -> tuple[bool, list[dict]]:
    if split_id in ("mhv2_syn_val", "mhv2_syn_test"):
        sp = "val" if split_id == "mhv2_syn_val" else "test"
        base = REPO_ROOT / "datasets/MaritimeHazeV2/synthetic" / sp
        params_path = REPO_ROOT / f"datasets/MaritimeHazeV2/manifests/synthetic_{sp}_params.jsonl"
        meta_by_name = {}
        with open(params_path, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                d = json.loads(ln)
                meta_by_name[d["flat_name"]] = d
        meta_list = REPO_ROOT / f"datasets/MaritimeHazeV2/synthetic/meta_info_{sp}.txt"
        items = []
        for ln in open(meta_list, encoding="utf-8"):
            nm = ln.strip()
            if not nm:
                continue
            d = meta_by_name.get(nm, {})
            src = d.get("clear_rel_path", nm).split("/")[0] if "/" in d.get("clear_rel_path", "") else nm.split("__")[0]
            gp = float(d.get("gamma_pre", 1.0))
            items.append({
                "name": nm,
                "lq_path": str(base / "lq" / nm),
                "gt_path": str(base / "gt" / nm),
                "split_part": sp,
                "source": src,
                "regime": str(d.get("regime", "unknown")),
                "mtf_mode": str(d.get("mtf_mode", "unknown")),
                "airlight_mode": str(d.get("airlight_mode", "unknown")),
                "gamma_bucket": "pre_gamma" if gp > 1.001 else "gamma_1.0",
                "is_identity": str(int(d.get("is_identity", 0))),
            })
        return True, items

    if split_id == "mhv2_real_all":
        items = []
        for sp in ("train", "val", "test"):
            lst = REPO_ROOT / f"datasets/MaritimeHazeV2/manifests/real_hazy_{sp}.txt"
            base = REPO_ROOT / "datasets/MaritimeHazeV2/real_hazy" / sp
            for ln in open(lst, encoding="utf-8"):
                rel = ln.strip()
                if not rel:
                    continue
                src = rel.split("/")[0] if "/" in rel else "unknown"
                items.append({
                    "name": f"{sp}/{rel}",
                    "lq_path": str(base / rel),
                    "gt_path": None,
                    "split_part": sp,
                    "source": src,
                    "regime": "real",
                    "mtf_mode": "real",
                    "airlight_mode": "real",
                    "gamma_bucket": "real",
                    "is_identity": "0",
                })
        return False, items

    if split_id == "owh_real_test":
        base = REPO_ROOT / "datasets/OWH/real-test"
        files = sorted(p for p in base.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
        items = [{
            "name": p.name,
            "lq_path": str(p),
            "gt_path": None,
            "split_part": "real-test",
            "source": "owh_real_test",
            "regime": "real",
            "mtf_mode": "real",
            "airlight_mode": "real",
            "gamma_bucket": "real",
            "is_identity": "0",
        } for p in files]
        return False, items

    raise ValueError(f"Unknown split_id: {split_id}")


def _aggregate_group(recs: list[dict], numeric_keys: list[str]) -> dict:
    means, stds, p10s, p50s, p90s = {}, {}, {}, {}, {}
    for k in numeric_keys:
        vals = [float(r[k]) for r in recs if k in r and isinstance(r[k], (int, float)) and np.isfinite(r[k])]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            means[k] = round(float(arr.mean()), 4)
            stds[k] = round(float(arr.std()), 4)
            p10s[k] = round(float(np.percentile(arr, 10)), 4)
            p50s[k] = round(float(np.percentile(arr, 50)), 4)
            p90s[k] = round(float(np.percentile(arr, 90)), 4)
    return {"n": len(recs), "means": means, "stds": stds, "p10": p10s, "p50": p50s, "p90": p90s}


def load_net(arm_spec: dict, device: torch.device):
    if arm_spec["ckpt"] is None:
        return None
    net = build_network(dict(NETWORK_G_V2)).to(device).eval()
    ckpt_path = REPO_ROOT / arm_spec["ckpt"]
    obj = torch.load(str(ckpt_path), map_location="cpu")
    key = arm_spec["param_key"]
    sd = obj[key] if (key and isinstance(obj, dict) and key in obj) else obj
    net.load_state_dict(sd, strict=True)
    return net


def eval_job(
    arm_id: str,
    split_id: str,
    out_root: Path,
    device: torch.device,
    net,
    nr_models: dict,
    lpips_fn,
    cpu_pool: concurrent.futures.ProcessPoolExecutor,
    paired_nr: bool = False,
    overwrite: bool = False,
    limit: int = 0,
):
    paired, items = list_split_items(split_id)
    if limit > 0:
        items = items[:limit]

    jpath = out_root / "metrics_json" / f"{arm_id}__{split_id}.json"
    cpath = out_root / "metrics_csv" / f"{arm_id}__{split_id}.csv"
    jpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.parent.mkdir(parents=True, exist_ok=True)

    if not overwrite and jpath.is_file() and cpath.is_file():
        try:
            prev = json.loads(jpath.read_text(encoding="utf-8"))
            if prev.get("status") == "DONE" and prev.get("n_eval") == len(items):
                print(f"[SKIP] {arm_id} | {split_id} ({len(items)}) already DONE", flush=True)
                return
        except Exception:
            pass

    run_nr = (not paired) or paired_nr
    t0 = time.time()
    pending = []
    records = []

    def _flush(block_all=False):
        nonlocal pending
        keep = []
        for rec, fut in pending:
            if block_all or fut.done():
                rec.update(fut.result())
                records.append(rec)
            else:
                keep.append((rec, fut))
        pending = keep

    for idx, it in enumerate(items, 1):
        hazy_bgr = cv2.imread(it["lq_path"], cv2.IMREAD_COLOR)
        if hazy_bgr is None:
            raise RuntimeError(f"Failed reading {it['lq_path']}")
        hazy_rgb = cv2.cvtColor(hazy_bgr, cv2.COLOR_BGR2RGB)
        pred_rgb = hazy_rgb if net is None else infer_image(net, hazy_rgb, device)

        gt_rgb = None
        if paired:
            gt_bgr = cv2.imread(it["gt_path"], cv2.IMREAD_COLOR)
            if gt_bgr is None:
                raise RuntimeError(f"Failed reading {it['gt_path']}")
            gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
            assert pred_rgb.shape == gt_rgb.shape, f"Shape mismatch {it['name']}"

        h, w = pred_rgb.shape[:2]
        eval_nr_rgb = _cap_for_nr(pred_rgb)
        gpu_scores = {}

        with torch.inference_mode():
            t_pred = (
                torch.from_numpy(np.ascontiguousarray(pred_rgb))
                .permute(2, 0, 1)
                .float()
                .div_(255.0)
                .unsqueeze(0)
                .to(device, non_blocking=True)
            )
            if paired:
                t_gt = (
                    torch.from_numpy(np.ascontiguousarray(gt_rgb))
                    .permute(2, 0, 1)
                    .float()
                    .div_(255.0)
                    .unsqueeze(0)
                    .to(device, non_blocking=True)
                )
                mse = torch.mean((t_pred.to(torch.float64) - t_gt.to(torch.float64)) ** 2).item()
                gpu_scores["psnr"] = float(10.0 * np.log10(1.0 / mse)) if mse > 0 else 100.0
                gpu_scores["ssim"] = float(calculate_ssim_pt(t_pred, t_gt, crop_border=0, test_y_channel=False).item())
                try:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        gpu_scores["lpips"] = float(lpips_fn(t_pred * 2.0 - 1.0, t_gt * 2.0 - 1.0).item())
                except Exception:
                    gpu_scores["lpips"] = float("nan")

            if run_nr:
                t_nr = (
                    t_pred
                    if eval_nr_rgb is pred_rgb
                    else torch.from_numpy(np.ascontiguousarray(eval_nr_rgb))
                    .permute(2, 0, 1)
                    .float()
                    .div_(255.0)
                    .unsqueeze(0)
                    .to(device, non_blocking=True)
                )
                for mk in ("niqe", "brisque"):
                    try:
                        v = float(nr_models[mk](t_nr).item())
                        gpu_scores[mk] = v if np.isfinite(v) else float("nan")
                    except Exception:
                        gpu_scores[mk] = float("nan")
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    for mk in ("musiq", "maniqa", "clipiqa"):
                        try:
                            v = float(nr_models[mk](t_nr).item())
                            gpu_scores[mk] = v if np.isfinite(v) else float("nan")
                        except Exception:
                            gpu_scores[mk] = float("nan")

        rec = {
            "name": it["name"],
            "split_part": it["split_part"],
            "source": it["source"],
            "regime": it["regime"],
            "mtf_mode": it["mtf_mode"],
            "airlight_mode": it["airlight_mode"],
            "gamma_bucket": it["gamma_bucket"],
            "is_identity": it["is_identity"],
            "h": h,
            "w": w,
            **gpu_scores,
        }
        fut = cpu_pool.submit(_cpu_metrics_job, (pred_rgb, eval_nr_rgb, hazy_rgb, gt_rgb, True, paired))
        pending.append((rec, fut))
        if len(pending) >= 24:
            r0, f0 = pending.pop(0)
            r0.update(f0.result())
            records.append(r0)
            _flush(False)

        if idx % 150 == 0 or idx == len(items):
            _flush(idx == len(items))
            dt = time.time() - t0
            rate = idx / max(dt, 1e-6)
            msg = f"[{arm_id} | {split_id}] {idx}/{len(items)} ({rate:.2f} img/s)"
            if records:
                if paired:
                    msg += (
                        f" PSNR={np.nanmean([r['psnr'] for r in records]):.2f}"
                        f" SSIM={np.nanmean([r['ssim'] for r in records]):.4f}"
                        f" LPIPS={np.nanmean([r['lpips'] for r in records]):.4f}"
                        f" dE={np.nanmean([r['ciede2000'] for r in records]):.2f}"
                    )
                msg += f" FADE={np.nanmean([r['fade'] for r in records]):.3f}"
                if run_nr:
                    msg += (
                        f" NIQE={np.nanmean([r['niqe'] for r in records]):.3f}"
                        f" MUSIQ={np.nanmean([r['musiq'] for r in records]):.2f}"
                        f" CLIPIQA={np.nanmean([r['clipiqa'] for r in records]):.4f}"
                    )
                msg += (
                    f" dL1={np.nanmean([r['dL1_vs_hazy'] for r in records]):.4f}"
                    f" sHF={np.nanmean([r['smooth_hf'] for r in records]):.2f}"
                )
            print(msg, flush=True)

    _flush(True)
    records.sort(key=lambda r: r["name"])
    meta_cols = ["name", "split_part", "source", "regime", "mtf_mode", "airlight_mode", "gamma_bucket", "is_identity", "h", "w"]
    numeric_keys = []
    for r in records:
        for k in r:
            if k not in meta_cols and k not in numeric_keys:
                numeric_keys.append(k)

    tmp_csv = str(cpath) + ".tmp"
    with open(tmp_csv, "w", newline="", encoding="utf-8") as fp:
        wtr = csv.DictWriter(fp, fieldnames=meta_cols + numeric_keys)
        wtr.writeheader()
        for r in records:
            wtr.writerow({k: (round(v, 5) if isinstance(v, float) and np.isfinite(v) else v) for k, v in r.items()})
    os.replace(tmp_csv, str(cpath))

    summary = {
        "arm_id": arm_id,
        "label": DEFAULT_ARMS[arm_id]["label"],
        "ckpt": DEFAULT_ARMS[arm_id]["ckpt"],
        "param_key": DEFAULT_ARMS[arm_id]["param_key"],
        "split_id": split_id,
        "paired": paired,
        "status": "DONE",
        "n_eval": len(records),
        "elapsed_sec": round(time.time() - t0, 2),
        "overall": _aggregate_group(records, numeric_keys),
        "groups": {},
    }
    group_cols = (
        ("regime", "mtf_mode", "airlight_mode", "gamma_bucket", "is_identity", "source")
        if paired
        else (("split_part", "source") if split_id == "mhv2_real_all" else ())
    )
    for gc in group_cols:
        buckets = defaultdict(list)
        for r in records:
            buckets[str(r[gc])].append(r)
        summary["groups"][gc] = {
            gv: _aggregate_group(grecs, numeric_keys)
            for gv, grecs in sorted(buckets.items())
        }

    tmp_j = str(jpath) + ".tmp"
    with open(tmp_j, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    os.replace(tmp_j, str(jpath))
    print(f"[DONE] {arm_id} | {split_id} -> {jpath.name} ({summary['elapsed_sec']:.1f}s)", flush=True)


def print_summary(out_root: Path):
    jdir = out_root / "metrics_json"
    data = {}
    for p in sorted(jdir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        data[(d["arm_id"], d["split_id"])] = d

    arm_order = [a for a in ("hazy", "015e", "019b", "probe_020a", "probe_020a_raw") if any(k[0] == a for k in data)]
    for sp in ("mhv2_syn_val", "mhv2_syn_test"):
        if not any((a, sp) in data for a in arm_order):
            continue
        print(f"\n=== {sp} (Overall) ===")
        print("| Arm | N | PSNR↑ | SSIM↑ | LPIPS↓ | dE2000↓ | FADE↓ | dL1 | dcp_drop | dY | sky_dBR | dark% | sHF |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for a in arm_order:
            d = data.get((a, sp))
            if not d:
                continue
            m = d["overall"]["means"]
            print(
                f"| {a} | {d['n_eval']} | {m.get('psnr',0):.2f} | {m.get('ssim',0):.4f} | "
                f"{m.get('lpips',0):.4f} | {m.get('ciede2000',0):.2f} | {m.get('fade',0):.3f} | "
                f"{m.get('dL1_vs_hazy',0):.4f} | {m.get('dcp_drop',0):.4f} | {m.get('dY_mean',0):+.4f} | "
                f"{m.get('sky_b_minus_r_delta',0):+.4f} | {m.get('dark_clip_pct',0):.2f} | {m.get('smooth_hf',0):.2f} |"
            )
        for gc, order in [
            ("regime", ["near_clear_guard", "light_mist", "moderate_seafog", "dense_seafog", "heavy_whiteout"]),
            ("mtf_mode", ["none", "one_scale_mild", "two_scale"]),
            ("airlight_mode", ["real_manifold", "neutral", "dark_harbor", "none"]),
            ("gamma_bucket", ["gamma_1.0", "pre_gamma"]),
            ("is_identity", ["1", "0"]),
        ]:
            print(f"\n--- {sp} by {gc} (PSNR / SSIM / LPIPS) ---")
            hdr = "| Arm | " + " | ".join(order) + " |"
            print(hdr)
            print("|---|" + "---:|" * len(order))
            for a in arm_order:
                d = data.get((a, sp))
                if not d:
                    continue
                g = d.get("groups", {}).get(gc, {})
                cells = []
                for k in order:
                    if k in g:
                        gm = g[k]["means"]
                        cells.append(f"{gm.get('psnr',0):.2f}/{gm.get('ssim',0):.3f}/{gm.get('lpips',0):.3f} (n={g[k]['n']})")
                    else:
                        cells.append("—")
                print(f"| {a} | " + " | ".join(cells) + " |")

    for sp in ("mhv2_real_all", "owh_real_test"):
        if not any((a, sp) in data for a in arm_order):
            continue
        print(f"\n=== {sp} (Overall) ===")
        print("| Arm | N | FADE↓ | NIQE↓ | BRISQUE↓ | MUSIQ↑ | MANIQA↑ | CLIPIQA↑ | dL1 | dcp_drop | dY | sky_dBR | dark% | sHF |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for a in arm_order:
            d = data.get((a, sp))
            if not d:
                continue
            m = d["overall"]["means"]
            print(
                f"| {a} | {d['n_eval']} | {m.get('fade',0):.3f} | {m.get('niqe',0):.3f} | "
                f"{m.get('brisque',0):.2f} | {m.get('musiq',0):.2f} | {m.get('maniqa',0):.4f} | "
                f"{m.get('clipiqa',0):.4f} | {m.get('dL1_vs_hazy',0):.4f} | {m.get('dcp_drop',0):.4f} | "
                f"{m.get('dY_mean',0):+.4f} | {m.get('sky_b_minus_r_delta',0):+.4f} | "
                f"{m.get('dark_clip_pct',0):.2f} | {m.get('smooth_hf',0):.2f} |"
            )
        if sp == "mhv2_real_all":
            for gc in ("split_part", "source"):
                keys = sorted({k for a in arm_order if (a, sp) in data for k in data[(a, sp)].get("groups", {}).get(gc, {})})
                print(f"\n--- {sp} by {gc} (FADE / MUSIQ / CLIPIQA / dL1 / sky_dBR) ---")
                for k in keys:
                    row = [f"**{k}**"]
                    for a in arm_order:
                        g = data.get((a, sp), {}).get("groups", {}).get(gc, {}).get(k)
                        if g:
                            gm = g["means"]
                            row.append(
                                f"{a}(n={g['n']}): {gm.get('fade',0):.3f}/{gm.get('musiq',0):.1f}/"
                                f"{gm.get('clipiqa',0):.3f}/{gm.get('dL1_vs_hazy',0):.3f}/{gm.get('sky_b_minus_r_delta',0):+.3f}"
                            )
                    print(" | ".join(row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["hazy", "015e", "019b", "probe_020a"])
    ap.add_argument("--splits", nargs="+", default=["mhv2_syn_val", "mhv2_syn_test", "mhv2_real_all", "owh_real_test"])
    ap.add_argument("--out-root", default="research/020_maritime_haze_v2/eval_probe")
    ap.add_argument("--cpu-workers", type=int, default=6)
    ap.add_argument("--paired-nr", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    out_root = REPO_ROOT / args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        print_summary(out_root)
        return

    import lpips
    import pyiqa

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    need_nr = args.paired_nr or any(s in ("mhv2_real_all", "owh_real_test") for s in args.splits)
    need_lpips = any(s in ("mhv2_syn_val", "mhv2_syn_test") for s in args.splits)

    t_init = time.time()
    nr_models = {}
    if need_nr:
        for mk in ("niqe", "brisque", "musiq", "maniqa", "clipiqa"):
            nr_models[mk] = pyiqa.create_metric(mk, device=device)
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval() if need_lpips else None
    print(f"[INIT] GPU metric nets ready in {time.time() - t_init:.1f}s", flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_workers, initializer=_init_cpu_worker) as pool:
        for arm_id in args.arms:
            net = load_net(DEFAULT_ARMS[arm_id], device)
            for sp in args.splits:
                eval_job(
                    arm_id, sp, out_root, device, net, nr_models, lpips_fn, pool,
                    paired_nr=args.paired_nr, overwrite=args.overwrite, limit=args.limit,
                )
            del net
            torch.cuda.empty_cache()

    print_summary(out_root)


if __name__ == "__main__":
    main()
