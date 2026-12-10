#!/usr/bin/env python3
"""Evaluate 021 PV-LoRA checkpoints on OWH/real-test (N=500) with full results saving.

Strictly reuses `eval_020a_probe.py` inference, NR-IQA cap, pyfade, and physical stats
(bit-for-bit aligned with DehazeBench strict-RGB protocol), adds `@640w` NIQE/BRISQUE
matching `017`, exports full-resolution lossless PNGs under `results/<exp_name>/visualization/`,
and generates visual audit plates + consolidated DehazeBench comparison table.

Leaves `eval_wave1/` (validation-only) and `mhv2_real_test` untouched.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import concurrent.futures
import copy
import csv
import datetime
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

REPO_ROOT = Path("/home/xieyuhang/Learn/BasicSR")
DEHAZEBENCH_ROOT = Path("/home/xieyuhang/Learn/DehazeBench")
TOOL_020 = REPO_ROOT / "research/020_maritime_haze_v2/tools"
TOOL_021 = REPO_ROOT / "research/021_maritime_lora_mhv2/tools"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(TOOL_020))
sys.path.insert(0, str(TOOL_021))

from basicsr.archs import build_network  # noqa: E402
import eval_020a_probe as ep  # noqa: E402
from make_020a_plates import _crop_native, _make_grid, _read_csv_map  # noqa: E402

PROBE_020_ROOT = REPO_ROOT / "research/020_maritime_haze_v2/eval_probe"
EVAL_100K_ROOT = REPO_ROOT / "research/020_maritime_haze_v2/eval_100k"
DEFAULT_OUT_ROOT = REPO_ROOT / "research/021_maritime_lora_mhv2/eval_owh_realtest"
RESULTS_BASE = REPO_ROOT / "results"

EXP_021A = "probe_021a_PVLoRA_Balanced_020a_MHv2_2400_B4G1"
EXP_021B = "probe_021b_PVLoRA_Strong_020a_MHv2_2400_B4G1"
CFG_021A = "research/021_maritime_lora_mhv2/configs/probe_021a_PVLoRA_Balanced_020a_MHv2_2400_B4G1.yml"
CFG_021B = "research/021_maritime_lora_mhv2/configs/probe_021b_PVLoRA_Strong_020a_MHv2_2400_B4G1.yml"

ARM_SPECS = {
    "probe_021a": {
        "label": "probe_021a (Balanced PV-LoRA, syn=1.0, 2.4k EMA)",
        "short": "021a(2.4k)",
        "exp_name": EXP_021A,
        "vis_subdir": "owh_real_test",
        "cfg": CFG_021A,
        "ckpt": f"experiments/probes/{EXP_021A}/models/net_g_latest.pth",
        "param_key": "params_ema",
    },
    "probe_021b": {
        "label": "probe_021b (Strong PV-LoRA, syn=0.35, 2.4k EMA)",
        "short": "021b(2.4k)",
        "exp_name": EXP_021B,
        "vis_subdir": "owh_real_test",
        "cfg": CFG_021B,
        "ckpt": f"experiments/probes/{EXP_021B}/models/net_g_latest.pth",
        "param_key": "params_ema",
    },
    "probe_021a_600": {
        "label": "probe_021a @ 600 EMA (snapshot)",
        "short": "021a(600)",
        "exp_name": EXP_021A,
        "vis_subdir": "owh_real_test_iter600",
        "cfg": CFG_021A,
        "ckpt": "research/021_maritime_lora_mhv2/eval_wave1/ckpt_snapshots/probe_021a_600.pth",
        "param_key": "params_ema",
    },
    "probe_021b_600": {
        "label": "probe_021b @ 600 EMA (val-peak snapshot)",
        "short": "021b(600)",
        "exp_name": EXP_021B,
        "vis_subdir": "owh_real_test_iter600",
        "cfg": CFG_021B,
        "ckpt": "research/021_maritime_lora_mhv2/eval_wave1/ckpt_snapshots/probe_021b_600.pth",
        "param_key": "params_ema",
    },
}

PLATE_SCENES = [
    "396.jpeg",
    "187.jpeg",
    "419.jpeg",
    "195.jpeg",
    "387.jpeg",
    "446.jpeg",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cpu_worker_job(args_tuple):
    from pyfade import fade_array

    pred_rgb, eval_nr_rgb, hazy_rgb, out_png_str, overwrite_png = args_tuple
    if out_png_str:
        out_p = Path(out_png_str)
        if overwrite_png or not (out_p.is_file() and out_p.stat().st_size > 0):
            out_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = out_p.with_name(out_p.stem + ".tmp.png")
            ok = cv2.imwrite(
                str(tmp_p),
                cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_PNG_COMPRESSION, 3],
            )
            if not ok:
                raise RuntimeError(f"Failed writing {tmp_p}")
            os.replace(tmp_p, out_p)

    out = {}
    try:
        out["fade"] = float(fade_array(np.ascontiguousarray(eval_nr_rgb)))
    except Exception:
        out["fade"] = float("nan")
    try:
        out.update(ep._compute_physical_stats(pred_rgb, hazy_rgb))
    except Exception:
        pass
    return out


def load_lora_net(arm_id: str, device: torch.device) -> torch.nn.Module:
    spec = ARM_SPECS[arm_id]
    cfg = yaml.safe_load((REPO_ROOT / spec["cfg"]).read_text(encoding="utf-8"))
    net_opt = copy.deepcopy(cfg["network_g"])
    net_opt["backbone_opt"]["activation_checkpointing"] = None
    net = build_network(net_opt).to(device).eval()

    ckpt_p = REPO_ROOT / spec["ckpt"]
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Missing ckpt for {arm_id}: {ckpt_p}")
    obj = torch.load(str(ckpt_p), map_location="cpu")
    key = spec["param_key"]
    sd = obj[key] if (key and isinstance(obj, dict) and key in obj) else obj
    _, unexpected = net.load_state_dict(sd, strict=False)
    assert len(unexpected) == 0, f"Unexpected keys for {arm_id}: {unexpected[:5]}"
    net_keys = set(net.state_dict().keys())
    matched = sum(1 for k in sd if k in net_keys)
    assert matched == len(sd) and matched > 0, f"Matched {matched}/{len(sd)} for {arm_id}"
    print(f"[LOAD] {arm_id}: loaded {matched} LoRA tensors from {ckpt_p} (key={key})", flush=True)
    return net


def _mirror_arm_to_results(arm_id: str, jpath: Path, cpath: Path) -> None:
    spec = ARM_SPECS[arm_id]
    rroot = RESULTS_BASE / spec["exp_name"]
    (rroot / "metrics_json").mkdir(parents=True, exist_ok=True)
    (rroot / "metrics_csv").mkdir(parents=True, exist_ok=True)
    shutil.copy2(jpath, rroot / "metrics_json" / jpath.name)
    shutil.copy2(cpath, rroot / "metrics_csv" / cpath.name)


def eval_owh_arm(
    arm_id: str,
    out_root: Path,
    device: torch.device,
    nr_models: dict,
    cpu_pool: concurrent.futures.ProcessPoolExecutor,
    save_vis: bool = True,
    overwrite: bool = False,
    limit: int = 0,
) -> dict:
    spec = ARM_SPECS[arm_id]
    split_id = "owh_real_test"
    _, items = ep.list_split_items(split_id)
    if limit > 0:
        items = items[:limit]

    vis_dir = RESULTS_BASE / spec["exp_name"] / "visualization" / spec["vis_subdir"]
    if save_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    jpath = out_root / "metrics_json" / f"{arm_id}__{split_id}.json"
    cpath = out_root / "metrics_csv" / f"{arm_id}__{split_id}.csv"
    jpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.parent.mkdir(parents=True, exist_ok=True)

    existing_vis = len(list(vis_dir.glob("*.png"))) if (save_vis and vis_dir.is_dir()) else 0
    if not overwrite and jpath.is_file() and cpath.is_file() and (not save_vis or existing_vis == len(items)):
        prev = json.loads(jpath.read_text(encoding="utf-8"))
        if prev.get("status") == "DONE" and prev.get("n_eval") == len(items):
            print(f"[SKIP] {arm_id} | {split_id} ({len(items)}, vis={existing_vis}) already DONE", flush=True)
            _mirror_arm_to_results(arm_id, jpath, cpath)
            return prev

    net = load_lora_net(arm_id, device)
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
        pred_rgb = ep.infer_image(net, hazy_rgb, device)

        h, w = pred_rgb.shape[:2]
        eval_nr_rgb = ep._cap_for_nr(pred_rgb)
        rgb640 = cv2.resize(
            pred_rgb,
            (640, max(64, int(round(640.0 * h / float(w))))),
            interpolation=cv2.INTER_AREA,
        )

        gpu_scores = {}
        with torch.inference_mode():
            t_nr = (
                torch.from_numpy(np.ascontiguousarray(eval_nr_rgb))
                .permute(2, 0, 1)
                .float()
                .div_(255.0)
                .unsqueeze(0)
                .to(device, non_blocking=True)
            )
            t_640 = (
                torch.from_numpy(np.ascontiguousarray(rgb640))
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
                try:
                    v640 = float(nr_models[mk](t_640).item())
                    gpu_scores[f"{mk}_640w"] = v640 if np.isfinite(v640) else float("nan")
                except Exception:
                    gpu_scores[f"{mk}_640w"] = float("nan")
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
        out_png_str = str((vis_dir / it["name"]).with_suffix(".png")) if save_vis else ""
        fut = cpu_pool.submit(_cpu_worker_job, (pred_rgb, eval_nr_rgb, hazy_rgb, out_png_str, overwrite))
        pending.append((rec, fut))
        if len(pending) >= 18:
            r0, f0 = pending.pop(0)
            r0.update(f0.result())
            records.append(r0)
            _flush(False)

        if idx % 100 == 0 or idx == len(items):
            _flush(idx == len(items))
            dt = time.time() - t0
            rate = idx / max(dt, 1e-6)
            if records:
                print(
                    f"[{arm_id} | {split_id}] {idx}/{len(items)} ({rate:.2f} img/s) "
                    f"FADE={np.nanmean([r['fade'] for r in records]):.3f} "
                    f"NIQE={np.nanmean([r['niqe'] for r in records]):.3f} "
                    f"BRISQ={np.nanmean([r['brisque'] for r in records]):.2f} "
                    f"(@640w={np.nanmean([r['brisque_640w'] for r in records]):.2f}) "
                    f"MUSIQ={np.nanmean([r['musiq'] for r in records]):.2f} "
                    f"CLIPIQA={np.nanmean([r['clipiqa'] for r in records]):.4f} "
                    f"dL1={np.nanmean([r['dL1_vs_hazy'] for r in records]):.4f} "
                    f"sHF={np.nanmean([r['smooth_hf'] for r in records]):.2f}",
                    flush=True,
                )

    _flush(True)
    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()

    records.sort(key=lambda r: r["name"])
    meta_cols = [
        "name", "split_part", "source", "regime", "mtf_mode",
        "airlight_mode", "gamma_bucket", "is_identity", "h", "w",
    ]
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

    ckpt_abs = REPO_ROOT / spec["ckpt"]
    vis_count = len(list(vis_dir.glob("*.png"))) if save_vis else 0
    summary = {
        "arm_id": arm_id,
        "label": spec["label"],
        "exp_name": spec["exp_name"],
        "ckpt": spec["ckpt"],
        "ckpt_sha256": _sha256(ckpt_abs),
        "param_key": spec["param_key"],
        "split_id": split_id,
        "paired": False,
        "status": "DONE",
        "n_eval": len(records),
        "vis_dir": str(vis_dir) if save_vis else None,
        "vis_png_count": vis_count,
        "elapsed_sec": round(time.time() - t0, 2),
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "overall": ep._aggregate_group(records, numeric_keys),
        "groups": {},
    }
    tmp_json = str(jpath) + ".tmp"
    Path(tmp_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_json, str(jpath))
    _mirror_arm_to_results(arm_id, jpath, cpath)
    print(f"[DONE] {arm_id} -> {jpath.name} (vis={vis_count} PNGs @ {vis_dir}, {summary['elapsed_sec']:.1f}s)", flush=True)
    return summary


def make_plates(out_root: Path, eval_arms: list[str], device: torch.device) -> list[str]:
    pdir = out_root / "plates"
    pdir.mkdir(parents=True, exist_ok=True)
    owh_dir = REPO_ROOT / "datasets/OWH/real-test"
    vis_020a_100k = RESULTS_BASE / "020a_MaritimeSFNetV2_M6online_CR_MHv2_100k_B8G2/visualization/owh_real_test"

    cols_order = ["hazy", "probe_020a", "020a_100k"] + eval_arms
    lbl_map = {
        "hazy": "Hazy",
        "probe_020a": "020a(5k)",
        "020a_100k": "020a(100k)",
        **{a: ARM_SPECS[a]["short"] for a in eval_arms},
    }

    csv_candidates = {
        "hazy": PROBE_020_ROOT / "metrics_csv/hazy__owh_real_test.csv",
        "probe_020a": PROBE_020_ROOT / "metrics_csv/probe_020a__owh_real_test.csv",
        "020a_100k": EVAL_100K_ROOT / "metrics_csv/020a_100k__owh_real_test.csv",
        **{a: out_root / f"metrics_csv/{a}__owh_real_test.csv" for a in eval_arms},
    }
    csv_maps = {k: (_read_csv_map(cp) if cp.is_file() else {}) for k, cp in csv_candidates.items()}

    net_5k = ep.load_net(ep.DEFAULT_ARMS["probe_020a"], device)
    net_cache = {}

    def _get_pred(arm: str, scene_name: str, hazy_rgb: np.ndarray) -> np.ndarray:
        if arm == "hazy":
            return hazy_rgb
        if arm == "probe_020a":
            return ep.infer_image(net_5k, hazy_rgb, device)
        if arm == "020a_100k":
            p = (vis_020a_100k / scene_name).with_suffix(".png")
            if p.is_file():
                return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if arm in ARM_SPECS:
            sp = ARM_SPECS[arm]
            p = (RESULTS_BASE / sp["exp_name"] / "visualization" / sp["vis_subdir"] / scene_name).with_suffix(".png")
            if p.is_file():
                return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            if arm not in net_cache:
                net_cache[arm] = load_lora_net(arm, device)
            return ep.infer_image(net_cache[arm], hazy_rgb, device)
        raise RuntimeError(f"Cannot get pred for {arm} {scene_name}")

    rows = []
    zooms = []
    zoom_coords = {
        "396.jpeg": (0.52, 0.56),
        "187.jpeg": (0.50, 0.45),
        "446.jpeg": (0.48, 0.56),
        "387.jpeg": (0.45, 0.45),
    }
    for sname in PLATE_SCENES:
        fp = owh_dir / sname
        if not fp.is_file():
            continue
        hazy_rgb = cv2.cvtColor(cv2.imread(str(fp), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h, w = hazy_rgb.shape[:2]
        cols = []
        preds = {}
        for a in cols_order:
            pred = _get_pred(a, sname, hazy_rgb)
            preds[a] = pred
            rm = csv_maps.get(a, {}).get(sname, {})
            f_v = float(rm.get("fade", 0) or 0)
            n_v = float(rm.get("niqe", 0) or 0)
            b_v = float(rm.get("brisque", 0) or 0)
            m_v = float(rm.get("musiq", 0) or 0)
            lbl = f"{lbl_map[a]} | F={f_v:.2f} N={n_v:.2f} B={b_v:.1f} M={m_v:.1f}"
            cols.append((lbl, pred))
        rows.append((f"OWH/real-test/{sname} ({w}x{h})", cols))
        if sname in zoom_coords:
            cy, cx = zoom_coords[sname]
            zooms.append((
                f"1:1 NATIVE | OWH/real-test/{sname}",
                [(f"{lbl_map[a]} 1:1", _crop_native(preds[a], cy, cx, 320)) for a in cols_order],
            ))

    del net_5k
    net_cache.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    title_str = " | ".join(lbl_map[a] for a in cols_order)
    p1 = pdir / "P01_owh_real_test_global.jpg"
    p2 = pdir / "P02_owh_real_test_1to1_zoom.png"
    _make_grid(rows, p1, cell_w=360, cell_h=235, title=f"OWH/real-test (N=500): {title_str}")
    _make_grid(zooms, p2, cell_w=300, cell_h=300, title=f"OWH/real-test 1:1 Native Zoom: {title_str}")
    print(f"[PLATES] Saved {p1.name}, {p2.name} -> {pdir}", flush=True)
    return [p1.name, p2.name]


def _fmt(m: dict, k: str, fmt: str) -> str:
    v = m.get(k)
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return format(float(v), fmt)


def build_summary_and_manifests(out_root: Path, eval_arms: list[str], plate_names: list[str]) -> None:
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [
        "# 021 PV-LoRA 在 `OWH/real-test (N=500)` 全量评测与 `DehazeBench` 对照",
        "",
        f"- 生成时间：`{now}`",
        "- 协议：`pyfade` + `pyiqa`（严格 RGB 口径，`>3MP` 缩至 `2.5MP`，与 `DehazeBench` 及 `020a` 完全一致）；另附 `017` 同口径 `@640w` NIQE/BRISQUE",
        "- 隔离说明：`eval_wave1/`（仅验证集）与 `mhv2_real_test (N=47)` 均未触碰",
        "",
        "## 1. 自研基线与 021 LoRA 对照（`OWH/real-test, N=500`）",
        "",
        "| Arm | FADE↓ | NIQE↓ | BRISQUE↓ | NIQE@640w↓ | BRISQ@640w↓ | MUSIQ↑ | MANIQA↑ | CLIPIQA↑ | dL1 | dcp_drop | dY | y_std | sat | sky_dBR | dark% | sHF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _row(label: str, m: dict) -> str:
        return (
            f"| {label} | {_fmt(m, 'fade', '.3f')} | {_fmt(m, 'niqe', '.3f')} | {_fmt(m, 'brisque', '.2f')} | "
            f"{_fmt(m, 'niqe_640w', '.3f')} | {_fmt(m, 'brisque_640w', '.2f')} | "
            f"{_fmt(m, 'musiq', '.2f')} | {_fmt(m, 'maniqa', '.4f')} | {_fmt(m, 'clipiqa', '.4f')} | "
            f"{_fmt(m, 'dL1_vs_hazy', '.4f')} | {_fmt(m, 'dcp_drop', '.4f')} | {_fmt(m, 'dY_mean', '+.4f')} | "
            f"{_fmt(m, 'y_std', '.4f')} | {_fmt(m, 'sat_mean', '.4f')} | {_fmt(m, 'sky_b_minus_r_delta', '+.4f')} | "
            f"{_fmt(m, 'dark_clip_pct', '.2f')} | {_fmt(m, 'smooth_hf', '.2f')} |"
        )

    refs = [
        ("hazy", PROBE_020_ROOT / "metrics_json/hazy__owh_real_test.json"),
        ("015e (OWH 100k)", PROBE_020_ROOT / "metrics_json/015e__owh_real_test.json"),
        ("019b (MH 100k)", PROBE_020_ROOT / "metrics_json/019b__owh_real_test.json"),
        ("probe_020a (MHv2 5k)", PROBE_020_ROOT / "metrics_json/probe_020a__owh_real_test.json"),
        ("020a_100k (MHv2 100k)", EVAL_100K_ROOT / "metrics_json/020a_100k__owh_real_test.json"),
    ]
    for lbl, jp in refs:
        if jp.is_file():
            d = json.loads(jp.read_text(encoding="utf-8"))
            lines.append(_row(lbl, d["overall"]["means"]))

    j017o = RESULTS_BASE / "017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_2400_B4G1_realtest/eval_summary.json"
    if j017o.is_file():
        s17 = json.loads(j017o.read_text(encoding="utf-8"))
        m17 = {
            "fade": s17.get("FADE"),
            "niqe": s17.get("NIQE"),
            "brisque": s17.get("BRISQUE"),
            "niqe_640w": s17.get("NIQE_640w"),
            "brisque_640w": s17.get("BRISQUE_640w"),
            "musiq": s17.get("MUSIQ"),
            "maniqa": s17.get("MANIQA"),
            "clipiqa": s17.get("CLIP_IQA"),
            "sat_mean": s17.get("sat_mean"),
            "dark_clip_pct": s17.get("dark_clip_pct"),
            "smooth_hf": s17.get("smooth_hf"),
        }
        lines.append(_row("017o (015e+LoRA 2.4k)", m17))

    arm_summaries = {}
    for a in eval_arms:
        jp = out_root / f"metrics_json/{a}__owh_real_test.json"
        if jp.is_file():
            d = json.loads(jp.read_text(encoding="utf-8"))
            arm_summaries[a] = d
            lines.append(_row(f"**{a}**", d["overall"]["means"]))

    lines += [
        "",
        "## 2. `DehazeBench` 公开模型同集对照（`OWH/real-test, N=500`）",
        "",
        "| Model | Cat. | FADE↓ | NIQE↓ | BRISQUE↓ | MUSIQ↑ | MANIQA↑ | CLIPIQA↑ | dL1 | dcp_drop | dY | y_std | sat | sky_dBR | dark% | sHF |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    db_dir = DEHAZEBENCH_ROOT / "outputs/zeroshot_benchmark/metrics_json"
    if db_dir.is_dir():
        for jp in sorted(db_dir.glob("*__OWH_real-test.json")):
            if jp.name.startswith("00_"):
                continue
            d = json.loads(jp.read_text(encoding="utf-8"))
            m = d["overall"]["means"]
            lines.append(
                f"| {d.get('short', d['arm_id'])} | {d.get('category', '—')} | "
                f"{_fmt(m, 'fade', '.3f')} | {_fmt(m, 'niqe', '.3f')} | {_fmt(m, 'brisque', '.2f')} | "
                f"{_fmt(m, 'musiq', '.2f')} | {_fmt(m, 'maniqa', '.4f')} | {_fmt(m, 'clipiqa', '.4f')} | "
                f"{_fmt(m, 'dL1_vs_hazy', '.4f')} | {_fmt(m, 'dcp_drop', '.4f')} | {_fmt(m, 'dY_mean', '+.4f')} | "
                f"{_fmt(m, 'y_std', '.4f')} | {_fmt(m, 'sat_mean', '.4f')} | {_fmt(m, 'sky_b_minus_r_delta', '+.4f')} | "
                f"{_fmt(m, 'dark_clip_pct', '.2f')} | {_fmt(m, 'smooth_hf', '.2f')} |"
            )

    lines += [
        "",
        "## 3. 结果产物路径",
        "",
    ]
    for a, d in arm_summaries.items():
        lines.append(
            f"- `{a}`: vis=`{d.get('vis_dir')}` (`{d.get('vis_png_count')}` PNGs), "
            f"ckpt=`{d.get('ckpt')}` (`sha256={d.get('ckpt_sha256', '')[:12]}`)"
        )
    md_text = "\n".join(lines) + "\n"
    (out_root / "summary_owh_real_test.md").write_text(md_text, encoding="utf-8")

    by_exp: dict[str, list[str]] = {}
    for a in eval_arms:
        if a in arm_summaries:
            by_exp.setdefault(ARM_SPECS[a]["exp_name"], []).append(a)
    for exp_name, alist in by_exp.items():
        rroot = RESULTS_BASE / exp_name
        rroot.mkdir(parents=True, exist_ok=True)
        (rroot / "summary_owh_real_test.md").write_text(md_text, encoding="utf-8")
        if plate_names:
            dst_p = rroot / "plates"
            dst_p.mkdir(parents=True, exist_ok=True)
            for pn in plate_names:
                src_p = out_root / "plates" / pn
                if src_p.is_file():
                    shutil.copy2(src_p, dst_p / pn)
        manifest = {
            "exp_name": exp_name,
            "generated_at": now,
            "split": "owh_real_test",
            "out_root": str(out_root),
            "results_root": str(rroot),
            "arms": {
                a: {
                    "ckpt": arm_summaries[a]["ckpt"],
                    "ckpt_sha256": arm_summaries[a]["ckpt_sha256"],
                    "param_key": arm_summaries[a]["param_key"],
                    "n_eval": arm_summaries[a]["n_eval"],
                    "vis_dir": arm_summaries[a]["vis_dir"],
                    "vis_png_count": arm_summaries[a]["vis_png_count"],
                    "means": arm_summaries[a]["overall"]["means"],
                }
                for a in alist
            },
            "plates": plate_names,
        }
        (rroot / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (rroot / "DONE.json").write_text(
            json.dumps({"status": "completed", "finished_at": now, "arms": alist}, indent=2) + "\n",
            encoding="utf-8",
        )

    (out_root / "DONE.json").write_text(
        json.dumps({"status": "completed", "finished_at": now, "arms": list(arm_summaries.keys())}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[SUMMARY] Wrote {out_root / 'summary_owh_real_test.md'} and mirrored to {list(by_exp.keys())}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["probe_021a", "probe_021b", "probe_021b_600"])
    ap.add_argument("--out-root", type=str, default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--cpu-workers", type=int, default=6)
    ap.add_argument("--no-save-vis", action="store_true", default=False)
    ap.add_argument("--overwrite", action="store_true", default=False)
    ap.add_argument("--skip-plates", action="store_true", default=False)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    import pyiqa
    t_init = time.time()
    nr_models = {mk: pyiqa.create_metric(mk, device=device) for mk in ("niqe", "brisque", "musiq", "maniqa", "clipiqa")}
    print(f"[INIT] pyiqa metrics ready in {time.time() - t_init:.1f}s on {device}", flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_workers, initializer=ep._init_cpu_worker) as pool:
        for arm_id in args.arms:
            eval_owh_arm(
                arm_id=arm_id,
                out_root=out_root,
                device=device,
                nr_models=nr_models,
                cpu_pool=pool,
                save_vis=not args.no_save_vis,
                overwrite=args.overwrite,
                limit=args.limit,
            )

    plate_names = []
    if not args.skip_plates and args.limit == 0:
        plate_names = make_plates(out_root, args.arms, device)
    build_summary_and_manifests(out_root, args.arms, plate_names)


if __name__ == "__main__":
    main()
