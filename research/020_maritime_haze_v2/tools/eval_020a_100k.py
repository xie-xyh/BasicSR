#!/usr/bin/env python3
"""Official Stage-1 020a (100k) full evaluation, validation-only checkpoint sweep,
full-resolution PNG export, and 5-arm visual comparison plate generator.

Strictly reuses `eval_020a_probe.py` metric functions and DehazeBench strict-RGB protocol.
Never modifies `eval_probe/` or the backup `020a ... copy/` directory.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import concurrent.futures
import csv
import datetime
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path("/home/xieyuhang/Learn/BasicSR")
TOOL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(TOOL_DIR))

import eval_020a_probe as ep  # noqa: E402
from make_020a_plates import _crop_native, _make_grid, _read_csv_map  # noqa: E402

EXP_NAME = "020a_MaritimeSFNetV2_M6online_CR_MHv2_100k_B8G2"
PROBE_ROOT = REPO_ROOT / "research/020_maritime_haze_v2/eval_probe"
DEFAULT_OUT_ROOT = REPO_ROOT / "research/020_maritime_haze_v2/eval_100k"
DEFAULT_RESULTS_ROOT = REPO_ROOT / "results" / EXP_NAME
BACKUP_MODELS_REL = f"experiments/{EXP_NAME} copy/models"
LATEST_CKPT_REL = f"experiments/{EXP_NAME}/models/net_g_latest.pth"

# Register 020a_100k (EMA + raw) and 10k..90k EMA backup checkpoints (read-only)
EXTRA_ARMS = {
    "020a_100k": {
        "label": "020a (MHv2 M6+CR 100k EMA)",
        "ckpt": LATEST_CKPT_REL,
        "param_key": "params_ema",
    },
    "020a_100k_raw": {
        "label": "020a (MHv2 M6+CR 100k params)",
        "ckpt": LATEST_CKPT_REL,
        "param_key": "params",
    },
}
for k_step in range(10, 100, 10):
    EXTRA_ARMS[f"020a_{k_step}k"] = {
        "label": f"020a (MHv2 M6+CR {k_step}k EMA)",
        "ckpt": f"{BACKUP_MODELS_REL}/net_g_{k_step}000.pth",
        "param_key": "params_ema",
    }

ep.DEFAULT_ARMS.update(EXTRA_ARMS)

_ORIG_LIST_SPLIT = ep.list_split_items


def _list_split_items_ext(split_id: str):
    if split_id in ("mhv2_real_val", "mhv2_real_test"):
        sp = "val" if split_id == "mhv2_real_val" else "test"
        lst = REPO_ROOT / f"datasets/MaritimeHazeV2/manifests/real_hazy_{sp}.txt"
        base = REPO_ROOT / "datasets/MaritimeHazeV2/real_hazy" / sp
        items = []
        with open(lst, encoding="utf-8") as f:
            for ln in f:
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
    return _ORIG_LIST_SPLIT(split_id)


ep.list_split_items = _list_split_items_ext


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_train_log_val_fast200() -> dict[int, dict[str, float]]:
    """Parse val-fast200 PSNR/SSIM by iteration from official 020a training log(s)."""
    exp_dir = REPO_ROOT / "experiments" / EXP_NAME
    logs = sorted(exp_dir.glob("train_*.log"))
    out: dict[int, dict[str, float]] = {}
    cur_iter = 0
    for lf in logs:
        txt = lf.read_text(encoding="utf-8", errors="ignore")
        lines = txt.splitlines()
        for i, ln in enumerate(lines):
            mi = re.search(r"iter:\s*([\d,]+),", ln)
            if mi:
                cur_iter = int(mi.group(1).replace(",", ""))
            if "Validation MaritimeHazeV2-val-fast200" in ln:
                block = "\n".join(lines[i : i + 5])
                mp = re.search(r"#\s*psnr:\s*([\d.]+)", block)
                ms = re.search(r"#\s*ssim:\s*([\d.]+)", block)
                if mp and ms and cur_iter > 0:
                    step_key = 100000 if cur_iter > 100000 else cur_iter
                    out[step_key] = {"psnr": float(mp.group(1)), "ssim": float(ms.group(1))}
    return out


def _load_all_metrics_json(out_root: Path) -> dict[tuple[str, str], dict]:
    data: dict[tuple[str, str], dict] = {}
    p_jdir = PROBE_ROOT / "metrics_json"
    if p_jdir.is_dir():
        for p in sorted(p_jdir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            data[(d["arm_id"], d["split_id"])] = d
    jdir = out_root / "metrics_json"
    if jdir.is_dir():
        for p in sorted(jdir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            data[(d["arm_id"], d["split_id"])] = d
    return data


def _find_csv(out_root: Path, arm: str, split_id: str) -> Path:
    p1 = out_root / "metrics_csv" / f"{arm}__{split_id}.csv"
    if p1.is_file():
        return p1
    return PROBE_ROOT / "metrics_csv" / f"{arm}__{split_id}.csv"


def build_summary_tables(out_root: Path, results_root: Path) -> None:
    data = _load_all_metrics_json(out_root)
    arm_order = [
        a for a in ("hazy", "015e", "019b", "probe_020a", "probe_020a_raw", "020a_100k", "020a_100k_raw")
        if any(k[0] == a for k in data)
    ]

    lines: list[str] = []
    lines.append("# 020a 正式 Stage-1 (`100k`) 全量对照评估汇总\n")
    lines.append(f"- 生成时间：`{datetime.datetime.now().astimezone().isoformat(timespec='seconds')}`")
    lines.append(f"- 正式权重：`{LATEST_CKPT_REL}`")
    lines.append("- 对照基线：`hazy / 015e / 019b / probe_020a (5k)` 复用 `eval_probe/metrics_json/`（严格一致 RGB 口径）\n")

    for sp in ("mhv2_syn_val", "mhv2_syn_test"):
        if not any((a, sp) in data for a in arm_order):
            continue
        lines.append(f"\n## {sp} (Overall)")
        lines.append("| Arm | N | PSNR↑ | SSIM↑ | LPIPS↓ | dE2000↓ | FADE↓ | dL1 | dcp_drop | dY | sky_dBR | dark% | sHF |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for a in arm_order:
            d = data.get((a, sp))
            if not d:
                continue
            m = d["overall"]["means"]
            lines.append(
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
            lines.append(f"\n### {sp} by `{gc}` (PSNR / SSIM / LPIPS)")
            lines.append("| Arm | " + " | ".join(order) + " |")
            lines.append("|---|" + "---:|" * len(order))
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
                lines.append(f"| {a} | " + " | ".join(cells) + " |")

    for sp in ("mhv2_real_all", "owh_real_test"):
        if not any((a, sp) in data for a in arm_order):
            continue
        lines.append(f"\n## {sp} (Overall)")
        lines.append("| Arm | N | FADE↓ | NIQE↓ | BRISQUE↓ | MUSIQ↑ | MANIQA↑ | CLIPIQA↑ | dL1 | dcp_drop | dY | sky_dBR | dark% | sHF |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for a in arm_order:
            d = data.get((a, sp))
            if not d:
                continue
            m = d["overall"]["means"]
            lines.append(
                f"| {a} | {d['n_eval']} | {m.get('fade',0):.3f} | {m.get('niqe',0):.3f} | "
                f"{m.get('brisque',0):.2f} | {m.get('musiq',0):.2f} | {m.get('maniqa',0):.4f} | "
                f"{m.get('clipiqa',0):.4f} | {m.get('dL1_vs_hazy',0):.4f} | {m.get('dcp_drop',0):.4f} | "
                f"{m.get('dY_mean',0):+.4f} | {m.get('sky_b_minus_r_delta',0):+.4f} | "
                f"{m.get('dark_clip_pct',0):.2f} | {m.get('smooth_hf',0):.2f} |"
            )
        if sp == "mhv2_real_all":
            for gc in ("split_part", "source"):
                keys = sorted({k for a in arm_order if (a, sp) in data for k in data[(a, sp)].get("groups", {}).get(gc, {})})
                lines.append(f"\n### {sp} by `{gc}` (FADE / MUSIQ / CLIPIQA / dL1 / sky_dBR)")
                lines.append("| Group | " + " | ".join(arm_order) + " |")
                lines.append("|---|" + "---:|" * len(arm_order))
                for k in keys:
                    cells = []
                    for a in arm_order:
                        g = data.get((a, sp), {}).get("groups", {}).get(gc, {}).get(k)
                        if g:
                            gm = g["means"]
                            cells.append(
                                f"{gm.get('fade',0):.3f}/{gm.get('musiq',0):.1f}/"
                                f"{gm.get('clipiqa',0):.3f}/{gm.get('dL1_vs_hazy',0):.3f}/{gm.get('sky_b_minus_r_delta',0):+.3f} (n={g['n']})"
                            )
                        else:
                            cells.append("—")
                    lines.append(f"| **{k}** | " + " | ".join(cells) + " |")

    summary_md = "\n".join(lines) + "\n"
    (out_root / "summary_tables.md").write_text(summary_md, encoding="utf-8")

    # Build validation-only Stage-1 checkpoint sweep table (NO test leakage!)
    fast200 = _parse_train_log_val_fast200()
    sweep_rows: list[dict] = []

    def _get_real_val_means(arm_id: str) -> dict | None:
        if (arm_id, "mhv2_real_val") in data:
            return data[(arm_id, "mhv2_real_val")]["overall"]["means"]
        d_all = data.get((arm_id, "mhv2_real_all"))
        if d_all:
            gv = d_all.get("groups", {}).get("split_part", {}).get("val")
            if gv:
                return gv["means"]
        return None

    sweep_specs = [
        ("hazy", 0, "input"),
        ("015e", 100000, "baseline"),
        ("019b", 100000, "baseline"),
        ("probe_020a", 5000, "020a_ema"),
    ] + [(f"020a_{k}k", k * 1000, "020a_ema") for k in range(10, 100, 10)] + [
        ("020a_100k", 100000, "020a_ema"),
        ("020a_100k_raw", 100000, "020a_raw"),
    ]
    for arm_id, step_num, kind in sweep_specs:
        rm = _get_real_val_means(arm_id)
        if rm is None:
            continue
        f2 = fast200.get(step_num, {}) if kind == "020a_ema" and arm_id.startswith("020a_") else {}
        sweep_rows.append({
            "arm_id": arm_id,
            "step": step_num,
            "syn_val_fast200_psnr": round(f2["psnr"], 4) if "psnr" in f2 else "",
            "syn_val_fast200_ssim": round(f2["ssim"], 4) if "ssim" in f2 else "",
            "fade": round(rm.get("fade", 0.0), 4),
            "niqe": round(rm.get("niqe", 0.0), 4),
            "brisque": round(rm.get("brisque", 0.0), 3),
            "musiq": round(rm.get("musiq", 0.0), 3),
            "maniqa": round(rm.get("maniqa", 0.0), 5),
            "clipiqa": round(rm.get("clipiqa", 0.0), 5),
            "dL1": round(rm.get("dL1_vs_hazy", 0.0), 5),
            "dcp_drop": round(rm.get("dcp_drop", 0.0), 5),
            "dY": round(rm.get("dY_mean", 0.0), 5),
            "sky_dBR": round(rm.get("sky_b_minus_r_delta", 0.0), 5),
            "dark_pct": round(rm.get("dark_clip_pct", 0.0), 3),
            "smooth_hf": round(rm.get("smooth_hf", 0.0), 3),
        })

    if sweep_rows:
        csv_p = out_root / "ckpt_sweep_val.csv"
        with open(csv_p, "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(sweep_rows[0].keys()))
            w.writeheader()
            w.writerows(sweep_rows)

        sw_md = [
            "# 020a Stage-1 Checkpoint 选模表（仅验证集，严禁使用 test 选模）\n",
            "- 真实海雾指标：`MaritimeHazeV2/real_hazy/val (N=47)`",
            "- 合成指标：`MaritimeHazeV2/synthetic/val-fast200 (N=200)`（来自官方 `020a` 训练日志）\n",
            "| Arm | Step | Syn PSNR↑ | Syn SSIM↑ | Real FADE↓ | NIQE↓ | BRISQUE↓ | MUSIQ↑ | MANIQA↑ | CLIPIQA↑ | dL1 | dY | sky_dBR | dark% | sHF |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in sweep_rows:
            sp_s = f"{r['syn_val_fast200_psnr']:.2f}" if r["syn_val_fast200_psnr"] != "" else "—"
            ss_s = f"{r['syn_val_fast200_ssim']:.4f}" if r["syn_val_fast200_ssim"] != "" else "—"
            sw_md.append(
                f"| {r['arm_id']} | {r['step']} | {sp_s} | {ss_s} | "
                f"{r['fade']:.3f} | {r['niqe']:.3f} | {r['brisque']:.2f} | {r['musiq']:.2f} | "
                f"{r['maniqa']:.4f} | {r['clipiqa']:.4f} | {r['dL1']:.4f} | {r['dY']:+.4f} | "
                f"{r['sky_dBR']:+.4f} | {r['dark_pct']:.2f} | {r['smooth_hf']:.2f} |"
            )
        (out_root / "ckpt_sweep_val.md").write_text("\n".join(sw_md) + "\n", encoding="utf-8")

    ckpt_p = REPO_ROOT / LATEST_CKPT_REL
    manifest = {
        "exp_name": EXP_NAME,
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "out_root": str(out_root),
        "results_root": str(results_root),
        "latest_ckpt": {
            "path": str(ckpt_p),
            "size_bytes": ckpt_p.stat().st_size if ckpt_p.is_file() else 0,
            "sha256": _sha256_file(ckpt_p) if ckpt_p.is_file() else "",
        },
        "metrics_json_count": len(list((out_root / "metrics_json").glob("*.json"))) if (out_root / "metrics_json").is_dir() else 0,
        "metrics_csv_count": len(list((out_root / "metrics_csv").glob("*.csv"))) if (out_root / "metrics_csv").is_dir() else 0,
        "plates": sorted(p.name for p in (out_root / "plates").glob("*")) if (out_root / "plates").is_dir() else [],
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    results_root.mkdir(parents=True, exist_ok=True)
    for fn in ("summary_tables.md", "ckpt_sweep_val.md", "ckpt_sweep_val.csv", "manifest.json"):
        src = out_root / fn
        if src.is_file():
            shutil.copy2(src, results_root / fn)
    print(f"[SUMMARY] Wrote tables & manifest -> {out_root} (mirrored to {results_root})", flush=True)


def export_full_vis(arm_id: str, vis_splits: list[str], vis_root: Path, device: torch.device) -> None:
    net = ep.load_net(ep.DEFAULT_ARMS[arm_id], device)
    assert net is not None
    for sp in vis_splits:
        _, items = ep.list_split_items(sp)
        dst_base = vis_root / sp
        dst_base.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        saved, skipped = 0, 0
        for idx, it in enumerate(items, 1):
            rel_name = it["name"]
            if sp in ("mhv2_real_val", "mhv2_real_test") and "/" in rel_name:
                rel_name = rel_name.split("/", 1)[1]
            out_p = (dst_base / rel_name).with_suffix(".png")
            if out_p.is_file() and out_p.stat().st_size > 0:
                skipped += 1
                continue
            out_p.parent.mkdir(parents=True, exist_ok=True)
            bgr = cv2.imread(it["lq_path"], cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pred_rgb = ep.infer_image(net, rgb, device)
            tmp_p = out_p.with_name(out_p.stem + ".tmp.png")
            cv2.imwrite(str(tmp_p), cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR))
            os.replace(tmp_p, out_p)
            saved += 1
            if saved % 100 == 0 or idx == len(items):
                print(f"[VIS] {arm_id} | {sp}: {idx}/{len(items)} (saved={saved}, skipped={skipped}, {time.time()-t0:.1f}s)", flush=True)
    del net
    torch.cuda.empty_cache()


def make_plates_100k(out_root: Path, results_root: Path, device: torch.device) -> None:
    pdir = out_root / "plates"
    pdir.mkdir(parents=True, exist_ok=True)
    arms = ["hazy", "015e", "019b", "probe_020a", "020a_100k"]
    short_lbl = {
        "hazy": "hazy",
        "015e": "015e(100k)",
        "019b": "019b(100k)",
        "probe_020a": "020a(5k)",
        "020a_100k": "020a(100k)",
    }
    nets = {a: ep.load_net(ep.DEFAULT_ARMS[a], device) for a in arms}

    def run_all(rgb):
        return {a: (rgb if nets[a] is None else ep.infer_image(nets[a], rgb, device)) for a in arms}

    m_real = {a: _read_csv_map(_find_csv(out_root, a, "mhv2_real_all")) for a in arms}
    real_candidates = sorted(m_real["hazy"].keys())
    val_test = [k for k in real_candidates if k.startswith(("val/", "test/"))]
    picked = []
    seen_src: dict[str, int] = {}
    for k in real_candidates:
        if "fog-51" in k or "fog-DSC_0793" in k:
            picked.append(k)
            seen_src[k.split("/")[1]] = seen_src.get(k.split("/")[1], 0) + 1
            break
    ranked = sorted(val_test, key=lambda k: float(m_real["hazy"][k].get("fade", 0) or 0), reverse=True)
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

    rows_real, zoom_real = [], []
    for k in picked[:6]:
        sp, rel = k.split("/", 1)
        fp = REPO_ROOT / "datasets/MaritimeHazeV2/real_hazy" / sp / rel
        hazy_rgb = cv2.cvtColor(cv2.imread(str(fp), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        preds = run_all(hazy_rgb)
        cols = []
        for a in arms:
            rm = m_real[a].get(k, {})
            lbl = f"{short_lbl[a]} | F={float(rm.get('fade',0) or 0):.2f} M={float(rm.get('musiq',0) or 0):.1f} sHF={float(rm.get('smooth_hf',0) or 0):.2f}"
            cols.append((lbl, preds[a]))
        h, w = hazy_rgb.shape[:2]
        rows_real.append((f"{k} ({w}x{h})", cols))
        if len(zoom_real) < 4:
            zcols = [(f"{short_lbl[a]} 1:1", _crop_native(preds[a], 0.42, 0.50, 320)) for a in arms]
            zoom_real.append((f"1:1 NATIVE | {k}", zcols))

    _make_grid(rows_real, pdir / "P01_mhv2_real_hazy_global.jpg", cell_w=400, cell_h=265,
               title="MaritimeHazeV2 real_hazy (Zero-Shot Stage-1): Hazy | 015e | 019b | 020a(5k) | 020a(100k EMA)")
    _make_grid(zoom_real, pdir / "P02_mhv2_real_hazy_1to1_zoom.png", cell_w=320, cell_h=320,
               title="MaritimeHazeV2 real_hazy — 1:1 Native-Pixel Audit Crops (sand-grain / halo / sky cast)")

    m_owh = {a: _read_csv_map(_find_csv(out_root, a, "owh_real_test")) for a in arms}
    owh_ranked = sorted(m_owh["hazy"].keys(), key=lambda k: float(m_owh["hazy"][k].get("fade", 0) or 0), reverse=True)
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
    rows_owh, zoom_owh = [], []
    for k in owh_picks[:6]:
        fp = REPO_ROOT / "datasets/OWH/real-test" / k
        hazy_rgb = cv2.cvtColor(cv2.imread(str(fp), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        preds = run_all(hazy_rgb)
        cols = []
        for a in arms:
            rm = m_owh[a].get(k, {})
            lbl = f"{short_lbl[a]} | F={float(rm.get('fade',0) or 0):.2f} M={float(rm.get('musiq',0) or 0):.1f} dBR={float(rm.get('sky_b_minus_r_delta',0) or 0):+.2f}"
            cols.append((lbl, preds[a]))
        h, w = hazy_rgb.shape[:2]
        rows_owh.append((f"OWH/real-test/{k} ({w}x{h})", cols))
        if len(zoom_owh) < 3:
            zcols = [(f"{short_lbl[a]} 1:1", _crop_native(preds[a], 0.40, 0.50, 320)) for a in arms]
            zoom_owh.append((f"1:1 NATIVE | OWH/real-test/{k}", zcols))

    _make_grid(rows_owh, pdir / "P03_owh_real_test_global.jpg", cell_w=400, cell_h=265,
               title="OWH/real-test (Zero-Shot): Hazy | 015e | 019b | 020a(5k) | 020a(100k EMA)")
    _make_grid(zoom_owh, pdir / "P04_owh_real_test_1to1_zoom.png", cell_w=320, cell_h=320,
               title="OWH/real-test — 1:1 Native-Pixel Audit Crops")

    m_syn = {a: _read_csv_map(_find_csv(out_root, a, "mhv2_syn_test")) for a in arms}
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
            lbl = f"{short_lbl[a]} | {float(rm.get('psnr',0) or 0):.2f}dB/{float(rm.get('ssim',0) or 0):.3f}"
            cols.append((lbl, preds[a]))
        cols.append(("GT (clear)", gt_rgb))
        meta = m_syn["hazy"][k]
        rows_syn.append((f"{meta['regime']} | mtf={meta['mtf_mode']} | A={meta['airlight_mode']} | {k[:55]}", cols))

    _make_grid(rows_syn, pdir / "P05_mhv2_syn_test_5tiers.jpg", cell_w=340, cell_h=225,
               title="MaritimeHazeV2 syn/test (5 Tiers): Hazy | 015e | 019b | 020a(5k) | 020a(100k EMA) | GT")

    dst_p = results_root / "plates"
    dst_p.mkdir(parents=True, exist_ok=True)
    for pf in pdir.glob("P0*"):
        shutil.copy2(pf, dst_p / pf.name)
    print(f"[PLATES] Generated 5 plates -> {pdir} (mirrored to {dst_p})", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Evaluate formal 020a (100k) + validation-only ckpt sweep")
    ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--splits", nargs="*", default=["mhv2_syn_val", "mhv2_syn_test", "mhv2_real_all", "owh_real_test"])
    ap.add_argument("--out-root", type=str, default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--results-root", type=str, default=str(DEFAULT_RESULTS_ROOT))
    ap.add_argument("--cpu-workers", type=int, default=8)
    ap.add_argument("--paired-nr", action="store_true", default=False)
    ap.add_argument("--overwrite", action="store_true", default=False)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--export-vis", action="store_true", default=False)
    ap.add_argument("--vis-arm", type=str, default="020a_100k")
    ap.add_argument("--vis-splits", nargs="+", default=["mhv2_real_val", "mhv2_real_test", "owh_real_test", "mhv2_syn_test"])
    ap.add_argument("--make-plates", action="store_true", default=False)
    ap.add_argument("--summarize", action="store_true", default=False)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    results_root = Path(args.results_root)
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.arms:
        import lpips
        import pyiqa

        need_nr = args.paired_nr or any(
            s in ("mhv2_real_all", "mhv2_real_val", "mhv2_real_test", "owh_real_test") for s in args.splits
        )
        need_lpips = any(s in ("mhv2_syn_val", "mhv2_syn_test") for s in args.splits)
        t_init = time.time()
        nr_models = {}
        if need_nr:
            for mk in ("niqe", "brisque", "musiq", "maniqa", "clipiqa"):
                nr_models[mk] = pyiqa.create_metric(mk, device=device)
        lpips_fn = lpips.LPIPS(net="vgg").to(device).eval() if need_lpips else None
        print(f"[INIT] GPU metric nets ready in {time.time() - t_init:.1f}s (device={device})", flush=True)

        with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_workers, initializer=ep._init_cpu_worker) as pool:
            for arm_id in args.arms:
                if arm_id not in ep.DEFAULT_ARMS:
                    raise ValueError(f"Unknown arm: {arm_id}")
                ckpt_rel = ep.DEFAULT_ARMS[arm_id]["ckpt"]
                if ckpt_rel and not (REPO_ROOT / ckpt_rel).is_file():
                    print(f"[WARN] Missing checkpoint for {arm_id}: {ckpt_rel}; skipping.", flush=True)
                    continue
                net = ep.load_net(ep.DEFAULT_ARMS[arm_id], device)
                for sp in args.splits:
                    ep.eval_job(
                        arm_id, sp, out_root, device, net, nr_models, lpips_fn, pool,
                        paired_nr=args.paired_nr, overwrite=args.overwrite, limit=args.limit,
                    )
                del net
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    if args.export_vis:
        export_full_vis(args.vis_arm, args.vis_splits, results_root / "visualization", device)

    if args.make_plates:
        make_plates_100k(out_root, results_root, device)

    if args.summarize:
        build_summary_tables(out_root, results_root)


if __name__ == "__main__":
    main()
