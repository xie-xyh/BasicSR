#!/usr/bin/env python3
"""Validation-only evaluator & visual audit plate generator for 021 PV-LoRA Wave-1 probes.

Strictly evaluates on validation splits (`mhv2_real_val` N=47, `mhv2_syn_val` N=584) so
`mhv2_real_test`, `mhv2_syn_test`, and `owh_real_test` remain completely untouched during
probe selection! Reuses `eval_020a_probe.py` metric functions verbatim.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import concurrent.futures
import copy
import datetime
import json
import sys
import time
from pathlib import Path

import cv2
import torch
import yaml

REPO_ROOT = Path("/home/xieyuhang/Learn/BasicSR")
TOOL_020 = REPO_ROOT / "research/020_maritime_haze_v2/tools"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(TOOL_020))

from basicsr.archs import build_network  # noqa: E402
import eval_020a_probe as ep  # noqa: E402
import eval_020a_100k as e100  # noqa: E402  # registers mhv2_real_val + 020a_100k
from make_020a_plates import _crop_native, _make_grid, _read_csv_map  # noqa: E402

EVAL_100K_ROOT = REPO_ROOT / "research/020_maritime_haze_v2/eval_100k"
PROBE_020_ROOT = REPO_ROOT / "research/020_maritime_haze_v2/eval_probe"
DEFAULT_OUT_ROOT = REPO_ROOT / "research/021_maritime_lora_mhv2/eval_wave1"

CFG_021A = "research/021_maritime_lora_mhv2/configs/probe_021a_PVLoRA_Balanced_020a_MHv2_2400_B4G1.yml"
CFG_021B = "research/021_maritime_lora_mhv2/configs/probe_021b_PVLoRA_Strong_020a_MHv2_2400_B4G1.yml"

LORA_ARMS = {
    "probe_021a": {
        "label": "probe_021a (Balanced PV-LoRA, syn=1.0, 2.4k EMA)",
        "cfg": CFG_021A,
        "ckpt": "experiments/probes/probe_021a_PVLoRA_Balanced_020a_MHv2_2400_B4G1/models/net_g_latest.pth",
        "param_key": "params_ema",
    },
    "probe_021b": {
        "label": "probe_021b (Strong PV-LoRA, syn=0.35, 2.4k EMA)",
        "cfg": CFG_021B,
        "ckpt": "experiments/probes/probe_021b_PVLoRA_Strong_020a_MHv2_2400_B4G1/models/net_g_latest.pth",
        "param_key": "params_ema",
    },
}
for tag, cfg_rel, exp_dir in [
    ("probe_021a", CFG_021A, "experiments/probes/probe_021a_PVLoRA_Balanced_020a_MHv2_2400_B4G1/models"),
    ("probe_021b", CFG_021B, "experiments/probes/probe_021b_PVLoRA_Strong_020a_MHv2_2400_B4G1/models"),
]:
    for step in (600, 1200, 1800, 2400):
        LORA_ARMS[f"{tag}_{step}"] = {
            "label": f"{tag} @ {step} EMA",
            "cfg": cfg_rel,
            "ckpt": f"{exp_dir}/net_g_{step}.pth",
            "param_key": "params_ema",
        }

ep.DEFAULT_ARMS.update(LORA_ARMS)


def load_arm_net(arm_id: str, device: torch.device):
    spec = ep.DEFAULT_ARMS[arm_id]
    if "cfg" not in spec:
        return ep.load_net(spec, device)
    cfg = yaml.safe_load((REPO_ROOT / spec["cfg"]).read_text(encoding="utf-8"))
    net_opt = copy.deepcopy(cfg["network_g"])
    net_opt["backbone_opt"]["activation_checkpointing"] = None
    net = build_network(net_opt).to(device).eval()
    ckpt_p = REPO_ROOT / spec["ckpt"]
    obj = torch.load(str(ckpt_p), map_location="cpu")
    key = spec["param_key"]
    sd = obj[key] if (key and isinstance(obj, dict) and key in obj) else obj
    missing, unexpected = net.load_state_dict(sd, strict=False)
    assert len(unexpected) == 0, f"Unexpected keys loading {arm_id}: {unexpected[:5]}"
    # Confirm every tensor in LoRA delta ckpt actually matched
    net_keys = set(net.state_dict().keys())
    matched = sum(1 for k in sd if k in net_keys)
    assert matched == len(sd) and matched > 0, f"Only {matched}/{len(sd)} LoRA keys matched for {arm_id}"
    print(f"[LOAD] {arm_id}: loaded {matched} LoRA tensors from {ckpt_p.name} (backbone={net_opt['backbone_ckpt']})", flush=True)
    return net


def _load_ref_json(out_root: Path) -> dict[tuple[str, str], dict]:
    data: dict[tuple[str, str], dict] = {}
    for base in (PROBE_020_ROOT, EVAL_100K_ROOT, out_root):
        jdir = base / "metrics_json"
        if jdir.is_dir():
            for p in sorted(jdir.glob("*.json")):
                d = json.loads(p.read_text(encoding="utf-8"))
                data[(d["arm_id"], d["split_id"])] = d
    return data


def _find_csv(out_root: Path, arm: str, split_id: str) -> Path:
    for base in (out_root, EVAL_100K_ROOT, PROBE_020_ROOT):
        p = base / "metrics_csv" / f"{arm}__{split_id}.csv"
        if p.is_file():
            return p
    return out_root / "metrics_csv" / f"{arm}__{split_id}.csv"


def build_summary(out_root: Path) -> None:
    data = _load_ref_json(out_root)

    def _get_real_val(arm: str) -> dict | None:
        if (arm, "mhv2_real_val") in data:
            return data[(arm, "mhv2_real_val")]["overall"]["means"]
        da = data.get((arm, "mhv2_real_all"))
        if da:
            gv = da.get("groups", {}).get("split_part", {}).get("val")
            if gv:
                return gv["means"]
        return None

    lines = [
        "# 021 PV-LoRA Wave-1 验证集对照汇总（零 test 泄漏）\n",
        f"- 生成时间：`{datetime.datetime.now().astimezone().isoformat(timespec='seconds')}`",
        "- 基座：`020a_100k` EMA (`experiments/020a_MaritimeSFNetV2_M6online_CR_MHv2_100k_B8G2/models/net_g_latest.pth`)",
        "- 真实训练：`MaritimeHazeV2/real_hazy/train` (`356` 张)；合成回放：`M6_maritime_wide_online`\n",
        "## 1. 真实海雾验证集 `mhv2_real_val` (N=47)",
        "| Arm | FADE↓ | NIQE↓ | BRISQUE↓ | MUSIQ↑ | MANIQA↑ | CLIPIQA↑ | dL1 | dcp_drop | dY | sky_dBR | dark% | sHF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    real_arms = [
        "hazy", "015e", "019b", "probe_020a", "020a_60k", "020a_100k",
        "probe_021a_600", "probe_021a_1200", "probe_021a_1800", "probe_021a",
        "probe_021b_600", "probe_021b_1200", "probe_021b_1800", "probe_021b",
    ]
    for a in real_arms:
        m = _get_real_val(a)
        if not m:
            continue
        lines.append(
            f"| {a} | {m.get('fade',0):.3f} | {m.get('niqe',0):.3f} | {m.get('brisque',0):.2f} | "
            f"{m.get('musiq',0):.2f} | {m.get('maniqa',0):.4f} | {m.get('clipiqa',0):.4f} | "
            f"{m.get('dL1_vs_hazy',0):.4f} | {m.get('dcp_drop',0):.4f} | {m.get('dY_mean',0):+.4f} | "
            f"{m.get('sky_b_minus_r_delta',0):+.4f} | {m.get('dark_clip_pct',0):.2f} | {m.get('smooth_hf',0):.2f} |"
        )

    lines.append("\n## 2. 合成防遗忘验证集 `mhv2_syn_val` (N=584)")
    lines.append("| Arm | PSNR↑ | SSIM↑ | LPIPS↓ | dE2000↓ | near_clear | light_mist | dark_harbor | heavy_whiteout | is_identity=1 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in ("hazy", "015e", "019b", "probe_020a", "020a_100k", "probe_021a", "probe_021b"):
        d = data.get((a, "mhv2_syn_val"))
        if not d:
            continue
        m = d["overall"]["means"]
        gr = d.get("groups", {}).get("regime", {})
        ga = d.get("groups", {}).get("airlight_mode", {})
        gi = d.get("groups", {}).get("is_identity", {})
        nc = gr.get("near_clear_guard", {}).get("means", {}).get("psnr", 0)
        lm = gr.get("light_mist", {}).get("means", {}).get("psnr", 0)
        dh = ga.get("dark_harbor", {}).get("means", {}).get("psnr", 0)
        hw = gr.get("heavy_whiteout", {}).get("means", {}).get("psnr", 0)
        ii = gi.get("1", {}).get("means", {}).get("psnr", 0)
        lines.append(
            f"| {a} | {m.get('psnr',0):.2f} | {m.get('ssim',0):.4f} | {m.get('lpips',0):.4f} | "
            f"{m.get('ciede2000',0):.2f} | {nc:.2f} | {lm:.2f} | {dh:.2f} | {hw:.2f} | {ii:.2f} |"
        )

    out_p = out_root / "summary_wave1_val.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SUMMARY] Wrote {out_p}", flush=True)


def make_val_plates(out_root: Path, device: torch.device) -> None:
    pdir = out_root / "plates"
    pdir.mkdir(parents=True, exist_ok=True)
    arms = ["hazy", "020a_100k", "probe_021a", "probe_021b"]
    lbl_map = {
        "hazy": "hazy",
        "020a_100k": "020a(100k base)",
        "probe_021a": "021a(balanced)",
        "probe_021b": "021b(strong)",
    }
    nets = {a: load_arm_net(a, device) for a in arms}

    def run_all(rgb):
        return {a: (rgb if nets[a] is None else ep.infer_image(nets[a], rgb, device)) for a in arms}

    m_hazy = _read_csv_map(_find_csv(out_root, "hazy", "mhv2_real_all"))
    m_base = _read_csv_map(_find_csv(out_root, "020a_100k", "mhv2_real_all"))
    m_a = _read_csv_map(_find_csv(out_root, "probe_021a", "mhv2_real_val"))
    m_b = _read_csv_map(_find_csv(out_root, "probe_021b", "mhv2_real_val"))
    m_map = {"hazy": m_hazy, "020a_100k": m_base, "probe_021a": m_a, "probe_021b": m_b}

    val_keys = sorted(k for k in m_hazy if k.startswith("val/"))
    ranked = sorted(val_keys, key=lambda k: float(m_hazy[k].get("fade", 0) or 0), reverse=True)
    picks, seen_src = [], {}
    for frac in (0.02, 0.16, 0.34, 0.54, 0.74, 0.90):
        idx = min(len(ranked) - 1, int(frac * len(ranked)))
        for off in range(len(ranked)):
            cand = ranked[(idx + off) % len(ranked)]
            if cand in picks:
                continue
            src = cand.split("/")[1]
            if seen_src.get(src, 0) >= 2 and off < len(ranked) // 2:
                continue
            picks.append(cand)
            seen_src[src] = seen_src.get(src, 0) + 1
            break
        if len(picks) >= 6:
            break

    rows, zooms = [], []
    for k in picks:
        _, rel = k.split("/", 1)
        fp = REPO_ROOT / "datasets/MaritimeHazeV2/real_hazy/val" / rel
        rgb = cv2.cvtColor(cv2.imread(str(fp), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        preds = run_all(rgb)
        cols = []
        for a in arms:
            rm = m_map[a].get(k, {})
            lbl = f"{lbl_map[a]} | F={float(rm.get('fade',0) or 0):.2f} M={float(rm.get('musiq',0) or 0):.1f} sHF={float(rm.get('smooth_hf',0) or 0):.2f}"
            cols.append((lbl, preds[a]))
        h, w = rgb.shape[:2]
        rows.append((f"{k} ({w}x{h})", cols))
        if len(zooms) < 4:
            zooms.append((f"1:1 NATIVE | {k}", [(f"{lbl_map[a]} 1:1", _crop_native(preds[a], 0.42, 0.50, 320)) for a in arms]))

    _make_grid(rows, pdir / "P01_mhv2_real_val_global.jpg", cell_w=460, cell_h=300,
               title="MaritimeHazeV2 real_hazy/val: Hazy | 020a(100k) | 021a(balanced) | 021b(strong)")
    _make_grid(zooms, pdir / "P02_mhv2_real_val_1to1_zoom.png", cell_w=320, cell_h=320,
               title="MaritimeHazeV2 real_hazy/val — 1:1 Native-Pixel Audit (grain / halo / color cast)")

    m_syn = {a: _read_csv_map(_find_csv(out_root, a, "mhv2_syn_val")) for a in arms}
    syn_picks = []
    for reg, air in [
        ("near_clear_guard", None),
        ("light_mist", "dark_harbor"),
        ("moderate_seafog", "real_manifold"),
        ("dense_seafog", None),
        ("heavy_whiteout", None),
    ]:
        cands = [k for k, r in m_syn["hazy"].items() if r["regime"] == reg and (air is None or r["airlight_mode"] == air) and k not in syn_picks]
        if not cands:
            cands = [k for k, r in m_syn["hazy"].items() if r["regime"] == reg and k not in syn_picks]
        if cands:
            cands.sort(key=lambda k: float(m_syn["020a_100k"].get(k, {}).get("psnr", 0) or 0))
            syn_picks.append(cands[len(cands) // 2])
    srows = []
    for k in syn_picks:
        lq = cv2.cvtColor(cv2.imread(str(REPO_ROOT / "datasets/MaritimeHazeV2/synthetic/val/lq" / k)), cv2.COLOR_BGR2RGB)
        gt = cv2.cvtColor(cv2.imread(str(REPO_ROOT / "datasets/MaritimeHazeV2/synthetic/val/gt" / k)), cv2.COLOR_BGR2RGB)
        preds = run_all(lq)
        cols = [(f"{lbl_map[a]} | {float(m_syn[a].get(k,{}).get('psnr',0) or 0):.2f}dB", preds[a]) for a in arms]
        cols.append(("GT (clear)", gt))
        meta = m_syn["hazy"][k]
        srows.append((f"{meta['regime']} | A={meta['airlight_mode']} | {k[:55]}", cols))
    _make_grid(srows, pdir / "P03_mhv2_syn_val_5tiers.jpg", cell_w=380, cell_h=250,
               title="MaritimeHazeV2 syn/val Anti-Forgetting: Hazy | 020a(100k) | 021a | 021b | GT")
    print(f"[PLATES] Saved 3 validation plates -> {pdir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--splits", nargs="*", default=["mhv2_real_val"])
    ap.add_argument("--out-root", type=str, default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--cpu-workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true", default=False)
    ap.add_argument("--make-plates", action="store_true", default=False)
    ap.add_argument("--summarize", action="store_true", default=False)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.arms:
        import lpips
        import pyiqa
        need_nr = any(s in ("mhv2_real_val", "mhv2_real_all", "owh_real_test") for s in args.splits)
        need_lpips = any(s in ("mhv2_syn_val", "mhv2_syn_test") for s in args.splits)
        nr_models = {mk: pyiqa.create_metric(mk, device=device) for mk in ("niqe", "brisque", "musiq", "maniqa", "clipiqa")} if need_nr else {}
        lpips_fn = lpips.LPIPS(net="vgg").to(device).eval() if need_lpips else None
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_workers, initializer=ep._init_cpu_worker) as pool:
            for arm_id in args.arms:
                ckpt_rel = ep.DEFAULT_ARMS[arm_id]["ckpt"]
                if ckpt_rel and not (REPO_ROOT / ckpt_rel).is_file():
                    print(f"[SKIP-MISSING] {arm_id}: {ckpt_rel}", flush=True)
                    continue
                net = load_arm_net(arm_id, device)
                for sp in args.splits:
                    ep.eval_job(arm_id, sp, out_root, device, net, nr_models, lpips_fn, pool, overwrite=args.overwrite)
                del net
                torch.cuda.empty_cache()

    if args.make_plates:
        make_val_plates(out_root, device)
    if args.summarize:
        build_summary(out_root)


if __name__ == "__main__":
    main()
