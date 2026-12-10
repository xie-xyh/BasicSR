#!/usr/bin/env python3
"""Offline deterministic M6.1 synthetic val (584) & test (583) generator.

Strictly reads 020b exact integer `synth_kwargs` & V4 priors from 020b YAML, writes to
parallel `val/lq_m61/` & `test/lq_m61/` without touching existing M6 `val/lq/` or `test/lq/`.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

REPO = Path("/home/xieyuhang/Learn/BasicSR")
sys.path.insert(0, str(REPO))
from basicsr.data.maritime_haze_synth import MaritimeHazeSynthesizer

CFG_020B = REPO / "options/train/MaritimeSFNet/train_MaritimeSFNet_020b_M61clean_2Loss_MHv2_100k_B8G2.yml"
MHV2 = REPO / "datasets/MaritimeHazeV2"
SYN = MHV2 / "synthetic"
MAN = MHV2 / "manifests"

_SYNTH = None
_SCFG = None


def _init_worker(priors_path: str, synth_kwargs: dict):
    global _SYNTH, _SCFG
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    _SYNTH = MaritimeHazeSynthesizer(priors_path)
    _SCFG = dict(synth_kwargs)


def _worker(task):
    flat_name, gt_p, dep_p, out_p, regime, seed = task
    bgr = cv2.imread(gt_p, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(gt_p)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    dep_u16 = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
    if dep_u16 is None:
        raise FileNotFoundError(dep_p)
    dep = dep_u16.astype(np.float32) / 65535.0
    lq_rgb, params = _SYNTH.synthesize(
        rgb, dep,
        method="M6_1_maritime_clean_online",
        seed=seed,
        regime=regime,
        defer_jpeg=False,
        custom_cfg=_SCFG,
    )
    lq_bgr = cv2.cvtColor(lq_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(out_p, lq_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    mse = float(np.mean((rgb.astype(np.float32) - lq_rgb.astype(np.float32)) ** 2))
    psnr = 99.0 if mse < 1e-6 else float(10.0 * np.log10(255.0 * 255.0 / mse))
    params["psnr_input"] = round(psnr, 3)
    params["flat_name"] = flat_name
    params["seed"] = seed
    params["w"] = int(rgb.shape[1])
    params["h"] = int(rgb.shape[0])
    return params


def stratified_regimes(n: int, weights, seed: int):
    regimes = ("near_clear_guard", "light_mist", "moderate_haze", "dense_seafog", "heavy_whiteout")
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    counts = [int(round(n * p)) for p in w]
    counts[2] += (n - sum(counts))  # absorb +-1 rounding into moderate_haze
    arr = []
    for r, c in zip(regimes, counts):
        arr.extend([r] * c)
    rng = np.random.default_rng(seed)
    rng.shuffle(arr)
    return arr


def main():
    t0 = time.time()
    opt = yaml.safe_load(open(CFG_020B, encoding="utf-8"))
    tr = opt["datasets"]["train"]
    priors_path = str(REPO / tr["priors_json"])
    synth_kwargs = dict(tr["synth_kwargs"])
    print("[M6.1 OFFLINE] priors=", priors_path)
    print("[M6.1 OFFLINE] synth_kwargs=", synth_kwargs, flush=True)

    summary = {"config_source": str(CFG_020B), "priors_json": priors_path, "synth_kwargs": synth_kwargs, "splits": {}}

    for split_idx, split in enumerate(("val", "test")):
        meta_p = SYN / ("meta_info_%s.txt" % split)
        names = [ln.strip().split()[0] for ln in open(meta_p, encoding="utf-8") if ln.strip()]
        out_dir = SYN / split / "lq_m61"
        out_dir.mkdir(parents=True, exist_ok=True)
        regs = stratified_regimes(len(names), synth_kwargs["regime_probs"], seed=20261210 + split_idx * 1000)

        tasks = []
        for idx, fn in enumerate(names):
            gt_p = str(SYN / split / "gt" / fn)
            dep_p = str(SYN / split / "depth" / fn)
            if not os.path.isfile(dep_p):
                dep_p = str(SYN / split / "depth" / (Path(fn).stem + ".png"))
            out_p = str(out_dir / fn)
            seed = 20261210 + split_idx * 100000 + idx * 17
            tasks.append((fn, gt_p, dep_p, out_p, regs[idx], seed))

        ts = time.time()
        recs = []
        with ProcessPoolExecutor(max_workers=4, initializer=_init_worker, initargs=(priors_path, synth_kwargs)) as pool:
            for k, r in enumerate(pool.map(_worker, tasks), 1):
                recs.append(r)
                if k % 150 == 0 or k == len(tasks):
                    print("  [%s] %d/%d (%.1fs)" % (split, k, len(tasks), time.time() - ts), flush=True)

        jsonl_p = MAN / ("synthetic_%s_m61_params.jsonl" % split)
        with open(jsonl_p, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

        reg_cnt = Counter(r["regime"] for r in recs)
        id_recs = [r for r in recs if r["is_identity"] == 1]
        hz_recs = [r for r in recs if r["is_identity"] == 0]
        psnrs_hz = [r["psnr_input"] for r in hz_recs]
        tmeans = [r["t_mean"] for r in hz_recs]
        sp_sum = {
            "n": len(recs),
            "regimes": dict(reg_cnt),
            "is_identity_n": len(id_recs),
            "hazy_noise_nz_frac": round(float(np.mean([r["noise_sigma"] > 0 for r in hz_recs])), 3),
            "hazy_jpeg_lt100_frac": round(float(np.mean([r["jpeg_q"] < 100 for r in hz_recs])), 3),
            "id_noise_nz_frac": round(float(np.mean([r["noise_sigma"] > 0 for r in id_recs])), 3) if id_recs else None,
            "id_jpeg_lt100_frac": round(float(np.mean([r["jpeg_q"] < 100 for r in id_recs])), 3) if id_recs else None,
            "hazy_psnr_input_p10_p50_p90": [round(float(x), 2) for x in np.percentile(psnrs_hz, [10, 50, 90])],
            "hazy_t_mean_p10_p50_p90": [round(float(x), 3) for x in np.percentile(tmeans, [10, 50, 90])],
            "elapsed_sec": round(time.time() - ts, 1),
        }
        summary["splits"][split] = sp_sum
        print("  [DONE %s]" % split, json.dumps(sp_sum), flush=True)

    sum_p = MAN / "synthetic_m61_val_test_summary.json"
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("[ALL DONE] %.1fs -> %s" % (time.time() - t0, sum_p), flush=True)


if __name__ == "__main__":
    main()
