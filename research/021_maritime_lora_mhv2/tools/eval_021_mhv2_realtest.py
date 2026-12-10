#!/usr/bin/env python3
"""Evaluate probe_021a, probe_021b, probe_021b_600 on MaritimeHazeV2/real_hazy/test (N=47),
saving lossless PNGs to `results/<exp_name>/visualization/mhv2_real_test[_iter600]/`
and mirroring metrics JSON/CSV into `results/<exp_name>/` + `eval_mhv2_realtest/`.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import concurrent.futures
import csv
import datetime
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path("/home/xieyuhang/Learn/BasicSR")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research/020_maritime_haze_v2/tools"))
sys.path.insert(0, str(REPO_ROOT / "research/021_maritime_lora_mhv2/tools"))

import eval_020a_probe as ep  # noqa: E402
import eval_020a_100k as e100  # noqa: E402
import eval_021_owh_realtest as e021  # noqa: E402

OUT_ROOT = REPO_ROOT / "research/021_maritime_lora_mhv2/eval_mhv2_realtest"
RESULTS_BASE = REPO_ROOT / "results"


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import pyiqa
    nr_models = {mk: pyiqa.create_metric(mk, device=device) for mk in ("niqe", "brisque", "musiq", "maniqa", "clipiqa")}
    _, items = ep.list_split_items("mhv2_real_test")
    arms = ["probe_021a", "probe_021b", "probe_021b_600"]

    with concurrent.futures.ProcessPoolExecutor(max_workers=6, initializer=ep._init_cpu_worker) as pool:
        for arm_id in arms:
            spec = e021.ARM_SPECS[arm_id]
            vsub = "mhv2_real_test_iter600" if arm_id.endswith("_600") else "mhv2_real_test"
            vis_dir = RESULTS_BASE / spec["exp_name"] / "visualization" / vsub
            vis_dir.mkdir(parents=True, exist_ok=True)
            net = e021.load_lora_net(arm_id, device)
            t0 = time.time()
            pending, records = [], []
            for it in items:
                bgr = cv2.imread(it["lq_path"], cv2.IMREAD_COLOR)
                hazy_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pred_rgb = ep.infer_image(net, hazy_rgb, device)
                h, w = pred_rgb.shape[:2]
                eval_nr = ep._cap_for_nr(pred_rgb)
                rgb640 = cv2.resize(pred_rgb, (640, max(64, int(round(640.0 * h / float(w))))), interpolation=cv2.INTER_AREA)
                gs = {}
                with torch.inference_mode():
                    t_nr = torch.from_numpy(np.ascontiguousarray(eval_nr)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
                    t_640 = torch.from_numpy(np.ascontiguousarray(rgb640)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
                    for mk in ("niqe", "brisque"):
                        v = float(nr_models[mk](t_nr).item())
                        gs[mk] = v if np.isfinite(v) else float("nan")
                        v6 = float(nr_models[mk](t_640).item())
                        gs[f"{mk}_640w"] = v6 if np.isfinite(v6) else float("nan")
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        for mk in ("musiq", "maniqa", "clipiqa"):
                            v = float(nr_models[mk](t_nr).item())
                            gs[mk] = v if np.isfinite(v) else float("nan")
                rel = it["name"].split("/", 1)[1] if "/" in it["name"] else it["name"]
                out_png = str((vis_dir / rel).with_suffix(".png"))
                rec = {"name": it["name"], "source": it["source"], "h": h, "w": w, **gs}
                pending.append((rec, pool.submit(e021._cpu_worker_job, (pred_rgb, eval_nr, hazy_rgb, out_png, False))))
            for r, f in pending:
                r.update(f.result())
                records.append(r)
            del net
            torch.cuda.empty_cache()

            records.sort(key=lambda r: r["name"])
            meta_cols = ["name", "source", "h", "w"]
            num_keys = [k for k in records[0] if k not in meta_cols]
            cpath = OUT_ROOT / "metrics_csv" / f"{arm_id}__mhv2_real_test.csv"
            jpath = OUT_ROOT / "metrics_json" / f"{arm_id}__mhv2_real_test.json"
            cpath.parent.mkdir(parents=True, exist_ok=True)
            jpath.parent.mkdir(parents=True, exist_ok=True)
            with open(cpath, "w", newline="", encoding="utf-8") as fp:
                wtr = csv.DictWriter(fp, fieldnames=meta_cols + num_keys)
                wtr.writeheader()
                for r in records:
                    wtr.writerow({k: (round(v, 5) if isinstance(v, float) and np.isfinite(v) else v) for k, v in r.items()})
            summary = {
                "arm_id": arm_id, "label": spec["label"], "ckpt": spec["ckpt"], "param_key": spec["param_key"],
                "split_id": "mhv2_real_test", "status": "DONE", "n_eval": len(records),
                "vis_dir": str(vis_dir), "vis_png_count": len(list(vis_dir.rglob("*.png"))),
                "elapsed_sec": round(time.time() - t0, 2),
                "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                "overall": ep._aggregate_group(records, num_keys),
            }
            jpath.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            rroot = RESULTS_BASE / spec["exp_name"]
            (rroot / "metrics_json").mkdir(parents=True, exist_ok=True)
            (rroot / "metrics_csv").mkdir(parents=True, exist_ok=True)
            shutil.copy2(jpath, rroot / "metrics_json" / jpath.name)
            shutil.copy2(cpath, rroot / "metrics_csv" / cpath.name)
            m = summary["overall"]["means"]
            print(
                f"[DONE] {arm_id} | mhv2_real_test ({len(records)}, vis={summary['vis_png_count']}, {summary['elapsed_sec']:.1f}s) "
                f"FADE={m['fade']:.3f} NIQE={m['niqe']:.3f} BRISQ={m['brisque']:.2f} (@640w={m['brisque_640w']:.2f}) "
                f"MUSIQ={m['musiq']:.2f} MANIQ={m['maniqa']:.4f} CLIPQ={m['clipiqa']:.4f} "
                f"dL1={m['dL1_vs_hazy']:.4f} dY={m['dY_mean']:+.4f} y_std={m['y_std']:.4f} sat={m['sat_mean']:.4f} "
                f"sHF={m['smooth_hf']:.2f} dBR={m['sky_b_minus_r_delta']:+.4f} dark={m['dark_clip_pct']:.2f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
