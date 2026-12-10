#!/usr/bin/env python3
"""Score anti-fog effective-resolution sharpness metrics (native pixels) and
SigLIP-SO400M-384 water-vs-land / upscale-blur / true-fog axes (reusing cached 1152d
embeddings, zero image re-inference!) across ALL 4,908 non-rejected V3 images.
Reuses already-computed rows from v3_refine_scores_1133.csv to save time.
"""
import csv
import glob
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, '/home/xieyuhang/Learn/BasicSR/research/data_maritime_real_hazy_v3/tools')
from score_refine_v3 import _init_w, score_sharpness_one, compute_siglip_water_and_blur_axes

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

STAGE = '/home/xieyuhang/Learn/BasicSR/datasets/MaritimeRealHazy_V3_Staging'
ALL_CSV = os.path.join(STAGE, 'manifests/all_candidates_v3.csv')
CACHE_1133 = os.path.join(STAGE, 'manifests/v3_refine_scores_1133.csv')
OUT_CSV = os.path.join(STAGE, 'manifests/v3_refine_scores_all4908.csv')


def main():
    t0 = time.time()
    # Snapshot current manual decisions defensively
    dec_p = os.path.join(STAGE, 'manifests/manual_screening_decisions.json')
    if os.path.isfile(dec_p):
        st = os.stat(dec_p)
        print(f'[dec] Current manual_screening_decisions.json bytes={st.st_size} mtime={time.strftime("%F %T", time.localtime(st.st_mtime))}', flush=True)

    all_rows = list(csv.DictReader(open(ALL_CSV, encoding='utf-8')))
    surv = [r for r in all_rows if not r['v3_bucket'].startswith('99_rejected_audit/')]
    print(f'[score4908] Total non-rejected survivors to cover: {len(surv)}', flush=True)

    cached = {}
    if os.path.isfile(CACHE_1133):
        for r in csv.DictReader(open(CACHE_1133, encoding='utf-8')):
            cached[r['v3_dst_rel']] = r
    todo_idx = [i for i, r in enumerate(surv) if r['v3_dst_rel'] not in cached]
    print(f'[score4908] Cached={len(surv)-len(todo_idx)}, new to score={len(todo_idx)}', flush=True)

    new_rows = [surv[i] for i in todo_idx]
    sig_new = compute_siglip_water_and_blur_axes(new_rows) if new_rows else {}

    tasks = []
    for loc, r in enumerate(new_rows):
        dp = os.path.join(STAGE, r['v3_dst_rel'])
        ow = int(float(r.get('width') or 0))
        oh = int(float(r.get('height') or 0))
        tasks.append((loc, dp, r['abs_path'], ow, oh))

    sharp_new = [None] * len(new_rows)
    if tasks:
        done = 0
        with ProcessPoolExecutor(max_workers=6, initializer=_init_w) as pool:
            for res in pool.map(score_sharpness_one, tasks, chunksize=24):
                sharp_new[res['idx']] = res
                done += 1
                if done % 1000 == 0 or done == len(tasks):
                    print(f'  [sharp] {done}/{len(tasks)} ({time.time()-t0:.1f}s)', flush=True)

    new_map = {}
    for loc, r in enumerate(new_rows):
        sr = sharp_new[loc]
        rec = {
            'v3_dst_rel': r['v3_dst_rel'],
            'v3_bucket': r['v3_bucket'],
            'source': r['source'],
            'rel_path': r['rel_path'],
            'width': r.get('width', ''),
            'height': r.get('height', ''),
            'fade_384': r.get('fade_384', ''),
            'musiq': r.get('musiq', ''),
            'v2_p_blur': r.get('v2_p_blur_lowq', ''),
            'v2_p_mar': r.get('v2_p_maritime', ''),
            'v2_p_fog': r.get('v2_p_real_fog', ''),
            'p_water_vs_land': round(float(sig_new['has_water_vs_land'][loc]), 4),
            'p_upscale_blur': round(float(sig_new['upscaled_lowres_blur'][loc]), 4),
            'p_true_fog': round(float(sig_new['true_fog_vs_clear_sky'][loc]), 4),
        }
        for k in ('orig_bpp', 'r95_top', 'r95_bot', 'hf_mid_top', 'vhf_mid_top', 'hf_mid_bot',
                  'reblur_top', 'reblur5_top', 'norm_lap_top', 'edge_width_score',
                  'lower_std', 'horizon_grad', 'sky_flat_frac'):
            rec[k] = sr[k]
        new_map[r['v3_dst_rel']] = rec

    fields = [
        'v3_dst_rel', 'v3_bucket', 'source', 'rel_path', 'width', 'height',
        'fade_384', 'musiq', 'v2_p_blur', 'v2_p_mar', 'v2_p_fog',
        'p_water_vs_land', 'p_upscale_blur', 'p_true_fog',
        'orig_bpp', 'r95_top', 'r95_bot', 'hf_mid_top', 'vhf_mid_top', 'hf_mid_bot',
        'reblur_top', 'reblur5_top', 'norm_lap_top', 'edge_width_score',
        'lower_std', 'horizon_grad', 'sky_flat_frac',
    ]
    out_rows = []
    for r in surv:
        rel = r['v3_dst_rel']
        rec = cached[rel] if rel in cached else new_map[rel]
        out_rows.append({k: rec.get(k, '') for k in fields})

    with open(OUT_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)

    # Also build calibration sheets for the remaining 3,775 images (03b1/b2/c/d)
    rem = [r for r in out_rows if r['v3_bucket'] not in ('01_keep_clean', '02_keep_cropped', '03_manual_review/a_suspect_synthetic_or_cgi')]
    def calc_sr(r):
        ms = min(int(float(r['width'])), int(float(r['height'])))
        r95 = float(r['r95_top'])
        ef = ms * r95
        hf = float(r['hf_mid_top'])
        rb = float(r['reblur_top'])
        m = float(r['musiq'] or 50.0)
        ew = float(r['edge_width_score'])
        return ef, ef + 180.0*(rb-0.35) + 45.0*(math.log10(max(hf,1e-5))+1.8) + 2.5*(m-45.0) + 120.0*(ew-0.40)

    print(f'[score4908] SAVED {len(out_rows)} rows -> {OUT_CSV} ({time.time()-t0:.1f}s)', flush=True)
    # Quick diagnostic summary across rem (3,775)
    c_fake_hd = sum(1 for r in rem if min(int(float(r['width'])), int(float(r['height']))) >= 720 and float(r['r95_top']) < 0.22 and float(r['reblur_top']) < 0.18)
    c_m36 = sum(1 for r in rem if float(r['musiq'] or 50) < 36.0)
    c_m40 = sum(1 for r in rem if float(r['musiq'] or 50) < 40.0)
    c_sr235 = sum(1 for r in rem if min(int(float(r['width'])), int(float(r['height']))) < 720 and calc_sr(r)[1] < 235.0)
    c_sr260 = sum(1 for r in rem if min(int(float(r['width'])), int(float(r['height']))) < 720 and calc_sr(r)[1] < 260.0)
    c_nw003 = sum(1 for r in rem if float(r['p_water_vs_land']) < 0.003)
    c_nw010 = sum(1 for r in rem if float(r['p_water_vs_land']) < 0.010)
    c_pblur72 = sum(1 for r in rem if float(r['v2_p_blur'] or 0) >= 0.72)
    print(f'[rem={len(rem)}] fake_hd={c_fake_hd}, musiq<36={c_m36}, musiq<40={c_m40}, lowres_sr<235={c_sr235}, lowres_sr<260={c_sr260}, p_water<0.003={c_nw003}, p_water<0.010={c_nw010}, v2_p_blur>=0.72={c_pblur72}', flush=True)

    # Check HD low-r95 tail across ALL 4908!
    hd_low = []
    for r in out_rows:
        ms = min(int(float(r['width'])), int(float(r['height'])))
        if ms >= 720:
            r95 = float(r['r95_top'])
            rb = float(r['reblur_top'])
            if r95 < 0.30 and rb < 0.24:
                hd_low.append((r95, rb, float(r['musiq'] or 0), r['source'], os.path.basename(r['rel_path']), ms, r['v3_dst_rel']))
    hd_low.sort()
    print(f'[hd_low r95<0.30 & rb<0.24] count={len(hd_low)}', flush=True)
    for it in hd_low[:15]:
        print(' ', it, flush=True)

    # Make quick 1:1 visual check of hd_low & rem lowest p_water & rem blur band
    vdir = os.path.join(STAGE, 'visual_audits/all4908_cal')
    os.makedirs(vdir, exist_ok=True)

    def make_sh(lst, op, title, zoom=False):
        if not lst:
            return
        cols, tw, th, pad, hdr, ch = 6, 260, 180, 6, 30, 24
        sub = lst[:36]
        rn = (len(sub) + cols - 1) // cols
        cv_img = Image.new('RGB', (cols*(tw+pad)+pad, hdr+rn*(th+ch+pad)+pad), (20,22,26))
        dr = ImageDraw.Draw(cv_img)
        dr.text((10, 8), f'{title} ({len(sub)}/{len(lst)})', fill=(240,245,250))
        for i, (r, cap) in enumerate(sub):
            ri, ci = divmod(i, cols)
            x0, y0 = pad + ci*(tw+pad), hdr + ri*(th+ch+pad)
            bgr = cv2.imread(os.path.join(STAGE, r['v3_dst_rel']))
            if bgr is not None:
                h, w = bgr.shape[:2]
                if zoom:
                    cw, chp = min(w, tw), min(h, th)
                    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                    gm = np.abs(g[:,1:]-g[:,:-1])[:-1,:] + np.abs(g[1:,:]-g[:-1,:])[:,:-1]
                    bv, bx, by = -1.0, (w-cw)//2, max(0, int(h*0.55)-chp//2)
                    for yy in range(int(h*0.18), max(int(h*0.18)+1, h-chp+1), max(32, chp//2)):
                        for xx in range(0, max(1, w-cw+1), max(32, cw//2)):
                            v = float(gm[yy:yy+chp-1, xx:xx+cw-1].mean())
                            if v > bv:
                                bv, bx, by = v, xx, yy
                    crop = cv2.cvtColor(bgr[by:by+chp, bx:bx+cw], cv2.COLOR_BGR2RGB)
                    cv_img.paste(Image.fromarray(crop), (x0+(tw-cw)//2, y0+(th-chp)//2))
                else:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    sc = min(tw/w, th/h)
                    nw, nh = max(1, int(w*sc)), max(1, int(h*sc))
                    cv_img.paste(Image.fromarray(cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)), (x0+(tw-nw)//2, y0+(th-nh)//2))
            dr.text((x0+2, y0+th+3), cap[:40], fill=(215,222,232))
        cv_img.save(op, quality=90)

    rmap = {r['v3_dst_rel']: r for r in out_rows}
    make_sh([(rmap[it[6]], f'{it[3][:5]}/{it[4][:9]} {it[5]}p r={it[0]:.2f} rb={it[1]:.2f}') for it in hd_low],
            os.path.join(vdir, 'C01_hd_low_r95_1to1.jpg'), 'ALL 4908 | HD (min>=720) lowest r95 1:1', zoom=True)
    rem_nw = sorted(rem, key=lambda r: float(r['p_water_vs_land']))
    make_sh([(r, f"{r['source'][:5]}/{os.path.basename(r['rel_path'])[:10]} pw={float(r['p_water_vs_land']):.4f}") for r in rem_nw[:36]],
            os.path.join(vdir, 'C02_rem_lowest_water_full.jpg'), 'REM 3775 | Lowest p_water_vs_land #1-#36', zoom=False)
    rem_lr = sorted([r for r in rem if min(int(float(r['width'])), int(float(r['height']))) < 720], key=lambda r: calc_sr(r)[1])
    make_sh([(r, f"{r['source'][:5]}/{os.path.basename(r['rel_path'])[:9]} sr={int(calc_sr(r)[1])} M={int(float(r['musiq'] or 0))}") for r in rem_lr[120:156]],
            os.path.join(vdir, 'C03_rem_lowres_sr_121_156.jpg'), 'REM low-res | sr rank #121-#156 1:1', zoom=True)
    make_sh([(r, f"{r['source'][:5]}/{os.path.basename(r['rel_path'])[:9]} sr={int(calc_sr(r)[1])} M={int(float(r['musiq'] or 0))}") for r in rem_lr[220:256]],
            os.path.join(vdir, 'C04_rem_lowres_sr_221_256.jpg'), 'REM low-res | sr rank #221-#256 1:1', zoom=True)
    print(f'[done] Saved calibration sheets -> {vdir} (total {time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
