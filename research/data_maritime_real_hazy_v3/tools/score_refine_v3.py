#!/usr/bin/env python3
"""Compute anti-fog effective-resolution sharpness metrics (on native pixels) and
SigLIP-SO400M-384 water-vs-mountain/forest scores (reusing cached 1152d embeddings)
for all non-rejected V3 candidates, plus inspect separation on user's manual labels.
"""
import csv
import glob
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoModel, AutoProcessor

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

ROOT = '/home/xieyuhang/Learn/BasicSR'
V2_ROOT = os.path.join(ROOT, 'datasets/MaritimeSourcePool_V2')
STAGE = os.path.join(ROOT, 'datasets/MaritimeRealHazy_V3_Staging')
MODEL_DIR = os.path.join(ROOT, 'experiments/pretrained_models/siglip_so400m_384')


def _init_w():
    cv2.setNumThreads(1)


def score_sharpness_one(task):
    idx, dst_path, orig_path, orig_w, orig_h = task
    out = {
        'idx': idx,
        'ok': 0,
        'orig_bpp': 0.0,
        'r95_top': 0.0,
        'r95_bot': 0.0,
        'hf_mid_top': 0.0,
        'vhf_mid_top': 0.0,
        'hf_mid_bot': 0.0,
        'reblur_top': 0.0,
        'reblur5_top': 0.0,
        'norm_lap_top': 0.0,
        'edge_width_score': 0.0,
        'lower_std': 0.0,
        'horizon_grad': 0.0,
        'sky_flat_frac': 0.0,
        'blur_comp': 0.0,
    }
    try:
        rp = os.path.realpath(orig_path)
        if os.path.isfile(rp) and orig_w > 0 and orig_h > 0:
            ext = os.path.splitext(rp)[1].lower()
            fb = os.path.getsize(rp)
            out['orig_bpp'] = round(fb * 8.0 / float(orig_w * orig_h), 4) if ext in ('.jpg', '.jpeg', '.webp') else -1.0

        bgr = cv2.imread(dst_path, cv2.IMREAD_COLOR)
        if bgr is None:
            return out
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        # Sky flat fraction (top 60% low-gradient pixels)
        gx_f = np.abs(gray[:, 1:] - gray[:, :-1])
        gy_f = np.abs(gray[1:, :] - gray[:-1, :])
        gmag = np.hypot(gx_f[:-1, :], gy_f[:, :-1])
        top60 = gmag[:int(h * 0.60), :]
        out['sky_flat_frac'] = round(float((top60 < 0.012).mean()), 4)

        # Horizontal edge sharpness around middle/lower-middle band (detects crisp razor horizon)
        row_gy = gy_f[int(h * 0.25):int(h * 0.85), :].mean(axis=1)
        out['horizon_grad'] = round(float(row_gy.max()) if len(row_gy) else 0.0, 5)

        # Lower 45% std (contrast of water/foreground ignoring overcast sky)
        lower = gray[int(h * 0.55):, :]
        out['lower_std'] = round(float(lower.std()), 4)

        # Tile-based native-pixel bandwidth on non-sky / textured 64x64 patches
        # Even in dense sea fog, a true native-res photo has at least a few crisp ship/wave/shore tiles;
        # an upscaled tiny thumbnail (e.g. 270x200 -> 640x480) has ZERO high-Nyquist tiles anywhere!
        # For huge >1600px images, sample strided tiles (no resizing!) so pixel bandwidth stays native.
        ts = 64
        stride = max(32, min(96, min(h, w) // 8))
        patches = []
        # Skip very top 15% pure sky if tall enough
        y_start = int(h * 0.15) if h >= 256 else 0
        for y in range(y_start, max(y_start + 1, h - ts + 1), stride):
            for x in range(0, max(1, w - ts + 1), stride):
                p = gray[y:y + ts, x:x + ts]
                if p.shape != (ts, ts):
                    continue
                sd = float(p.std())
                if sd < 0.008:
                    continue
                # Rank by gradient energy so we pick textured foreground/edges (not flat sky)
                ge = float(np.abs(p[:, 1:] - p[:, :-1]).mean() + np.abs(p[1:, :] - p[:-1, :]).mean())
                patches.append((ge, sd, p))

        # Precompute 64x64 Hann + radial grid
        wy = np.hanning(ts)[:, None].astype(np.float32)
        wx = np.hanning(ts)[None, :].astype(np.float32)
        win = wy * wx
        cy = cx = ts // 2
        yy, xx = np.ogrid[:ts, :ts]
        rr = np.sqrt(((yy - cy) / float(cy)) ** 2 + ((xx - cx) / float(cx)) ** 2)
        m_mid = (rr >= 0.12) & (rr < 0.30)
        m_hi = (rr >= 0.45) & (rr < 0.85)
        m_vhi = (rr >= 0.58) & (rr < 0.92)
        m_ac = (rr >= 0.08) & (rr <= 1.0)
        ar = rr[m_ac]
        oi = np.argsort(ar)
        ar_s = ar[oi]

        if not patches:
            # Fallback to single center-lower patch
            y0 = max(0, int(h * 0.65) - ts // 2)
            x0 = max(0, w // 2 - ts // 2)
            p = gray[y0:y0 + ts, x0:x0 + ts]
            if p.shape == (ts, ts):
                patches.append((0.0, float(p.std()) + 1e-6, p))

        patches.sort(key=lambda t: -t[0])
        k_top = max(3, min(12, int(math.ceil(len(patches) * 0.25))))
        top_ps = patches[:k_top]

        r95_l, hf_l, vhf_l, rb3_l, rb5_l, nlap_l = [], [], [], [], [], []
        for _, sd, p in top_ps:
            p0 = (p - p.mean()) * win
            mag = np.abs(np.fft.fftshift(np.fft.fft2(p0))) ** 2
            em = float(mag[m_mid].mean()) + 1e-12
            eh = float(mag[m_hi].mean()) + 1e-12
            ev = float(mag[m_vhi].mean()) + 1e-12
            hf_l.append(eh / em)
            vhf_l.append(ev / em)
            ac = mag[m_ac][oi]
            s_ac = float(ac.sum())
            if s_ac > 1e-12:
                cdf = np.cumsum(ac) / s_ac
                r95_l.append(float(ar_s[min(len(ar_s) - 1, int(np.searchsorted(cdf, 0.95)))]))
            else:
                r95_l.append(0.0)

            # Contrast-invariant Crete re-blur gradient drop (3x3 and 5x5 Gaussian)
            gx0 = np.abs(p[:, 1:] - p[:, :-1])
            gy0 = np.abs(p[1:, :] - p[:-1, :])
            g0 = gx0[:-1, :] + gy0[:, :-1]
            s0 = float(g0.sum()) + 1e-8

            pb3 = cv2.GaussianBlur(p, (3, 3), 0.9)
            g3 = np.abs(pb3[:-1, 1:] - pb3[:-1, :-1]) + np.abs(pb3[1:, :-1] - pb3[:-1, :-1])
            rb3_l.append(float(np.maximum(0.0, g0 - g3).sum() / s0))

            pb5 = cv2.GaussianBlur(p, (5, 5), 1.6)
            g5 = np.abs(pb5[:-1, 1:] - pb5[:-1, :-1]) + np.abs(pb5[1:, :-1] - pb5[:-1, :-1])
            rb5_l.append(float(np.maximum(0.0, g0 - g5).sum() / s0))

            # Contrast-normalized Laplacian
            lap = cv2.Laplacian(p, cv2.CV_32F, ksize=3)
            nlap_l.append(float(lap.std()) / (sd + 1e-5))

        # Take 75th percentile of top tiles (robust to a single hot pixel / stray bird yet rewards true HD regions)
        r95_top = float(np.percentile(r95_l, 70))
        hf_top = float(np.percentile(hf_l, 70))
        vhf_top = float(np.percentile(vhf_l, 70))
        rb3_top = float(np.percentile(rb3_l, 70))
        rb5_top = float(np.percentile(rb5_l, 70))
        nlap_top = float(np.percentile(nlap_l, 70))

        # Also whole bottom-40% FFT (capped at 320x640 native center slice)
        bot = gray[int(h * 0.60):, :]
        bh, bw = bot.shape
        if bh > 320:
            bot = bot[bh - 320:, :]
        if bw > 640:
            x0 = (bw - 640) // 2
            bot = bot[:, x0:x0 + 640]
        b0 = (bot - bot.mean()) * (np.hanning(bot.shape[0])[:, None] * np.hanning(bot.shape[1])[None, :])
        bmag = np.abs(np.fft.fftshift(np.fft.fft2(b0))) ** 2
        bcy, bcx = bmag.shape[0] // 2, bmag.shape[1] // 2
        byy, bxx = np.ogrid[:bmag.shape[0], :bmag.shape[1]]
        brr = np.sqrt(((byy - bcy) / max(float(bcy), 1.0)) ** 2 + ((bxx - bcx) / max(float(bcx), 1.0)) ** 2)
        bem = float(bmag[(brr >= 0.08) & (brr < 0.25)].mean()) + 1e-12
        beh = float(bmag[(brr >= 0.45) & (brr < 0.85)].mean()) + 1e-12
        hf_bot = beh / bem
        bac = bmag[(brr >= 0.04) & (brr <= 1.0)]
        bar = brr[(brr >= 0.04) & (brr <= 1.0)]
        boi = np.argsort(bar)
        bcdf = np.cumsum(bac[boi]) / (float(bac.sum()) + 1e-12)
        r95_bot = float(bar[boi[min(len(boi) - 1, int(np.searchsorted(bcdf, 0.95)))]])

        # Also check true edge-step crispness: ratio of 1-px grad to 3-px grad on top 5% edges
        # Crisp native step edge: |I[x+1]-I[x]| ~ |I[x+3]-I[x]| (ratio high ~0.55-0.85);
        # Upscaled blurry ramp edge: |I[x+1]-I[x]| ~ 1/3 * |I[x+3]-I[x]| (ratio low ~0.33-0.42)!
        sub = gray[int(h * 0.20):, :]
        if sub.shape[0] > 720:
            sub = sub[-720:, :]
        if sub.shape[1] > 1280:
            xs = (sub.shape[1] - 1280) // 2
            sub = sub[:, xs:xs + 1280]
        d1x = np.abs(sub[:, 2:-1] - sub[:, 1:-2])
        d3x = np.abs(sub[:, 3:] - sub[:, :-3])
        d1y = np.abs(sub[2:-1, :] - sub[1:-2, :])
        d3y = np.abs(sub[3:, :] - sub[:-3, :])
        d3 = np.concatenate([d3x.ravel(), d3y.ravel()])
        d1 = np.concatenate([d1x.ravel(), d1y.ravel()])
        thr = float(np.percentile(d3, 96))
        if thr > 0.015:
            msk = d3 >= thr
            ew = float(np.median(d1[msk] / (d3[msk] + 1e-6)))
        else:
            ew = 0.33

        out.update({
            'ok': 1,
            'r95_top': round(r95_top, 4),
            'r95_bot': round(r95_bot, 4),
            'hf_mid_top': round(hf_top, 5),
            'vhf_mid_top': round(vhf_top, 5),
            'hf_mid_bot': round(hf_bot, 5),
            'reblur_top': round(rb3_top, 4),
            'reblur5_top': round(rb5_top, 4),
            'norm_lap_top': round(nlap_top, 4),
            'edge_width_score': round(ew, 4),
        })
        return out
    except Exception:
        return out


def compute_siglip_water_and_blur_axes(rows):
    """Zero image re-inference! Reuse cached 1152d SigLIP embeddings and encode 3 new targeted axes."""
    print('[siglip-axes] Loading cached SigLIP embeddings...', flush=True)
    abs_to_emb = {}
    for cp in sorted(glob.glob(os.path.join(V2_ROOT, 'manifests/siglip_shards/siglip_s*of*.csv'))):
        ep = cp[:-4] + '_emb.npy'
        with open(cp, encoding='utf-8') as f:
            rr = list(csv.DictReader(f))
        ee = np.load(ep)
        for r, e in zip(rr, ee):
            abs_to_emb[r['abs_path']] = e
    owi_cp = os.path.join(STAGE, 'manifests/owi_raw/siglip/siglip_s0of1.csv')
    owi_ep = owi_cp[:-4] + '_emb.npy'
    with open(owi_cp, encoding='utf-8') as f:
        rr = list(csv.DictReader(f))
    ee = np.load(owi_ep)
    for r, e in zip(rr, ee):
        abs_to_emb[r['abs_path']] = e

    embs = np.zeros((len(rows), 1152), dtype=np.float32)
    for i, r in enumerate(rows):
        e = abs_to_emb.get(r['abs_path'])
        if e is not None:
            embs[i] = e.astype(np.float32)
    embs /= np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8)

    axes = {
        'has_water_vs_land': {
            'pos': [
                'a photograph showing visible open sea water, ocean waves, harbor water, or wide river surface',
                'a maritime photograph with ships, boats, vessels, port cranes, or a bridge over visible water',
                'a coastal ocean or lake shoreline photograph where water covers a clear part of the frame',
            ],
            'neg': [
                'a foggy mountain hillside covered with forest trees, bushes, shrubs, and grass with no water',
                'trees, woods, forest, dirt trail, or grassy hill in mist without any ocean, sea, or river water',
                'a foggy highway road, city street, cars, or land buildings with no visible water surface',
                'a dense forest canopy or countryside field in fog with zero water and zero boats',
            ],
        },
        'upscaled_lowres_blur': {
            'pos': [
                'a blurry low-resolution thumbnail upscaled to a larger size with soft muddy pixelated edges',
                'a heavily compressed low-bitrate blurry video frame with mushy indistinct textures and JPEG artifacts',
                'an out-of-focus blurry poor-quality photograph lacking crisp pixel-level edge sharpness',
            ],
            'neg': [
                'a sharp high-definition native-resolution photograph with crisp fine wave ripples and boat details',
                'a crisp clean DSLR camera photograph in natural sea fog with sharp foreground edges',
                'a clear well-focused high-resolution photograph with zero upscaling blur or compression mush',
            ],
        },
        'true_fog_vs_clear_sky': {
            'pos': [
                'thick real sea fog where the ocean horizon fades away and distant ships dissolve into white mist',
                'heavy or moderate maritime haze obscuring boats, bridges, or coastline with reduced visibility',
            ],
            'neg': [
                'a crisp clear open ocean under a flat gray overcast sky with a sharp horizon line and crisp dark waves',
                'clear high-visibility daytime sea view with sharp distant cargo ship and crisp blue-green foreground waves',
            ],
        },
    }

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = AutoModel.from_pretrained(MODEL_DIR, torch_dtype=torch.float16).to(device).eval()
    logit_scale = model.logit_scale.exp().float().item()
    logit_bias = model.logit_bias.float().item() if hasattr(model, 'logit_bias') else 0.0

    img_t = torch.from_numpy(embs).to(device)
    out = {}
    with torch.no_grad():
        for name, spec in axes.items():
            pi = processor(text=spec['pos'], padding='max_length', truncation=True, return_tensors='pt').to(device)
            ni = processor(text=spec['neg'], padding='max_length', truncation=True, return_tensors='pt').to(device)
            with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                pf = F.normalize(model.get_text_features(**pi).float(), dim=-1)
                nf = F.normalize(model.get_text_features(**ni).float(), dim=-1)
            sp = (img_t @ pf.t()).mean(dim=1)
            sn = (img_t @ nf.t()).mean(dim=1)
            # Pairwise probability using SigLIP margin scaled cleanly (matching score_v2_siglip style)
            margin = (sp - sn) * logit_scale
            prob = torch.sigmoid(margin).cpu().numpy()
            out[name] = prob
    del model, img_t
    torch.cuda.empty_cache()
    return out


def make_sheet(items, out_path, title, cols=6, rows_n=6, tw=320, th=220):
    if not items:
        return
    pad, hdr, ch = 6, 34, 28
    n = min(len(items), cols * rows_n)
    rn = (n + cols - 1) // cols
    canvas = Image.new('RGB', (cols * (tw + pad) + pad, hdr + rn * (th + ch + pad) + pad), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), f'{title} ({n}/{len(items)})', fill=(240, 245, 250))
    for i in range(n):
        it = items[i]
        r_i, c_i = divmod(i, cols)
        x0 = pad + c_i * (tw + pad)
        y0 = hdr + r_i * (th + ch + pad)
        bgr = cv2.imread(it['path'])
        if bgr is not None:
            oh, ow = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            s = min(tw / ow, th / oh)
            nw, nh = max(1, int(ow * s)), max(1, int(oh * s))
            rs = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            canvas.paste(Image.fromarray(rs), (x0 + (tw - nw) // 2, y0 + (th - nh) // 2))
        draw.text((x0 + 2, y0 + th + 4), it['cap'][:48], fill=(215, 222, 232))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path, quality=90)


def main():
    t0 = time.time()
    all_rows = list(csv.DictReader(open(os.path.join(STAGE, 'manifests/all_candidates_v3.csv'), encoding='utf-8')))
    dec = json.load(open(os.path.join(STAGE, 'manifests/manual_screening_decisions.json'), encoding='utf-8'))

    # Score ALL user-marked + 01_keep_clean unmarked + 02_keep_cropped + 03a (1,133 rows) first!
    # Plus also score 03c & 03b1 ACCV2020? Actually scoring all 1,133 + 527 ACCV = 1,660 takes ~15s!
    target_rows = []
    for r in all_rows:
        b = r['v3_bucket']
        rel = r['v3_dst_rel']
        if (rel in dec) or b in ('01_keep_clean', '02_keep_cropped', '03_manual_review/a_suspect_synthetic_or_cgi'):
            target_rows.append(r)

    print(f'[refine] Scoring {len(target_rows)} user-screened/core candidates...', flush=True)
    sig_axes = compute_siglip_water_and_blur_axes(target_rows)

    tasks = []
    for i, r in enumerate(target_rows):
        dp = os.path.join(STAGE, r['v3_dst_rel'])
        ow = int(float(r.get('width') or 0))
        oh = int(float(r.get('height') or 0))
        tasks.append((i, dp, r['abs_path'], ow, oh))

    sharp_res = [None] * len(target_rows)
    with ProcessPoolExecutor(max_workers=6, initializer=_init_w) as pool:
        for res in pool.map(score_sharpness_one, tasks, chunksize=16):
            sharp_res[res['idx']] = res

    out_rows = []
    for i, r in enumerate(target_rows):
        sr = sharp_res[i]
        rel = r['v3_dst_rel']
        ud = dec.get(rel, 'unmarked')
        rec = {
            'v3_dst_rel': rel,
            'v3_bucket': r['v3_bucket'],
            'source': r['source'],
            'rel_path': r['rel_path'],
            'user_dec': ud,
            'width': r.get('width', ''),
            'height': r.get('height', ''),
            'fade_384': r.get('fade_384', ''),
            'musiq': r.get('musiq', ''),
            'v2_p_blur': r.get('v2_p_blur_lowq', ''),
            'v2_p_mar': r.get('v2_p_maritime', ''),
            'v2_p_fog': r.get('v2_p_real_fog', ''),
            'p_water_vs_land': round(float(sig_axes['has_water_vs_land'][i]), 4),
            'p_upscale_blur': round(float(sig_axes['upscaled_lowres_blur'][i]), 4),
            'p_true_fog': round(float(sig_axes['true_fog_vs_clear_sky'][i]), 4),
        }
        for k in ('orig_bpp', 'r95_top', 'r95_bot', 'hf_mid_top', 'vhf_mid_top', 'hf_mid_bot',
                  'reblur_top', 'reblur5_top', 'norm_lap_top', 'edge_width_score',
                  'lower_std', 'horizon_grad', 'sky_flat_frac'):
            rec[k] = sr[k]
        out_rows.append(rec)

    out_csv = os.path.join(STAGE, 'manifests/v3_refine_scores_1133.csv')
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    # Stats on user's 1,018 KEEP images
    keeps = [r for r in out_rows if r['user_dec'] == 'keep']
    drops = [r for r in out_rows if r['user_dec'] == 'drop']
    print(f'\n[stats] keeps={len(keeps)}, drops={len(drops)}, elapsed={time.time()-t0:.1f}s')

    def show_pct(label, arr):
        a = sorted(arr)
        n = len(a)
        print(f'  {label:<22s} p05={a[int(n*0.05)]:.3f} p10={a[int(n*0.10)]:.3f} p20={a[int(n*0.20)]:.3f} p50={a[int(n*0.50)]:.3f} p80={a[int(n*0.80)]:.3f}')

    print('\n== KEEP (ACCV2020) vs KEEP (Non-ACCV HD) vs USER DROP ==')
    k_accv = [r for r in keeps if r['source'] == 'owh_accv2020_hazy']
    k_hd = [r for r in keeps if r['source'] != 'owh_accv2020_hazy']
    print(f'  counts: k_accv={len(k_accv)}, k_hd={len(k_hd)}, drops={len(drops)}')
    for key in ('r95_top', 'edge_width_score', 'reblur_top', 'hf_mid_top', 'p_upscale_blur', 'p_water_vs_land', 'p_true_fog'):
        show_pct(f'accv.{key}', [float(r[key]) for r in k_accv])
        show_pct(f'hd.{key}', [float(r[key]) for r in k_hd])
        show_pct(f'drop.{key}', [float(r[key]) for r in drops])

    # Build calibration contact sheets purely inside user's 1,018 KEEP images!
    vdir = os.path.join(STAGE, 'visual_audits/refine_cal')
    os.makedirs(vdir, exist_ok=True)

    # Composite sharpness rank (lower = blurrier!) combining native edge-step, reblur_top, log(hf_mid_top), and SigLIP upscale_blur
    def blur_score(r):
        # higher = BLURRIER
        ew = float(r['edge_width_score'])       # ~0.32 blurry, ~0.55 sharp
        rb = float(r['reblur_top'])             # ~0.22 blurry, ~0.55 sharp
        r95 = float(r['r95_top'])               # ~0.35 blurry, ~0.85 sharp
        hf = math.log10(max(float(r['hf_mid_top']), 1e-5))  # -3.0 blurry, -1.0 sharp
        ps = float(r['p_upscale_blur'])         # 0.9 blurry, 0.1 sharp
        m = float(r['musiq'] or 50.0)
        return (
            -2.5 * (ew - 0.42) / 0.10
            - 2.0 * (rb - 0.35) / 0.10
            - 1.8 * (r95 - 0.55) / 0.15
            - 1.8 * (hf + 1.80) / 0.55
            + 2.2 * (ps - 0.50) / 0.30
            - 0.8 * (m - 48.0) / 10.0
        )

    for r in keeps:
        r['_bscore'] = blur_score(r)

    by_blur = sorted(keeps, key=lambda r: -r['_bscore'])
    make_sheet([{'path': os.path.join(STAGE, r['v3_dst_rel']),
                 'cap': f"{r['source'][:6]}/{os.path.basename(r['rel_path'])[:10]} bs={r['_bscore']:.1f} ew={r['edge_width_score']:.2f} r95={r['r95_top']:.2f} M={float(r['musiq']):.0f}"}
                for r in by_blur[:36]],
               os.path.join(vdir, 'B01_keep_blurriest_001_036.jpg'),
               'KEEP (1018) | Blurriest #1 - #36')
    make_sheet([{'path': os.path.join(STAGE, r['v3_dst_rel']),
                 'cap': f"{r['source'][:6]}/{os.path.basename(r['rel_path'])[:10]} bs={r['_bscore']:.1f} ew={r['edge_width_score']:.2f} r95={r['r95_top']:.2f} M={float(r['musiq']):.0f}"}
                for r in by_blur[36:72]],
               os.path.join(vdir, 'B02_keep_blurriest_037_072.jpg'),
               'KEEP (1018) | Blurriest #37 - #72')
    make_sheet([{'path': os.path.join(STAGE, r['v3_dst_rel']),
                 'cap': f"{r['source'][:6]}/{os.path.basename(r['rel_path'])[:10]} bs={r['_bscore']:.1f} ew={r['edge_width_score']:.2f} r95={r['r95_top']:.2f} M={float(r['musiq']):.0f}"}
                for r in by_blur[72:108]],
               os.path.join(vdir, 'B03_keep_blurriest_073_108.jpg'),
               'KEEP (1018) | Blurriest #73 - #108')
    make_sheet([{'path': os.path.join(STAGE, r['v3_dst_rel']),
                 'cap': f"{r['source'][:6]}/{os.path.basename(r['rel_path'])[:10]} bs={r['_bscore']:.1f} ew={r['edge_width_score']:.2f} r95={r['r95_top']:.2f} M={float(r['musiq']):.0f}"}
                for r in by_blur[120:156]],
               os.path.join(vdir, 'B04_keep_blurriest_121_156.jpg'),
               'KEEP (1018) | Blurriest #121 - #156')
    make_sheet([{'path': os.path.join(STAGE, r['v3_dst_rel']),
                 'cap': f"{r['source'][:6]}/{os.path.basename(r['rel_path'])[:10]} bs={r['_bscore']:.1f} ew={r['edge_width_score']:.2f} r95={r['r95_top']:.2f} M={float(r['musiq']):.0f}"}
                for r in by_blur[180:216]],
               os.path.join(vdir, 'B05_keep_blurriest_181_216.jpg'),
               'KEEP (1018) | Blurriest #181 - #216')

    by_land = sorted(keeps, key=lambda r: float(r['p_water_vs_land']))
    make_sheet([{'path': os.path.join(STAGE, r['v3_dst_rel']),
                 'cap': f"{r['source'][:6]}/{os.path.basename(r['rel_path'])[:12]} pw={r['p_water_vs_land']:.3f} F={float(r['fade_384']):.2f}"}
                for r in by_land[:36]],
               os.path.join(vdir, 'W01_keep_lowest_water_001_036.jpg'),
               'KEEP (1018) | Lowest water-vs-mountain/land #1 - #36')

    print(f'[done] Saved {out_csv} and 6 calibration sheets -> {vdir}', flush=True)


if __name__ == '__main__':
    main()
