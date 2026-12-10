#!/usr/bin/env python3
"""V4 Comprehensive Forensic Watermark & Synthetic-Fog Scanner.

Scans ALL currently usable images (chosen + clean = 4,465) in MaritimeRealHazy_V3_Staging:
  1. CPU pixel-level synthetic-fog / uniform-white-lift / blue-sky / color-stamp / border forensics
     on the ACTUAL materialized file (`final_dst_rel`).
  2. Multi-view SigLIP-SO400M-384 scoring (GPU, fp16):
       - View A: Cached 1152d full-image embeddings (9 targeted forensic axes).
       - View B: Live CLAHE-enhanced `final_dst_rel` (384x384) for hollow/translucent stock watermarks
                 and post-crop verification.
       - View C: Live bottom-corners undistorted 2-row mosaic (bottom-left 50%x20% + bottom-right 50%x20%)
                 for cursive photographer signatures, credits, URLs, logos, and camera date stamps.
       - View D: Live top-corners undistorted 2-row mosaic (top-left 50%x16% + top-right 50%x16%)
                 for CCTV timestamps, camera overlays, and top logos.
  3. Low-threshold multi-preprocessed RapidOCR (raw + hp_signed + bot18% 2x [+ top15% 2x])
     on a wide risk union covering all `chosen`, all non-fake `foggy_shipinsseg`, all small web
     sources, and all high-risk `clean` candidates (~2,000+ images).

Saves:
  - manifests/v4_forensic_wm_synth_4465.csv
  - manifests/v4_forensic_summary.json
"""
import csv
import glob
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoProcessor

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

STAGE = '/home/xieyuhang/Learn/BasicSR/datasets/MaritimeRealHazy_V3_Staging'
V2_ROOT = '/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2'
MODEL_DIR = '/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/siglip_so400m_384'
IN_CSV = os.path.join(STAGE, 'manifests/all_candidates_final_3folders.csv')
OUT_CSV = os.path.join(STAGE, 'manifests/v4_forensic_wm_synth_4465.csv')
OUT_JSON = os.path.join(STAGE, 'manifests/v4_forensic_summary.json')

KNOWN_FAKE_FOGGY_PREFIXES = (
    'train__fog-dsc_',
    'train__fog-img_',
    'train__fog-vl',
    'train__fog-shenghai168',
    'fog-dsc_',
    'fog-img_',
    'fog-vl',
    'fog-shenghai168',
)

SMALL_WEB_SOURCES = {
    'foggy_shipinsseg_realfog',
    'marine_obj_insseg',
    'marishipinsseg',
    'small_shipinsseg',
    'ots_sea_clean',
    'ots_sea_real',
    'mcships_lite',
    'owh_accv2020_natural_test',
    'modd2_keyframes',
    'seaships7000',
    'shore_livecams',
}

STOCK_FUZZY_PATTERNS = [
    r'dream\s*st[il1]m',
    r'dreamtime',
    r'd[er]{1,2}gn[mn]t',
    r'rgnm[yj]',
    r'gnmtim',
    r'shutt?er',
    r'getty',
    r'alamy',
    r'istock',
    r'123rf',
    r'depositph',
    r'vecteezy',
    r'bigstock',
    r'canstock',
    r'fotolia',
    r'adobestock',
    r'stockphoto',
    r'thinkstock',
    r'pond5',
    r'quanjing',
    r'nipic',
    r'58pic',
    r'tuchong',
    r'hellorf',
    r'paixin',
    r'veer\.com',
    r'vcg\.com',
    r'visualchina',
    r'shipspot',
    r'marinetraffic',
    r'vesselfinder',
    r'flickr',
    r'panoramio',
    r'pinterest',
    r'weibo',
    r'photo\s*by',
    r'copyright',
    r'all\s*rights',
    r'www\.[a-z0-9]{2,}',
    r'[a-z0-9]{2,}\.(com|net|org|cn|ru|de|uk|fr|jp|co)\b',
    r'http[s]?://',
    r'©',
]
STOCK_RE = re.compile('|'.join(STOCK_FUZZY_PATTERNS), re.IGNORECASE)
DATE_RE = re.compile(
    r'(\b(?:19|20)\d{2}[\s./-](?:0?[1-9]|1[0-2])[\s./-](?:0?[1-9]|[12]\d|3[01])\b'
    r'|\b(?:0?[1-9]|[12]\d|3[01])[./-](?:0?[1-9]|1[0-2])[./-](?:19|20)\d{2}\b'
    r'|\b\d{2}:\d{2}:\d{2}\b'
    r'|\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'
    r"|'\d{2}\s+\d{1,2}\s+\d{1,2}\b)"
)


def _init_cpu_worker():
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)


def _detect_corner_color_stamp(bgr):
    """Detect small bright digital orange/red/yellow/cyan/lime camera date stamp or credit in 4 corners."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    b_ch = bgr[:, :, 0].astype(np.int16)
    g_ch = bgr[:, :, 1].astype(np.int16)
    r_ch = bgr[:, :, 2].astype(np.int16)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    ry = max(24, int(round(h * 0.14)))
    rx = max(60, int(round(w * 0.36)))
    rois = [
        ('br', h - ry, h, w - rx, w),
        ('bl', h - ry, h, 0, rx),
        ('tr', 0, ry, w - rx, w),
        ('tl', 0, ry, 0, rx),
    ]
    best_score = 0
    best_corner = ''
    best_y_frac = 0.0
    max_char_h = max(14, int(round(h * 0.068)))
    min_char_h = max(4, int(round(h * 0.010)))
    max_char_w = max(14, int(round(w * 0.045)))

    for cname, y0, y1, x0, x1 in rois:
        ps = s_ch[y0:y1, x0:x1]
        if float(np.median(ps)) > 68.0:
            continue
        pv = v_ch[y0:y1, x0:x1]
        pr = r_ch[y0:y1, x0:x1]
        pg = g_ch[y0:y1, x0:x1]
        pb = b_ch[y0:y1, x0:x1]
        # Bright orange/red/yellow digital LED stamp (or vivid cyan/green)
        warm = (ps >= 125) & (pv >= 140) & ((pr - pb) >= 65) & (pr >= 150)
        mask = warm.astype(np.uint8)
        frac = float(mask.mean())
        if frac < 0.0004 or frac > 0.12:
            continue
        nlab, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        chars = []
        for lb in range(1, nlab):
            cw = int(stats[lb, cv2.CC_STAT_WIDTH])
            ch = int(stats[lb, cv2.CC_STAT_HEIGHT])
            area = int(stats[lb, cv2.CC_STAT_AREA])
            if min_char_h <= ch <= max_char_h and 1 <= cw <= max_char_w and area >= 4:
                fill = area / float(max(cw * ch, 1))
                if fill <= 0.88:
                    chars.append((float(cents[lb, 0]), float(cents[lb, 1]), ch, int(stats[lb, cv2.CC_STAT_TOP]), int(stats[lb, cv2.CC_STAT_TOP] + ch)))
        if len(chars) < 4:
            continue
        # Cluster vertically by y center tolerance
        tol = max(4.0, h * 0.018)
        for i in range(len(chars)):
            cy = chars[i][1]
            ch_i = chars[i][2]
            band = [c for c in chars if abs(c[1] - cy) <= tol and 0.45 * ch_i <= c[2] <= 2.1 * ch_i]
            if len(band) >= 4:
                xs = sorted(c[0] for c in band)
                span_x = xs[-1] - xs[0]
                if span_x >= max(18.0, w * 0.04) and span_x <= w * 0.34:
                    # Check compactness (not huge gaps)
                    sc = len(band)
                    if sc > best_score:
                        best_score = sc
                        best_corner = cname
                        if cname.startswith('b'):
                            top_y = min(c[3] for c in band) + y0
                            best_y_frac = round(max(0.0, (h - top_y) / float(h)), 4)
                        else:
                            bot_y = max(c[4] for c in band) + y0
                            best_y_frac = round(max(0.0, bot_y / float(h)), 4)
    return best_score, best_corner, best_y_frac


def _residual_border(gray):
    """Detect solid black or pure-white frame strip still sitting on edges."""
    h, w = gray.shape
    max_tb = max(2, int(h * 0.12))
    max_lr = max(2, int(w * 0.12))

    def scan_rows(rng):
        cnt = 0
        for r in rng:
            row = gray[r, :]
            m = float(row.mean())
            s = float(row.std())
            if (m <= 10.0 and s <= 5.0) or (m >= 249.0 and s <= 3.5):
                cnt += 1
            else:
                break
        return round(cnt / float(h), 4)

    def scan_cols(rng):
        cnt = 0
        for c in rng:
            col = gray[:, c]
            m = float(col.mean())
            s = float(col.std())
            if (m <= 10.0 and s <= 5.0) or (m >= 249.0 and s <= 3.5):
                cnt += 1
            else:
                break
        return round(cnt / float(w), 4)

    return (
        scan_rows(range(0, max_tb)),
        scan_rows(range(h - 1, h - 1 - max_tb, -1)),
        scan_cols(range(0, max_lr)),
        scan_cols(range(w - 1, w - 1 - max_lr, -1)),
    )


def score_pixel_one(task):
    idx, fpath, source, rel_base = task
    out = {'idx': idx, 'pix_ok': 0}
    try:
        bgr = cv2.imread(fpath, cv2.IMREAD_COLOR)
        if bgr is None or bgr.ndim != 3:
            return out
        h, w = bgr.shape[:2]
        out['cur_w'] = w
        out['cur_h'] = h
        out['cur_min_side'] = min(w, h)

        # Known fake foggy_shipinsseg prefix check
        bl = rel_base.lower()
        is_fake_pref = 1 if (source == 'foggy_shipinsseg_realfog' and any(bl.startswith(p) for p in KNOWN_FAKE_FOGGY_PREFIXES)) else 0
        out['is_known_fake_foggy_prefix'] = is_fake_pref

        # Downsample very large images (>1280 long side) ONLY for histogram/percentile speed (exact for <=1280)
        if max(h, w) > 1280:
            sc = 1280.0 / max(h, w)
            sbgr = cv2.resize(bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
        else:
            sbgr = bgr

        b = sbgr[:, :, 0]
        g = sbgr[:, :, 1]
        r = sbgr[:, :, 2]
        gray = cv2.cvtColor(sbgr, cv2.COLOR_BGR2GRAY)
        min_ch = np.minimum(np.minimum(b, g), r)
        max_ch = np.maximum(np.maximum(b, g), r)

        sh, sw = gray.shape
        n_pix = float(sh * sw)

        def first_nz(arr, frac=0.0005):
            hist = np.bincount(arr.ravel(), minlength=256)
            cs = np.cumsum(hist)
            return int(np.searchsorted(cs, max(1.0, frac * n_pix)))

        fnz_b = first_nz(b)
        fnz_g = first_nz(g)
        fnz_r = first_nz(r)

        lp = np.percentile(gray, [0.5, 1, 2, 5, 50, 95, 99])
        mp = np.percentile(min_ch, [0.5, 1, 5])

        bot = gray[int(sh * 0.75):, :]
        bp = np.percentile(bot, [1, 2, 50])
        gx = cv2.Sobel(bot, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(bot, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx * gx + gy * gy)
        bot_grad_p90 = float(np.percentile(gmag, 90))

        mid = gray[int(sh * 0.25):int(sh * 0.75), :]
        mid_p01 = float(np.percentile(mid, 1))

        # Top 50% sunny blue sky check
        th = max(1, int(sh * 0.50))
        tb = b[:th, :].astype(np.int16)
        tg = g[:th, :].astype(np.int16)
        tr = r[:th, :].astype(np.int16)
        blue_sky = ((tb - tr) >= 18) & (tb >= 160) & ((tb - tg) >= 4)
        deep_blue = ((tb - tr) >= 32) & (tb >= 140) & ((tb - tg) >= 8)
        bright_cloud = gray[:max(1, int(sh * 0.45)), :] >= 245

        ch_diff = (max_ch - min_ch)
        rgb_diff_p95 = float(np.percentile(ch_diff, 95))
        rm, gm, bm = float(r.mean()), float(g.mean()), float(b.mean())
        rgb_cast_max = max(abs(rm - gm), abs(gm - bm), abs(rm - bm))

        sat254_any = float((max_ch >= 254).mean())
        sat254_all = float((min_ch >= 254).mean())
        sat250_all = float((min_ch >= 250).mean())

        # Low-end clipped/lifted histogram indicator (exact signature of I = (1-a)J + a*255)
        out.update({
            'pix_ok': 1,
            'min_all': int(sbgr.min()),
            'fnz_min': min(fnz_r, fnz_g, fnz_b),
            'fnz_r': fnz_r,
            'fnz_g': fnz_g,
            'fnz_b': fnz_b,
            'min_ch_p005': round(float(mp[0]), 2),
            'min_ch_p01': round(float(mp[1]), 2),
            'min_ch_p05': round(float(mp[2]), 2),
            'g_p005': round(float(lp[0]), 2),
            'g_p01': round(float(lp[1]), 2),
            'g_p02': round(float(lp[2]), 2),
            'g_p05': round(float(lp[3]), 2),
            'g_p50': round(float(lp[4]), 2),
            'g_p95': round(float(lp[5]), 2),
            'g_p99': round(float(lp[6]), 2),
            'g_dyn_99_01': round(float(lp[6] - lp[1]), 2),
            'sat254_any': round(sat254_any, 5),
            'sat254_all': round(sat254_all, 5),
            'sat250_all': round(sat250_all, 5),
            'bot25_p01': round(float(bp[0]), 2),
            'bot25_p02': round(float(bp[1]), 2),
            'bot25_p50': round(float(bp[2]), 2),
            'bot25_grad_p90': round(bot_grad_p90, 2),
            'mid_p01': round(mid_p01, 2),
            'blue_sky_frac': round(float(blue_sky.mean()), 5),
            'deep_blue_sky_frac': round(float(deep_blue.mean()), 5),
            'bright_cloud_frac': round(float(bright_cloud.mean()), 5),
            'rgb_diff_p95': round(rgb_diff_p95, 2),
            'rgb_cast_max': round(rgb_cast_max, 2),
        })

        # Detect colored corner stamp on native resolution (fast on small corner ROIs)
        st_sc, st_cor, st_yf = _detect_corner_color_stamp(bgr)
        out['stamp_score'] = st_sc
        out['stamp_corner'] = st_cor
        out['stamp_y_frac'] = st_yf

        # Detect thin residual frame border
        rt, rb, rl, rr = _residual_border(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        out['res_bar_top'] = rt
        out['res_bar_bot'] = rb
        out['res_bar_left'] = rl
        out['res_bar_right'] = rr
        return out
    except Exception:
        return out


class MultiViewDataset(Dataset):
    """Produces 3 uint8 RGB 384x384 tensors per image:
       - clahe_full: CLAHE contrast-boosted L channel (makes hollow stock watermarks pop!)
       - bot_corners: bottom-left (50%Wx20%H) stacked over bottom-right (50%Wx20%H)
       - top_corners: top-left (50%Wx16%H) stacked over top-right (50%Wx16%H)
    """
    def __init__(self, fpaths):
        self.fpaths = fpaths

    def __len__(self):
        return len(self.fpaths)

    def _to_norm_tensor(self, rgb_u8):
        # SigLIP-SO400M-384 uses rescale 1/255, mean=0.5, std=0.5
        t = torch.from_numpy(rgb_u8).permute(2, 0, 1).float()
        return t.mul_(1.0 / 127.5).sub_(1.0)

    def __getitem__(self, idx):
        cv2.setNumThreads(0)
        p = self.fpaths[idx]
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            z = torch.zeros((3, 384, 384), dtype=torch.float32)
            return idx, z, z, z
        h, w = bgr.shape[:2]

        # 1. CLAHE boosted full image (for faint hollow stock watermarks across frame)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=5.5, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        lab_eq = cv2.merge((l_eq, a_ch, b_ch))
        bgr_eq = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
        rgb_eq = cv2.cvtColor(cv2.resize(bgr_eq, (384, 384), interpolation=cv2.INTER_AREA if max(h, w) > 384 else cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)

        # Mild CLAHE for corner readability
        rgb_raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        clahe_c = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 6))

        def prep_strip(crop_rgb):
            ch, cw = crop_rgb.shape[:2]
            if ch < 2 or cw < 2:
                return np.zeros((192, 384, 3), dtype=np.uint8)
            cl = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB)
            cl[:, :, 0] = (0.5 * cl[:, :, 0].astype(np.float32) + 0.5 * clahe_c.apply(cl[:, :, 0]).astype(np.float32)).astype(np.uint8)
            cr = cv2.cvtColor(cl, cv2.COLOR_LAB2RGB)
            interp = cv2.INTER_CUBIC if cw < 384 else cv2.INTER_AREA
            return cv2.resize(cr, (384, 192), interpolation=interp)

        # 2. Bottom corners (left 50% x bot 20% stacked over right 50% x bot 20%)
        by0 = max(0, int(round(h * 0.80)))
        hx = max(1, w // 2)
        bl = prep_strip(rgb_raw[by0:h, 0:hx])
        br = prep_strip(rgb_raw[by0:h, w - hx:w])
        bot_mosaic = np.vstack([bl, br])

        # 3. Top corners (left 50% x top 16% stacked over right 50% x top 16%)
        ty1 = min(h, max(4, int(round(h * 0.16))))
        tl = prep_strip(rgb_raw[0:ty1, 0:hx])
        tr = prep_strip(rgb_raw[0:ty1, w - hx:w])
        top_mosaic = np.vstack([tl, tr])

        return (
            idx,
            self._to_norm_tensor(rgb_eq),
            self._to_norm_tensor(bot_mosaic),
            self._to_norm_tensor(top_mosaic),
        )


def compute_siglip_forensics(rows, fpaths, device_str='cuda:0'):
    t0 = time.time()
    print(f'[siglip] Loading model on {device_str}...', flush=True)
    device = torch.device(device_str if torch.cuda.is_available() else 'cpu')
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = AutoModel.from_pretrained(MODEL_DIR, torch_dtype=torch.float16).to(device).eval()

    def enc_axis(pos_list, neg_list):
        with torch.no_grad():
            pi = processor(text=pos_list, padding='max_length', truncation=True, return_tensors='pt').to(device)
            ni = processor(text=neg_list, padding='max_length', truncation=True, return_tensors='pt').to(device)
            with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                pf = F.normalize(model.get_text_features(**pi).float(), dim=-1)
                nf = F.normalize(model.get_text_features(**ni).float(), dim=-1)
        return pf, nf

    def score_emb(emb_t, pf, nf, scale=28.0):
        # Compute both mean margin and max-pos-vs-mean-neg margin (max catches specific agency!)
        sp_mat = emb_t @ pf.t()
        sn_mat = emb_t @ nf.t()
        m_mean = (sp_mat.mean(dim=1) - sn_mat.mean(dim=1))
        m_top = (sp_mat.max(dim=1).values - sn_mat.mean(dim=1))
        m = 0.65 * m_mean + 0.35 * m_top
        p = torch.sigmoid(m * scale)
        return m.cpu().numpy(), p.cpu().numpy()

    axes_full = {
        'stock_wm': (
            [
                'a stock photograph with a faint hollow semi-transparent white outline watermark text across the center',
                'a preview image watermarked with dreamstime, shutterstock, gettyimages, alamy, istockphoto, or 123rf logo',
                'a photograph stamped with translucent copyright text, repeating grid watermark, or diagonal agency letters',
                'a stock photo containing faded ghosted white letters overlaid across the middle of the sky or water',
            ],
            [
                'a completely clean unwatermarked original photograph with zero overlaid text, logos, or stock watermarks',
                'a pure natural maritime sea fog photograph with smooth clean sky and water and no transparent text overlay',
                'an original DSLR camera photograph free of any copyright watermark, stamp, or agency lettering',
            ],
        ),
        'corner_sig': (
            [
                'a photograph with a photographer cursive signature, copyright credit line, or website URL in the corner',
                'a photo showing a digital camera orange, yellow, or red date timestamp like 2007 04 27 in the bottom corner',
                'a surveillance camera screenshot with white timestamp text, date, clock, IP address, or channel label overlay',
                'a web photo with a watermark logo, badge, shipspotting credit, or name text printed along the bottom edge',
            ],
            [
                'a completely clean borderless photograph with empty corners and zero text, signature, logo, or date stamp',
                'a clean ocean photograph with only natural waves and foggy sky at all edges and corners',
            ],
        ),
        'overexp_veil': (
            [
                'an artificially brightened overexposed washed-out sunny clear photo with a flat milky white veil overlay',
                'a clear blue-sky daylight photograph made hazy by raising black levels, gamma lift, or adding uniform white brightness',
                'a fake foggy photo where sunny blue sky, sharp cumulus clouds, and close foreground dark ship hull are uniformly faded pale white',
                'a severely overexposed blown-out white photograph with faded shadows and clipped bright highlights',
            ],
            [
                'an authentic overcast natural sea fog photograph where nearby water and foreground hull stay dark while distant horizon fades gradually into gray mist',
                'genuine atmospheric marine fog captured on camera with realistic depth-dependent visibility attenuation and dark foreground tones',
                'real misty ocean weather under overcast gray sky with natural exposure and rich shadow depth in the foreground',
            ],
        ),
        'synth_fog': (
            [
                'a photograph with fake synthetic computer-generated fog, Photoshop white mist brush, or artificial haze filter',
                'a clear daylight coastal photo edited with a uniform gray-white transparency filter to simulate fake fog',
                'an unnaturally washed-out edited image with lifted gray blacks and artificial hazy overlay',
            ],
            [
                'a real unedited natural photograph of genuine atmospheric ocean fog and marine mist',
                'an authentic raw camera photo taken in true heavy or moderate sea fog with natural visibility fade',
            ],
        ),
        'clear_nofog': (
            [
                'a crystal clear bright sunny daylight ocean photograph under blue sky with sharp crisp distant horizon and no fog',
                'a crisp high-visibility sunny maritime photograph showing sharp distant ships, bright sun shadows, and clear blue water',
            ],
            [
                'a foggy hazy ocean photograph where mist obscures distant ships, coastline, and horizon line',
                'a misty low-visibility maritime scene shrouded in real atmospheric sea fog or haze',
            ],
        ),
        'smoke_nonfog': (
            [
                'a naval warship or military boat laying a dense white artificial smoke screen plume over the ocean',
                'a ship chimney or factory emitting a thick dark or white exhaust smoke plume or steam cloud',
                'a fire with billowing smoke clouds, fireworks smoke, waterfall spray, or volcano steam rather than natural fog',
            ],
            [
                'natural calm atmospheric sea fog evenly enveloping the horizon, open ocean, and distant vessels',
                'uniform real marine mist spreading across coastal harbor water and sky with no localized smoke plume',
            ],
        ),
        'art_cgi': (
            [
                'an oil painting, watercolor painting, charcoal sketch, or vintage maritime artwork of sailing ships in fog',
                'a 3D CGI computer-generated render, video game screenshot, digital illustration, or anime sea scene',
                'a photo collage, split-screen diptych, picture frame mockup, or photograph of a computer monitor screen',
            ],
            [
                'a genuine real-world camera photograph captured outdoors on a real ocean, harbor, or river',
                'an authentic unstyled documentary photograph of real modern ships and water in fog',
            ],
        ),
        'rain_lens': (
            [
                'a photograph ruined by raindrops, water droplets, smeared wet condensation, or grime stuck on the camera lens or window glass',
                'heavy falling rain streaks pouring across the image taken through a wet rainy windshield with wiper blade',
            ],
            [
                'a clean dry camera lens photograph of sea fog with zero water droplets, no glass smudges, and no rain streaks',
            ],
        ),
        'no_water_land': (
            [
                'a foggy forest, hillside trees, grassy meadow, mountain road, city street, or building with no ocean, river, or lake water',
                'pure land landscape in mist showing only soil, bushes, trees, highway, or cars and zero water surface',
            ],
            [
                'a maritime photograph clearly showing open ocean water, sea waves, harbor, river, lake, ships, or bridge over water',
            ],
        ),
    }

    axes_corner = {
        'corner_text_wm': (
            [
                'cropped image corners containing printed text, photographer cursive signature, copyright symbol, or name credit',
                'cropped image corners showing digital camera orange yellow or red date numbers like 2007 04 27 or 14/05/2006',
                'cropped image corners with white surveillance CCTV timestamp clock text, IP address, or channel name',
                'cropped image corners featuring a website URL, watermark logo, emblem icon, brand badge, or colored stamp',
            ],
            [
                'empty natural ocean water waves, ripple texture, or smooth foggy gray sky with zero text, letters, numbers, or logos',
                'clean photographic corners showing only water, shore, pier, boat deck, or plain fog without any printed writing or symbols',
            ],
        ),
    }

    encoded_full = {k: enc_axis(v[0], v[1]) for k, v in axes_full.items()}
    encoded_corner = {k: enc_axis(v[0], v[1]) for k, v in axes_corner.items()}

    # View A: Cached 1152d full-image embeddings
    print('[siglip] View A: Loading cached 1152d embeddings...', flush=True)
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

    n = len(rows)
    embs_cached = np.zeros((n, 1152), dtype=np.float32)
    miss = 0
    for i, r in enumerate(rows):
        e = abs_to_emb.get(r['abs_path'])
        if e is not None:
            embs_cached[i] = e.astype(np.float32)
        else:
            miss += 1
    embs_cached /= np.maximum(np.linalg.norm(embs_cached, axis=1, keepdims=True), 1e-8)
    print(f'[siglip] View A loaded ({n - miss}/{n} matched, {time.time() - t0:.1f}s)', flush=True)

    res = {}
    img_t = torch.from_numpy(embs_cached).to(device)
    for k, (pf, nf) in encoded_full.items():
        m, p = score_emb(img_t, pf, nf)
        res[f'm_c_{k}'] = m
        res[f'p_c_{k}'] = p
    del img_t
    torch.cuda.empty_cache()

    # View B, C, D: Live multi-view embeddings on ACTUAL final_dst_rel files!
    print(f'[siglip] Views B/C/D: Live inference on {n} actual final_dst_rel images...', flush=True)
    ds = MultiViewDataset(fpaths)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=8, pin_memory=True, prefetch_factor=2)

    emb_clahe = np.zeros((n, 1152), dtype=np.float16)
    emb_bot = np.zeros((n, 1152), dtype=np.float16)
    emb_top = np.zeros((n, 1152), dtype=np.float16)

    done = 0
    t_live = time.time()
    with torch.no_grad():
        for idxs, t_cl, t_bt, t_tp in dl:
            idxs_np = idxs.numpy()
            with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                fc = F.normalize(model.get_image_features(pixel_values=t_cl.to(device, non_blocking=True)).float(), dim=-1)
                fb = F.normalize(model.get_image_features(pixel_values=t_bt.to(device, non_blocking=True)).float(), dim=-1)
                ft = F.normalize(model.get_image_features(pixel_values=t_tp.to(device, non_blocking=True)).float(), dim=-1)
            emb_clahe[idxs_np] = fc.half().cpu().numpy()
            emb_bot[idxs_np] = fb.half().cpu().numpy()
            emb_top[idxs_np] = ft.half().cpu().numpy()
            done += len(idxs_np)
            if done % 1200 < 48 or done == n:
                print(f'  [live-siglip] {done}/{n} ({time.time() - t_live:.1f}s)', flush=True)

    # Score View B (CLAHE full actual file)
    ec_t = torch.from_numpy(emb_clahe.astype(np.float32)).to(device)
    for k in ('stock_wm', 'corner_sig', 'rain_lens', 'art_cgi'):
        pf, nf = encoded_full[k]
        m, p = score_emb(ec_t, pf, nf)
        res[f'm_cl_{k}'] = m
        res[f'p_cl_{k}'] = p
    del ec_t

    # Score View C (Bottom corners) & View D (Top corners)
    pf_c, nf_c = encoded_corner['corner_text_wm']
    pf_s, nf_s = encoded_full['corner_sig']
    eb_t = torch.from_numpy(emb_bot.astype(np.float32)).to(device)
    mb1, pb1 = score_emb(eb_t, pf_c, nf_c)
    mb2, _ = score_emb(eb_t, pf_s, nf_s)
    res['m_bot_wm'] = 0.65 * mb1 + 0.35 * mb2
    res['p_bot_wm'] = 1.0 / (1.0 + np.exp(-res['m_bot_wm'] * 28.0))
    del eb_t

    et_t = torch.from_numpy(emb_top.astype(np.float32)).to(device)
    mt1, _ = score_emb(et_t, pf_c, nf_c)
    mt2, _ = score_emb(et_t, pf_s, nf_s)
    res['m_top_wm'] = 0.65 * mt1 + 0.35 * mt2
    res['p_top_wm'] = 1.0 / (1.0 + np.exp(-res['m_top_wm'] * 28.0))
    del et_t

    del model
    torch.cuda.empty_cache()
    print(f'[siglip] All 4 views finished in {time.time() - t0:.1f}s', flush=True)
    return res


# Global per-worker RapidOCR instance
_W_OCR = None


def _init_ocr_worker():
    global _W_OCR
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    from rapidocr_onnxruntime import RapidOCR
    _W_OCR = RapidOCR(
        det_box_thresh=0.25,
        det_thresh=0.25,
        det_unclip_ratio=1.7,
        text_score=0.38,
        det_limit_side_len=736,
        det_limit_type='max',
        use_angle_cls=False,
        intra_op_num_threads=1,
        inter_op_num_threads=1,
    )


def _box_to_norm(box, w, h):
    xs = [pt[0] for pt in box]
    ys = [pt[1] for pt in box]
    return (
        max(0.0, min(xs) / float(w)),
        max(0.0, min(ys) / float(h)),
        min(1.0, max(xs) / float(w)),
        min(1.0, max(ys) / float(h)),
    )


def _overlaps_ship(nb, ship_boxes):
    """True if normalized OCR box sits largely inside a detected ship box (hull lettering)."""
    if not ship_boxes:
        return False
    x0, y0, x1, y1 = nb
    ba = max((x1 - x0) * (y1 - y0), 1e-8)
    for sb in ship_boxes:
        ix0 = max(x0, sb[0])
        iy0 = max(y0, sb[1])
        ix1 = min(x1, sb[2])
        iy1 = min(y1, sb[3])
        if ix1 > ix0 and iy1 > iy0:
            inter = (ix1 - ix0) * (iy1 - iy0)
            if inter / ba >= 0.55:
                return True
    return False


def _clean_alnum_len(txt):
    return len(re.sub(r'[^0-9A-Za-z\u4e00-\u9fff©]', '', txt))


def run_ocr_one(task):
    idx, fpath, do_top, ship_boxes_json, orig_w, orig_h, crop_t, crop_b, crop_l, crop_r = task
    out = {
        'idx': idx,
        'v4_ocr_ran': 1,
        'v4_ocr_ctr_cnt': 0,
        'v4_ocr_ctr_kw': 0,
        'v4_ocr_ctr_texts': '',
        'v4_ocr_ctr_max_sc': 0.0,
        'v4_ocr_bot_cnt': 0,
        'v4_ocr_bot_kw': 0,
        'v4_ocr_bot_texts': '',
        'v4_ocr_bot_crop_need': 0.0,
        'v4_ocr_top_cnt': 0,
        'v4_ocr_top_kw': 0,
        'v4_ocr_top_texts': '',
        'v4_ocr_top_crop_need': 0.0,
        'v4_ocr_side_cnt': 0,
        'v4_ocr_hull_ign': 0,
    }
    try:
        bgr = cv2.imread(fpath, cv2.IMREAD_COLOR)
        if bgr is None:
            return out
        h, w = bgr.shape[:2]

        # Transform original YOLO ship boxes into cropped normalized coords
        ship_boxes = []
        if ship_boxes_json and orig_w > 0 and orig_h > 0:
            try:
                raw_sb = json.loads(ship_boxes_json)
                cw_span = max(1e-4, 1.0 - crop_l - crop_r)
                ch_span = max(1e-4, 1.0 - crop_t - crop_b)
                for b in raw_sb:
                    if isinstance(b, (list, tuple)) and len(b) >= 4:
                        sx0, sy0, sx1, sy1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                        if sx1 > 1.5 or sy1 > 1.5:
                            sx0 /= orig_w
                            sx1 /= orig_w
                            sy0 /= orig_h
                            sy1 /= orig_h
                        nx0 = max(0.0, (sx0 - crop_l) / cw_span)
                        nx1 = min(1.0, (sx1 - crop_l) / cw_span)
                        ny0 = max(0.0, (sy0 - crop_t) / ch_span)
                        ny1 = min(1.0, (sy1 - crop_t) / ch_span)
                        if nx1 > nx0 and ny1 > ny0:
                            ship_boxes.append((nx0, ny0, nx1, ny1))
            except Exception:
                ship_boxes = []

        # Resize full pass if > 768 for fast DBNet
        if max(h, w) > 768:
            sc_f = 768.0 / max(h, w)
            fbgr = cv2.resize(bgr, (int(round(w * sc_f)), int(round(h * sc_f))), interpolation=cv2.INTER_AREA)
        else:
            fbgr = bgr
        fh, fw = fbgr.shape[:2]

        # Pass 1: raw full
        hits = []  # (src_tag, nb, txt, sc)
        r_raw, _ = _W_OCR(fbgr)
        if r_raw:
            for box, txt, sc in r_raw:
                t = str(txt).strip()
                if _clean_alnum_len(t) >= 3:
                    hits.append(('raw', _box_to_norm(box, fw, fh), t, float(sc)))

        # Pass 2: high-pass signed stretched full (turns hollow white-outline dreamstime into readable text!)
        gray = cv2.cvtColor(fbgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        sigma = max(4.0, min(fh, fw) / 90.0)
        hp = gray - cv2.GaussianBlur(gray, (0, 0), sigma)
        sd = float(np.std(hp)) + 1e-5
        hp_u8 = np.clip(128.0 + hp * (55.0 / sd), 0, 255).astype(np.uint8)
        hp_bgr = cv2.cvtColor(hp_u8, cv2.COLOR_GRAY2BGR)
        r_hp, _ = _W_OCR(hp_bgr)
        if r_hp:
            for box, txt, sc in r_hp:
                t = str(txt).strip()
                if _clean_alnum_len(t) >= 3:
                    hits.append(('hp', _box_to_norm(box, fw, fh), t, float(sc)))

        # Pass 3: bottom 18% strip (capped width <= 896 with white padding if ultra-thin -> ~80ms!)
        by0 = int(round(h * 0.82))
        bot = bgr[by0:h, :]
        bh, bw = bot.shape[:2]
        if bh >= 16 and bw >= 64:
            target_w = min(896, max(bw, 640))
            bsc = target_w / float(bw)
            bot_rs = cv2.resize(bot, (int(round(bw * bsc)), max(64, int(round(bh * bsc)))), interpolation=cv2.INTER_CUBIC if bsc > 1.0 else cv2.INTER_AREA)
            rbh, rbw = bot_rs.shape[:2]
            r_bt, _ = _W_OCR(bot_rs)
            if r_bt:
                for box, txt, sc in r_bt:
                    t = str(txt).strip()
                    if _clean_alnum_len(t) >= 3:
                        bx0, by_0, bx1, by_1 = _box_to_norm(box, rbw, rbh)
                        gy0 = (by0 + by_0 * bh) / float(h)
                        gy1 = (by0 + by_1 * bh) / float(h)
                        hits.append(('bot', (bx0, gy0, bx1, gy1), t, float(sc)))

        # Pass 4: top 15% strip (when flagged)
        if do_top:
            ty1 = int(round(h * 0.15))
            top = bgr[0:ty1, :]
            th, tw = top.shape[:2]
            if th >= 16 and tw >= 64:
                target_w = min(896, max(tw, 640))
                tsc = target_w / float(tw)
                top_rs = cv2.resize(top, (int(round(tw * tsc)), max(64, int(round(th * tsc)))), interpolation=cv2.INTER_CUBIC if tsc > 1.0 else cv2.INTER_AREA)
                rth, rtw = top_rs.shape[:2]
                r_tp, _ = _W_OCR(top_rs)
                if r_tp:
                    for box, txt, sc in r_tp:
                        t = str(txt).strip()
                        if _clean_alnum_len(t) >= 3:
                            tx0, ty_0, tx1, ty_1 = _box_to_norm(box, rtw, rth)
                            gy0 = (ty_0 * th) / float(h)
                            gy1 = (ty_1 * th) / float(h)
                            hits.append(('top', (tx0, gy0, tx1, gy1), t, float(sc)))

        # Deduplicate overlapping hits & categorize zone
        ctr_txts, bot_txts, top_txts = [], [], []
        ctr_kw = bot_kw = top_kw = 0
        side_cnt = hull_ign = 0
        ctr_max_sc = 0.0
        bot_need = 0.0
        top_need = 0.0

        seen_keys = set()
        for tag, nb, txt, sc in hits:
            x0, y0, x1, y1 = nb
            is_kw = 1 if (STOCK_RE.search(txt) or DATE_RE.search(txt)) else 0
            # Filter tiny low-confidence pure noise on hp pass unless keyword matched
            if tag == 'hp' and not is_kw and sc < 0.45 and _clean_alnum_len(txt) < 4:
                continue
            # Filter short gibberish on waves (e.g. 'III', '---', '111')
            al = re.sub(r'[^0-9A-Za-z\u4e00-\u9fff]', '', txt)
            if not is_kw and len(set(al.upper())) <= 1 and len(al) <= 4:
                continue

            gkey = (round(x0, 1), round(y0, 1), txt[:6].lower())
            if gkey in seen_keys:
                continue
            seen_keys.add(gkey)

            # Zone classification
            if y0 >= 0.84:
                # Bottom border band (still skip if inside close-up ship hull AND not a kw/date AND not high-conf edge)
                if not is_kw and _overlaps_ship(nb, ship_boxes) and y0 < 0.92:
                    hull_ign += 1
                    continue
                bot_txts.append(f'{tag}:{txt}({sc:.2f}@{y0:.2f})')
                bot_kw = max(bot_kw, is_kw)
                need = max(0.0, 1.0 - y0 + 0.012)
                if need > bot_need:
                    bot_need = need
            elif y1 <= 0.14:
                top_txts.append(f'{tag}:{txt}({sc:.2f}@{y1:.2f})')
                top_kw = max(top_kw, is_kw)
                need = max(0.0, y1 + 0.012)
                if need > top_need:
                    top_need = need
            elif x1 <= 0.12 or x0 >= 0.88:
                if not is_kw and _overlaps_ship(nb, ship_boxes):
                    hull_ign += 1
                    continue
                side_cnt += 1
                ctr_txts.append(f'{tag}-side:{txt}({sc:.2f})')
                ctr_kw = max(ctr_kw, is_kw)
                ctr_max_sc = max(ctr_max_sc, sc)
            else:
                # Center zone: ignore genuine ship hull lettering unless stock/URL/date keyword matches!
                if not is_kw and _overlaps_ship(nb, ship_boxes):
                    hull_ign += 1
                    continue
                ctr_txts.append(f'{tag}:{txt}({sc:.2f})')
                ctr_kw = max(ctr_kw, is_kw)
                ctr_max_sc = max(ctr_max_sc, sc)

        out['v4_ocr_ctr_cnt'] = len(ctr_txts)
        out['v4_ocr_ctr_kw'] = ctr_kw
        out['v4_ocr_ctr_texts'] = ' | '.join(ctr_txts[:6])
        out['v4_ocr_ctr_max_sc'] = round(ctr_max_sc, 3)
        out['v4_ocr_bot_cnt'] = len(bot_txts)
        out['v4_ocr_bot_kw'] = bot_kw
        out['v4_ocr_bot_texts'] = ' | '.join(bot_txts[:6])
        out['v4_ocr_bot_crop_need'] = round(bot_need, 4)
        out['v4_ocr_top_cnt'] = len(top_txts)
        out['v4_ocr_top_kw'] = top_kw
        out['v4_ocr_top_texts'] = ' | '.join(top_txts[:6])
        out['v4_ocr_top_crop_need'] = round(top_need, 4)
        out['v4_ocr_side_cnt'] = side_cnt
        out['v4_ocr_hull_ign'] = hull_ign
        return out
    except Exception:
        return out


def main():
    t0 = time.time()
    all_rows = list(csv.DictReader(open(IN_CSV, encoding='utf-8')))
    usable = [r for r in all_rows if r['final_top'] in ('chosen', 'clean')]
    n = len(usable)
    print(f'[v4-scan] Loaded {len(all_rows)} total rows; {n} usable (chosen={sum(r["final_top"]=="chosen" for r in usable)}, clean={sum(r["final_top"]=="clean" for r in usable)})', flush=True)

    fpaths = [os.path.join(STAGE, r['final_dst_rel']) for r in usable]

    cache_p = os.path.join(STAGE, 'manifests/v4_pix_siglip_cache_4465.json')
    if os.path.isfile(cache_p):
        print(f'[v4-scan] Loading cached pix+siglip from {cache_p}...', flush=True)
        blob = json.load(open(cache_p, encoding='utf-8'))
        pix_res = blob['pix_res']
        sig_res = {k: np.array(v, dtype=np.float32) for k, v in blob['sig_res'].items()}
    else:
        # Step 1: Pixel-level forensic scan (CPU 10 workers)
        print('[v4-scan] Step 1/3: CPU pixel-level synthetic-fog & stamp forensics...', flush=True)
        t1 = time.time()
        ptasks = [(i, fpaths[i], usable[i]['source'], os.path.basename(usable[i]['final_dst_rel'])) for i in range(n)]
        pix_res = [None] * n
        done = 0
        with ProcessPoolExecutor(max_workers=10, initializer=_init_cpu_worker) as pool:
            for pr in pool.map(score_pixel_one, ptasks, chunksize=32):
                pix_res[pr['idx']] = pr
                done += 1
                if done % 1500 == 0 or done == n:
                    print(f'  [pix] {done}/{n} ({time.time() - t1:.1f}s)', flush=True)

        # Step 2: Multi-view SigLIP forensic scan (GPU)
        print('[v4-scan] Step 2/3: Multi-view SigLIP-SO400M-384 forensics...', flush=True)
        sig_res = compute_siglip_forensics(usable, fpaths, device_str='cuda:0')

        # Immediately save pix+siglip checkpoint so GPU work is never lost!
        tmp_c = cache_p + '.tmp'
        with open(tmp_c, 'w', encoding='utf-8') as f:
            json.dump({
                'pix_res': pix_res,
                'sig_res': {k: [round(float(x), 5) for x in v.tolist()] for k, v in sig_res.items()},
            }, f)
        os.replace(tmp_c, cache_p)
        print(f'[cache] Saved pix+siglip checkpoint to {cache_p} ({time.time() - t0:.1f}s)', flush=True)

    # Step 3: Build wide high-risk OCR queue
    idx_cl_wm = set(np.argsort(sig_res['m_cl_stock_wm'])[-550:].tolist())
    idx_c_wm = set(np.argsort(sig_res['m_c_stock_wm'])[-450:].tolist())
    idx_bot_wm = set(np.argsort(sig_res['m_bot_wm'])[-500:].tolist())
    idx_top_wm = set(np.argsort(sig_res['m_top_wm'])[-280:].tolist())
    idx_csig = set(np.argsort(sig_res['m_cl_corner_sig'])[-400:].tolist())

    ocr_queue = []
    for i, r in enumerate(usable):
        pr = pix_res[i]
        if pr.get('is_known_fake_foggy_prefix', 0) == 1:
            continue
        v2_pwm = float(r.get('v2_p_center_watermark') or 0.0)
        old_ctr = int(float(r.get('ocr_wm_center_count') or 0))
        old_bor = int(float(r.get('ocr_wm_border_count') or 0))
        ob = r.get('orig_v3_bucket', '')
        in_q = (
            r['final_top'] == 'chosen'
            or r['source'] in SMALL_WEB_SOURCES
            or v2_pwm >= 0.32
            or ob == '03_manual_review/d_suspect_watermark_or_cast'
            or i in idx_cl_wm
            or i in idx_c_wm
            or i in idx_bot_wm
            or i in idx_top_wm
            or i in idx_csig
            or pr.get('stamp_score', 0) >= 4
            or old_ctr > 0
            or old_bor > 0
        )
        if in_q:
            do_top = (i in idx_top_wm) or (pr.get('stamp_corner', '') in ('tl', 'tr')) or (r['source'] in ('wutdet_partA', 'wsodd', 'shore_livecams', 'mvtd_keyframes'))
            ow = int(float(r.get('width') or 0))
            oh = int(float(r.get('height') or 0))
            ct = float(r.get('crop_top_frac') or 0.0) if r.get('v3_cropped') == '1' else 0.0
            cb = float(r.get('crop_bot_frac') or 0.0) if r.get('v3_cropped') == '1' else 0.0
            cl = float(r.get('crop_left_frac') or 0.0) if r.get('v3_cropped') == '1' else 0.0
            cr = float(r.get('crop_right_frac') or 0.0) if r.get('v3_cropped') == '1' else 0.0
            ocr_queue.append((i, fpaths[i], do_top, r.get('ship_boxes_json', ''), ow, oh, ct, cb, cl, cr))

    import multiprocessing
    print(f'[v4-scan] Step 3/3: Enhanced low-thresh RapidOCR on {len(ocr_queue)}/{n} images (10 spawn workers)...', flush=True)
    t3 = time.time()
    ocr_map = {}
    done = 0
    mp_ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=10, mp_context=mp_ctx, initializer=_init_ocr_worker) as pool:
        for ores in pool.map(run_ocr_one, ocr_queue, chunksize=4):
            ocr_map[ores['idx']] = ores
            done += 1
            if done % 250 == 0 or done == len(ocr_queue):
                rate = done / max(time.time() - t3, 1e-3)
                eta = (len(ocr_queue) - done) / max(rate, 1e-3)
                print(f'  [ocr] {done}/{len(ocr_queue)} ({time.time() - t3:.1f}s, {rate:.1f} img/s, ETA {eta:.0f}s)', flush=True)

    # Write combined CSV
    sig_keys = sorted(sig_res.keys())
    pix_keys = [
        'pix_ok', 'cur_w', 'cur_h', 'cur_min_side', 'is_known_fake_foggy_prefix',
        'min_all', 'fnz_min', 'fnz_r', 'fnz_g', 'fnz_b',
        'min_ch_p005', 'min_ch_p01', 'min_ch_p05',
        'g_p005', 'g_p01', 'g_p02', 'g_p05', 'g_p50', 'g_p95', 'g_p99', 'g_dyn_99_01',
        'sat254_any', 'sat254_all', 'sat250_all',
        'bot25_p01', 'bot25_p02', 'bot25_p50', 'bot25_grad_p90', 'mid_p01',
        'blue_sky_frac', 'deep_blue_sky_frac', 'bright_cloud_frac',
        'rgb_diff_p95', 'rgb_cast_max',
        'stamp_score', 'stamp_corner', 'stamp_y_frac',
        'res_bar_top', 'res_bar_bot', 'res_bar_left', 'res_bar_right',
    ]
    ocr_keys = [
        'v4_ocr_ran', 'v4_ocr_ctr_cnt', 'v4_ocr_ctr_kw', 'v4_ocr_ctr_texts', 'v4_ocr_ctr_max_sc',
        'v4_ocr_bot_cnt', 'v4_ocr_bot_kw', 'v4_ocr_bot_texts', 'v4_ocr_bot_crop_need',
        'v4_ocr_top_cnt', 'v4_ocr_top_kw', 'v4_ocr_top_texts', 'v4_ocr_top_crop_need',
        'v4_ocr_side_cnt', 'v4_ocr_hull_ign',
    ]
    meta_keys = [
        'final_top', 'source', 'rel_path', 'final_dst_rel', 'orig_v3_bucket', 'v3_cropped',
        'fade_384', 'musiq', 'p_hazy_016d', 'p_art_016d', 'v2_p_center_watermark',
        'v2_p_real_fog', 'v2_p_synth_fog_fake', 'v2_p_synthetic_cgi_art',
        'v2_p_lens_dirty_rain', 'v2_p_color_filter_cast', 'sharp_rank', 'eff_min_side',
        'p_water_vs_land', 'v3_scene_cluster_id',
    ]
    fieldnames = meta_keys + pix_keys + sig_keys + ocr_keys
    with open(OUT_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, r in enumerate(usable):
            row = {k: r.get(k, '') for k in meta_keys}
            pr = pix_res[i]
            for k in pix_keys:
                row[k] = pr.get(k, '')
            for k in sig_keys:
                row[k] = round(float(sig_res[k][i]), 5)
            orr = ocr_map.get(i)
            if orr:
                for k in ocr_keys:
                    row[k] = orr.get(k, '')
            else:
                row['v4_ocr_ran'] = 0
                for k in ocr_keys[1:]:
                    row[k] = '' if 'texts' in k else 0
            w.writerow(row)

    # Sanity check on known benchmark images!
    probes = ['train__fog-5.jpg', 'train__fog-125.jpg', 'train__fog-18.jpg', 'train__fog-103.jpg', 'train__fog-77.jpg', 'train__fog-DSC_0063_crop.png', 'train__fog-206.jpg', 'train__fog-67.jpg', 'Mist_01966_crop.png']
    print('\n=== BENCHMARK PROBE SCORES ===', flush=True)
    for i, r in enumerate(usable):
        bn = os.path.basename(r['final_dst_rel'])
        if bn in probes:
            pr = pix_res[i]
            orr = ocr_map.get(i, {})
            print(
                f"  {bn:30s} [{r['final_top']:6s}] "
                f"v2wm={float(r['v2_p_center_watermark'] or 0):.2f} "
                f"c_wm={sig_res['m_c_stock_wm'][i]:+.3f} "
                f"cl_wm={sig_res['m_cl_stock_wm'][i]:+.3f} "
                f"bot_wm={sig_res['m_bot_wm'][i]:+.3f} "
                f"oveil={sig_res['m_c_overexp_veil'][i]:+.3f} "
                f"smoke={sig_res['m_c_smoke_nonfog'][i]:+.3f} "
                f"g_p01={pr.get('g_p01',0):.0f} sat={pr.get('sat254_all',0):.3f} "
                f"ctr={orr.get('v4_ocr_ctr_cnt',0)}(kw={orr.get('v4_ocr_ctr_kw',0)}) "
                f"bot={orr.get('v4_ocr_bot_cnt',0)} txt={orr.get('v4_ocr_ctr_texts','')[:40]} | {orr.get('v4_ocr_bot_texts','')[:40]}",
                flush=True,
            )

    summ = {
        'elapsed_sec': round(time.time() - t0, 1),
        'total_usable_scanned': n,
        'ocr_queue_size': len(ocr_queue),
        'known_fake_foggy_prefix_count': sum(1 for p in pix_res if p.get('is_known_fake_foggy_prefix') == 1),
        'ocr_ctr_kw_hits': sum(1 for o in ocr_map.values() if o.get('v4_ocr_ctr_kw') == 1),
        'ocr_ctr_any_hits': sum(1 for o in ocr_map.values() if o.get('v4_ocr_ctr_cnt', 0) > 0),
        'ocr_bot_kw_hits': sum(1 for o in ocr_map.values() if o.get('v4_ocr_bot_kw') == 1),
        'ocr_bot_any_hits': sum(1 for o in ocr_map.values() if o.get('v4_ocr_bot_cnt', 0) > 0),
        'ocr_top_any_hits': sum(1 for o in ocr_map.values() if o.get('v4_ocr_top_cnt', 0) > 0),
        'color_stamp_hits_ge4': sum(1 for p in pix_res if p.get('stamp_score', 0) >= 4),
        'color_stamp_hits_ge6': sum(1 for p in pix_res if p.get('stamp_score', 0) >= 6),
        'non_foggy_gp01_ge110': sum(1 for p in pix_res if p.get('is_known_fake_foggy_prefix') == 0 and p.get('g_p01', 0) >= 110),
        'non_foggy_gp01_ge110_and_sat_or_blue': sum(
            1 for p in pix_res
            if p.get('is_known_fake_foggy_prefix') == 0
            and p.get('g_p01', 0) >= 105
            and (p.get('sat254_all', 0) >= 0.04 or p.get('blue_sky_frac', 0) >= 0.06)
        ),
    }
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(summ, f, indent=2)
    print('\n=== SUMMARY ===', flush=True)
    print(json.dumps(summ, indent=2), flush=True)


if __name__ == '__main__':
    main()
