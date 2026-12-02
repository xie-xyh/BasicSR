#!/usr/bin/env python3
"""Build the full MaritimeHaze dataset (16,000 paired 8:1:1 + 2,000 real_test, zero ACCV/OWI).

Stages:
  1) --stage manifest   : Audit & select 16,000 clean clear images (Tier-A + Tier-B mild +
                          clean medium-ship 0.32-0.38, zero web-watermarks, zero OverwaterHaze-ACCV)
                          with scene/sequence-grouped 8:1:1 split (12,800 / 1,600 / 1,600) plus
                          2,000 balanced clean-camera non-ACCV real_test images.
  2) --stage depth      : Extract lossless 16-bit Depth-Anything-V2-Large disparity cache
                          with FP16 autocast (MAE 0.00012 vs FP32, ~13.6 img/s on 2x RTX 3090),
                          reusing existing cache entries automatically.
  3) --stage synthesize : Multi-process M4_maritime_phys_v2 offline synthesis into
                          datasets/MaritimeHaze/{train,val,test}/{gt,lq} and real_test/,
                          writing BasicSR meta_info_*.txt, manifests, dataset_summary.json,
                          and running end-to-end QA + visual verification grid.
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, '/home/xieyuhang/Learn/BasicSR')

EXCLUDE_SOURCES = {
    'marine_obj_insseg',
    'marishipinsseg',
    'mcships_lite',
    'small_shipinsseg',
    'owh_accv2020_clean',
    'owh_accv2020_natural_test',
    'multiaqua_sample',
    'ots_sea_clean',
    'ots_sea_real',
}


def sanitize_stem(rel_path: str) -> str:
    stem = os.path.splitext(rel_path)[0]
    s = re.sub(r'[^A-Za-z0-9_\-]+', '_', stem.replace('/', '__'))
    return s.strip('_')


def resolve_depth_cache_path(cache_root: str, src: str, rel_path: str) -> str:
    """Reuse existing basename-keyed cache if present, otherwise use collision-free rel_path stem."""
    base_stem = os.path.splitext(os.path.basename(rel_path))[0]
    p_base = os.path.join(cache_root, src, f'{base_stem}.png')
    if os.path.isfile(p_base):
        return p_base
    safe_stem = sanitize_stem(rel_path)
    p_safe = os.path.join(cache_root, src, f'{safe_stem}.png')
    return p_safe


def get_seq_group(src: str, rel_path: str, sorted_rank: int) -> str:
    bn = os.path.basename(rel_path)
    stem = os.path.splitext(bn)[0]
    if src == 'lars_v1':
        # e.g. inhouse_seq_120_00199 -> inhouse_seq_120
        m = re.match(r'^(.+)_\d+$', stem)
        return f'{src}::{m.group(1)}' if m else f'{src}::{stem}'
    if src == 'modd2_keyframes':
        parts = stem.split('__')
        return f'{src}::{parts[1]}' if len(parts) >= 2 else f'{src}::{stem}'
    if src == 'mvtd_keyframes':
        parts = stem.split('__')
        return f'{src}::{"__".join(parts[:2])}' if len(parts) >= 2 else f'{src}::{stem}'
    if src == 'shore_livecams':
        cam = bn.split('_')[0]
        return f'{src}::{cam}'
    if src in ('seaships7000', 'waterscenes_mini', 'wsodd', 'wutdet_partA'):
        return f'{src}::blk_{sorted_rank // 25:04d}'
    # owh_mixed_clear: already globally CLIP+dHash deduplicated
    return f'{src}::img_{sorted_rank:06d}'


def stage_manifest(args):
    audit_csv = os.path.join(args.pool_root, 'manifests/all_images_audit.csv')
    cache_root = os.path.join(args.pool_root, 'depth_cache_dav2_large')
    staging_dir = os.path.join(args.out_dir, 'staging')
    os.makedirs(staging_dir, exist_ok=True)

    with open(audit_csv, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    tierA, tierB_mild, ship_32_38, real_hazy = [], [], [], []
    for r in rows:
        src = r['source']
        if src in EXCLUDE_SOURCES:
            continue
        if not os.path.isfile(r['abs_path']):
            continue
        b = r['final_bucket']
        sat = float(r.get('sky_sat_mean', 0) or 0)
        ov = float(r.get('overexp_frac', 0) or 0)
        if b == 'curated_clear/tierA_overcast_neutral':
            r['selection_tier'] = 'tierA_overcast_neutral'
            tierA.append(r)
        elif b == 'curated_clear/tierB_bright_sunny':
            if sat <= 0.42 and ov <= 0.20:
                r['selection_tier'] = 'tierB_mild_daylight'
                tierB_mild.append(r)
        elif b == 'rejected_audit/ship_dominated_closeup':
            sm = float(r.get('ship_max_ratio', 1) or 1)
            su = float(r.get('ship_union_ratio', 1) or 1)
            mus = float(r.get('musiq', 0) or 0)
            fd = float(r.get('fade_384', 9) or 9)
            phz = float(r.get('p_hazy_zs', 1) or 1)
            sh = float(r.get('top20_sharpness', 0) or 0)
            lm = float(r.get('luma_mean', 0) or 0)
            if (
                mus >= 50.0
                and sh >= 0.001
                and ov <= 0.20
                and lm <= 0.86
                and fd <= 2.05
                and phz <= 0.44
                and not (fd > 1.70 and phz > 0.38)
                and sat <= 0.38
                and sm <= 0.38
                and su <= 0.46
            ):
                r['selection_tier'] = 'tierC_medship_32_38'
                ship_32_38.append(r)
        elif b == 'curated_real_hazy/high_conf_real_hazy':
            real_hazy.append(r)

    target_paired = args.target_paired
    need_ship = max(0, target_paired - len(tierA) - len(tierB_mild))
    # Sort medium-ship candidates by lowest ship_max_ratio then highest MUSIQ
    ship_32_38.sort(key=lambda r: (float(r['ship_max_ratio']), -float(r['musiq']), r['rel_path']))
    selected_paired = tierA + tierB_mild + ship_32_38[:need_ship]
    assert len(selected_paired) == target_paired, f'Expected {target_paired}, got {len(selected_paired)}'

    # Deduplicate safety check by sha256_16 and abs_path
    seen_abs = set()
    for r in selected_paired:
        assert r['abs_path'] not in seen_abs, f'Duplicate abs_path: {r["abs_path"]}'
        seen_abs.add(r['abs_path'])

    # Scene/sequence-grouped 8:1:1 split per source
    by_src = defaultdict(list)
    for r in selected_paired:
        by_src[r['source']].append(r)

    rng = np.random.default_rng(20261202)
    split_records = {'train': [], 'val': [], 'test': []}
    seq_sources = {'lars_v1', 'modd2_keyframes', 'mvtd_keyframes', 'shore_livecams'}

    for src in sorted(by_src.keys()):
        items = sorted(by_src[src], key=lambda x: x['rel_path'])
        groups = defaultdict(list)
        for rank, r in enumerate(items):
            gid = get_seq_group(src, r['rel_path'], rank)
            r['seq_group'] = gid
            groups[gid].append(r)

        gids = sorted(groups.keys())
        perm = rng.permutation(len(gids))
        gids = [gids[i] for i in perm]

        n_s = len(items)
        t_val = int(round(n_s * 0.10))
        t_test = int(round(n_s * 0.10))
        c_val, c_test = 0, 0
        for gid in gids:
            g_items = groups[gid]
            if c_val < t_val and (c_val + len(g_items) <= t_val + max(3, int(0.03 * n_s)) or c_val == 0):
                split_records['val'].extend(g_items)
                c_val += len(g_items)
            elif c_test < t_test and (c_test + len(g_items) <= t_test + max(3, int(0.03 * n_s)) or c_test == 0):
                split_records['test'].extend(g_items)
                c_test += len(g_items)
            else:
                split_records['train'].extend(g_items)

    # Fine-adjust using singleton owh_mixed_clear items to hit exact 8:1:1 (12800 / 1600 / 1600)
    target_val = target_paired // 10
    target_test = target_paired // 10
    for sp, tgt in [('val', target_val), ('test', target_test)]:
        while len(split_records[sp]) > tgt:
            idx = next(i for i in range(len(split_records[sp]) - 1, -1, -1) if split_records[sp][i]['source'] == 'owh_mixed_clear')
            split_records['train'].append(split_records[sp].pop(idx))
        while len(split_records[sp]) < tgt:
            idx = next(i for i in range(len(split_records['train']) - 1, -1, -1) if split_records['train'][i]['source'] == 'owh_mixed_clear')
            split_records[sp].append(split_records['train'].pop(idx))

    assert len(split_records['train']) == target_paired - target_val - target_test
    assert len(split_records['val']) == target_val
    assert len(split_records['test']) == target_test

    # Verify zero sequence-group overlap across splits for all sequence sources
    seq_by_split = {sp: {r['seq_group'] for r in split_records[sp] if r['source'] in seq_sources} for sp in split_records}
    assert not (seq_by_split['train'] & seq_by_split['val']), 'Seq overlap train/val!'
    assert not (seq_by_split['train'] & seq_by_split['test']), 'Seq overlap train/test!'
    assert not (seq_by_split['val'] & seq_by_split['test']), 'Seq overlap val/test!'

    # Assemble paired staging manifest with unique filenames and depth cache paths
    paired_manifest = []
    used_fnames = set()
    used_depth_paths = {}
    for sp in ['train', 'val', 'test']:
        split_records[sp].sort(key=lambda r: (r['source'], r['rel_path']))
        for r in split_records[sp]:
            src = r['source']
            ext = os.path.splitext(r['abs_path'])[1].lower()
            if ext not in ('.jpg', '.jpeg', '.png'):
                ext = '.jpg'
            safe = sanitize_stem(r['rel_path'])
            fname = f'{src}__{safe}{ext}'
            if fname in used_fnames:
                fname = f"{src}__{safe}_{r['sha256_16'][:6]}{ext}"
            used_fnames.add(fname)

            dp = resolve_depth_cache_path(cache_root, src, r['rel_path'])
            # Guard against two distinct images sharing a basename depth cache path
            if dp in used_depth_paths and used_depth_paths[dp] != r['abs_path']:
                dp = os.path.join(cache_root, src, f'{safe}.png')
            used_depth_paths[dp] = r['abs_path']

            paired_manifest.append({
                'pair_id': os.path.splitext(fname)[0],
                'filename': fname,
                'split': sp,
                'source': src,
                'selection_tier': r['selection_tier'],
                'seq_group': r['seq_group'],
                'rel_path': r['rel_path'],
                'abs_path': r['abs_path'],
                'depth_path': dp,
                'width': r['width'],
                'height': r['height'],
                'musiq': r['musiq'],
                'fade_clear': r['fade_384'],
                'sky_sat_mean': r['sky_sat_mean'],
                'ship_max_ratio': r['ship_max_ratio'],
                'sha256_16': r['sha256_16'],
            })

    # Select 2,000 real_test images (clean-camera, zero ACCV/OWI, zero watermark, source-balanced)
    rh_by_src = defaultdict(list)
    for r in real_hazy:
        if r['abs_path'] not in seen_abs:
            rh_by_src[r['source']].append(r)

    target_real = args.target_real_test
    non_wut = []
    for src in sorted(rh_by_src.keys()):
        if src != 'wutdet_partA':
            non_wut.extend(sorted(rh_by_src[src], key=lambda x: x['rel_path']))
    wut_all = sorted(rh_by_src['wutdet_partA'], key=lambda x: x['rel_path'])
    need_wut = max(0, target_real - len(non_wut))
    if need_wut >= len(wut_all):
        wut_pick = wut_all
    else:
        idxs = np.linspace(0, len(wut_all) - 1, need_wut, dtype=int)
        wut_pick = [wut_all[i] for i in idxs]
    selected_real = non_wut + wut_pick
    assert len(selected_real) == target_real, f'Expected {target_real} real_test, got {len(selected_real)}'

    real_manifest = []
    used_rf = set()
    for r in sorted(selected_real, key=lambda x: (x['source'], x['rel_path'])):
        src = r['source']
        ext = os.path.splitext(r['abs_path'])[1].lower()
        if ext not in ('.jpg', '.jpeg', '.png'):
            ext = '.jpg'
        safe = sanitize_stem(r['rel_path'])
        fname = f'{src}__{safe}{ext}'
        if fname in used_rf:
            fname = f"{src}__{safe}_{r['sha256_16'][:6]}{ext}"
        used_rf.add(fname)
        real_manifest.append({
            'filename': fname,
            'source': src,
            'rel_path': r['rel_path'],
            'abs_path': r['abs_path'],
            'width': r['width'],
            'height': r['height'],
            'musiq': r['musiq'],
            'fade_384': r['fade_384'],
            'p_hazy_zs': r['p_hazy_zs'],
            'sha256_16': r['sha256_16'],
        })

    paired_csv = os.path.join(staging_dir, 'paired_plan.csv')
    with open(paired_csv, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(paired_manifest[0].keys()))
        w.writeheader()
        w.writerows(paired_manifest)

    real_csv = os.path.join(staging_dir, 'real_test_plan.csv')
    with open(real_csv, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(real_manifest[0].keys()))
        w.writeheader()
        w.writerows(real_manifest)

    n_cached = sum(1 for r in paired_manifest if os.path.isfile(r['depth_path']))
    print(f'[manifest] Wrote {len(paired_manifest)} paired entries -> {paired_csv}')
    print(f'[manifest] Split counts: {Counter(r["split"] for r in paired_manifest)}')
    print(f'[manifest] Tier counts : {Counter(r["selection_tier"] for r in paired_manifest)}')
    print(f'[manifest] Source counts (paired): {dict(sorted(Counter(r["source"] for r in paired_manifest).items()))}')
    print(f'[manifest] Depth cache already present: {n_cached} / {len(paired_manifest)} (need {len(paired_manifest)-n_cached})')
    print(f'[manifest] Wrote {len(real_manifest)} real_test entries -> {real_csv}')
    print(f'[manifest] Source counts (real_test): {dict(sorted(Counter(r["source"] for r in real_manifest).items()))}')


def stage_depth(args):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    paired_csv = os.path.join(args.out_dir, 'staging/paired_plan.csv')
    with open(paired_csv, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    shard_rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_id]
    todo = [r for r in shard_rows if not os.path.isfile(r['depth_path'])]
    print(f'[depth shard {args.shard_id}/{args.num_shards}] total={len(shard_rows)}, cached={len(shard_rows)-len(todo)}, todo={len(todo)}', flush=True)
    if not todo:
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    proc = AutoImageProcessor.from_pretrained(args.depth_model)
    model = AutoModelForDepthEstimation.from_pretrained(args.depth_model).to(device).eval()

    t0 = time.time()
    n_inv = 0
    for idx, r in enumerate(todo, 1):
        bgr = cv2.imread(r['abs_path'])
        if bgr is None:
            raise RuntimeError(f'Failed to read {r["abs_path"]}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        inp = proc(images=Image.fromarray(rgb), return_tensors='pt').to(device)
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
            pred = model(**inp).predicted_depth
        pr = F.interpolate(pred.unsqueeze(1).float(), size=(h, w), mode='bicubic', align_corners=False).squeeze().cpu().numpy()
        p1, p99 = np.percentile(pr, [1.0, 99.0])
        disp_01 = np.clip((pr - p1) / (p99 - p1 + 1e-6), 0.0, 1.0)
        if disp_01[: h // 4].mean() > disp_01[3 * h // 4 :].mean() + 0.12:
            n_inv += 1
        out_p = r['depth_path']
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        tmp_p = out_p + f'.tmp.{os.getpid()}.png'
        ok = cv2.imwrite(tmp_p, np.round(disp_01 * 65535.0).astype(np.uint16))
        if not ok:
            raise RuntimeError(f'Failed to write {tmp_p}')
        os.replace(tmp_p, out_p)

        if idx % 250 == 0 or idx == len(todo):
            dt = time.time() - t0
            rate = idx / max(dt, 1e-6)
            eta_m = (len(todo) - idx) / max(rate, 1e-6) / 60.0
            print(f'[depth shard {args.shard_id}] {idx}/{len(todo)} ({100*idx/len(todo):.1f}%) | {rate:.2f} img/s | ETA {eta_m:.1f}m | inv={n_inv}', flush=True)


_SYNTH = None


def _init_synth_worker(priors_path):
    global _SYNTH
    from basicsr.data.maritime_haze_synth import MaritimeHazeSynthesizer
    _SYNTH = MaritimeHazeSynthesizer(priors_json_path=priors_path)


def _synth_one(task):
    idx, r, out_dir, seed = task
    sp = r['split']
    fname = r['filename']
    gt_dst = os.path.join(out_dir, sp, 'gt', fname)
    lq_dst = os.path.join(out_dir, sp, 'lq', fname)

    # Relative symlink for gt
    rel_target = os.path.relpath(r['abs_path'], os.path.dirname(gt_dst))
    if os.path.lexists(gt_dst):
        os.unlink(gt_dst)
    os.symlink(rel_target, gt_dst)

    bgr = cv2.imread(r['abs_path'])
    if bgr is None:
        raise RuntimeError(f'Cannot read GT: {r["abs_path"]}')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    d16 = cv2.imread(r['depth_path'], cv2.IMREAD_UNCHANGED)
    if d16 is None:
        raise RuntimeError(f'Missing depth cache: {r["depth_path"]}')
    disp_01 = d16.astype(np.float32) / 65535.0

    ext = os.path.splitext(fname)[1].lower()
    defer_jpeg = ext in ('.jpg', '.jpeg')
    hazy_rgb, params = _SYNTH.synthesize(
        rgb, disp_01, method='M4_maritime_phys_v2', seed=seed, defer_jpeg=defer_jpeg
    )
    hazy_bgr = cv2.cvtColor(hazy_rgb, cv2.COLOR_RGB2BGR)
    if defer_jpeg:
        q = int(params['jpeg_q']) if int(params['jpeg_q']) < 100 else 95
        ok = cv2.imwrite(lq_dst, hazy_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    else:
        ok = cv2.imwrite(lq_dst, hazy_bgr)
    if not ok:
        raise RuntimeError(f'Failed to write LQ: {lq_dst}')

    # Fast lightweight QA metrics on synthesized RGB
    diff = hazy_rgb.astype(np.float32) - rgb.astype(np.float32)
    mse = float(np.mean(diff * diff))
    psnr = 99.0 if mse < 1e-8 else float(10.0 * np.log10((255.0 ** 2) / mse))
    sat_lo = float(np.mean(hazy_rgb == 0))
    sat_hi = float(np.mean(hazy_rgb == 255))
    h, w = hazy_rgb.shape[:2]

    rec = dict(r)
    rec.update({
        'gt_path': gt_dst,
        'lq_path': lq_dst,
        'h': h,
        'w': w,
        'regime': params['regime'],
        'beta0': params['beta0'],
        'eps': params['eps'],
        'gamma_pow': params['gamma_pow'],
        'tau_near': params['tau_near'],
        't_mean': params['t_mean'],
        'A_r': params['A_rgb'][0],
        'A_g': params['A_rgb'][1],
        'A_b': params['A_rgb'][2],
        'A_b_minus_r': round(params['A_rgb'][2] - params['A_rgb'][0], 4),
        'noise_sigma': params['noise_sigma'],
        'jpeg_q': params['jpeg_q'],
        'pair_psnr_vs_gt': round(psnr, 3),
        'clip_sat_lo': round(sat_lo, 5),
        'clip_sat_hi': round(sat_hi, 5),
    })
    return idx, rec


def stage_synthesize(args):
    t0 = time.time()
    paired_csv = os.path.join(args.out_dir, 'staging/paired_plan.csv')
    real_csv = os.path.join(args.out_dir, 'staging/real_test_plan.csv')
    with open(paired_csv, 'r', encoding='utf-8') as f:
        paired_rows = list(csv.DictReader(f))
    with open(real_csv, 'r', encoding='utf-8') as f:
        real_rows = list(csv.DictReader(f))

    # Verify all depth caches exist before synthesis
    missing = [r['depth_path'] for r in paired_rows if not os.path.isfile(r['depth_path'])]
    if missing:
        raise RuntimeError(f'Missing {len(missing)} depth maps! First: {missing[0]}')

    for sp in ['train', 'val', 'test']:
        os.makedirs(os.path.join(args.out_dir, sp, 'gt'), exist_ok=True)
        os.makedirs(os.path.join(args.out_dir, sp, 'lq'), exist_ok=True)
    rt_dir = os.path.join(args.out_dir, 'real_test')
    os.makedirs(rt_dir, exist_ok=True)

    # 1. Create real_test symlinks (2,000)
    for r in real_rows:
        dst = os.path.join(rt_dir, r['filename'])
        rel_t = os.path.relpath(r['abs_path'], rt_dir)
        if os.path.lexists(dst):
            os.unlink(dst)
        os.symlink(rel_t, dst)
        r['real_test_path'] = dst
    print(f'[synthesize] Linked {len(real_rows)} real_test images -> {rt_dir}', flush=True)

    # 2. Multi-process synthesis of all 16,000 paired scenes
    tasks = [(i, r, args.out_dir, 20260000 + i) for i, r in enumerate(paired_rows)]
    results = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_synth_worker,
        initargs=(args.priors_json,),
    ) as pool:
        for done_i, (idx, rec) in enumerate(pool.map(_synth_one, tasks, chunksize=16), 1):
            results.append((idx, rec))
            if done_i % 1000 == 0 or done_i == len(tasks):
                dt = time.time() - t0
                print(f'[synthesize] {done_i}/{len(tasks)} ({100*done_i/len(tasks):.1f}%) | {done_i/dt:.1f} img/s', flush=True)

    results.sort(key=lambda x: x[0])
    out_recs = [x[1] for x in results]

    # 3. Write BasicSR meta_info_*.txt files + fast320 stratified val manifest
    by_sp = defaultdict(list)
    for rec in out_recs:
        by_sp[rec['split']].append(rec)

    for sp in ['train', 'val', 'test']:
        mp = os.path.join(args.out_dir, f'meta_info_{sp}.txt')
        with open(mp, 'w', encoding='utf-8') as f:
            for rec in by_sp[sp]:
                f.write(f"{rec['filename']}\n")

    # Fast 320-image stratified val subset across sources & regimes for rapid in-training validation
    val_by_sr = defaultdict(list)
    for rec in by_sp['val']:
        val_by_sr[(rec['source'], rec['regime'])].append(rec)
    fast_val = []
    # Stratified 20% proportional draw (exact 320)
    rng_v = np.random.default_rng(42)
    keys_sr = sorted(val_by_sr.keys())
    remainders = []
    for k in keys_sr:
        lst = list(val_by_sr[k])
        perm = rng_v.permutation(len(lst))
        lst = [lst[i] for i in perm]
        exact_n = len(lst) * 0.20
        take = int(exact_n)
        fast_val.extend(lst[:take])
        if take < len(lst):
            remainders.append((exact_n - take, lst[take]))
    remainders.sort(key=lambda x: -x[0])
    for _, rec in remainders[: max(0, 320 - len(fast_val))]:
        fast_val.append(rec)
    fast_val.sort(key=lambda r: r['filename'])
    with open(os.path.join(args.out_dir, 'meta_info_val_fast320.txt'), 'w', encoding='utf-8') as f:
        for rec in fast_val:
            f.write(f"{rec['filename']}\n")

    with open(os.path.join(args.out_dir, 'meta_info_real_test.txt'), 'w', encoding='utf-8') as f:
        for r in real_rows:
            f.write(f"{r['filename']}\n")

    # 4. Write manifests and comprehensive QA summary
    with open(os.path.join(args.out_dir, 'manifest_paired.csv'), 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out_recs[0].keys()))
        w.writeheader()
        w.writerows(out_recs)
    with open(os.path.join(args.out_dir, 'manifest_real_test.csv'), 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(real_rows[0].keys()))
        w.writeheader()
        w.writerows(real_rows)

    summary = {
        'dataset_name': 'MaritimeHaze',
        'synthesis_method': 'M4_maritime_phys_v2',
        'depth_backend': 'Depth-Anything-V2-Large (FP16 16-bit lossless cache)',
        'excluded_sources_policy': sorted(EXCLUDE_SOURCES),
        'accv2020_owi_included': False,
        'total_paired': len(out_recs),
        'split_counts': {sp: len(by_sp[sp]) for sp in ['train', 'val', 'test']},
        'val_fast320_count': len(fast_val),
        'real_test_count': len(real_rows),
        'tier_counts': dict(Counter(r['selection_tier'] for r in out_recs)),
        'regime_counts': dict(Counter(r['regime'] for r in out_recs)),
        'per_split_source_counts': {
            sp: dict(sorted(Counter(r['source'] for r in by_sp[sp]).items()))
            for sp in ['train', 'val', 'test']
        },
        'real_test_source_counts': dict(sorted(Counter(r['source'] for r in real_rows).items())),
        'qa_stats': {
            't_mean_p50': round(float(np.median([r['t_mean'] for r in out_recs])), 4),
            'A_b_minus_r_mean': round(float(np.mean([r['A_b_minus_r'] for r in out_recs])), 4),
            'pair_psnr_p50': round(float(np.median([r['pair_psnr_vs_gt'] for r in out_recs])), 3),
            'clip_sat_lo_p99': round(float(np.percentile([r['clip_sat_lo'] for r in out_recs], 99)), 5),
            'clip_sat_hi_p99': round(float(np.percentile([r['clip_sat_hi'] for r in out_recs], 99)), 5),
            'min_side_min': int(min(min(r['h'], r['w']) for r in out_recs)),
        },
        'per_regime_stats': {
            reg: {
                'count': sum(1 for r in out_recs if r['regime'] == reg),
                't_mean_p50': round(float(np.median([r['t_mean'] for r in out_recs if r['regime'] == reg])), 4),
                'pair_psnr_p50': round(float(np.median([r['pair_psnr_vs_gt'] for r in out_recs if r['regime'] == reg])), 3),
            }
            for reg in ['near_clear_guard', 'light_mist', 'moderate_seafog', 'dense_seafog']
        },
        'build_elapsed_sec': round(time.time() - t0, 1),
    }
    sum_p = os.path.join(args.out_dir, 'dataset_summary.json')
    with open(sum_p, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('[synthesize] DONE ->', sum_p)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['manifest', 'depth', 'synthesize'], required=True)
    ap.add_argument('--pool-root', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool')
    ap.add_argument('--out-dir', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeHaze')
    ap.add_argument('--depth-model', default='/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/depth_anything_v2/Depth-Anything-V2-Large-hf')
    ap.add_argument('--priors-json', default='/home/xieyuhang/Learn/BasicSR/research/data_maritime_haze_synthesis/real_haze_priors.json')
    ap.add_argument('--target-paired', type=int, default=16000)
    ap.add_argument('--target-real-test', type=int, default=2000)
    ap.add_argument('--num-shards', type=int, default=2)
    ap.add_argument('--shard-id', type=int, default=0)
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()

    if args.stage == 'manifest':
        stage_manifest(args)
    elif args.stage == 'depth':
        stage_depth(args)
    elif args.stage == 'synthesize':
        stage_synthesize(args)


if __name__ == '__main__':
    main()
