#!/usr/bin/env python3
"""Fetch well-spaced keyframes from all 182 sequences of MVTD via hf-mirror.com.

Dataset: AhsanBB/Maritime_Visual_Tracking_Dataset_MVTD (159 train + 23 test sequences).
Instead of downloading ~150k redundant tracking frames, samples up to `frames_per_seq`
evenly spaced frames per sequence (~4,000 diverse real maritime views across 182 scenes).
"""
import argparse
import concurrent.futures
import json
import os
import time
import urllib.parse
import urllib.request

HF_BASE = os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com').rstrip('/')
REPO = 'AhsanBB/Maritime_Visual_Tracking_Dataset_MVTD'
HEADERS = {'User-Agent': 'Mozilla/5.0 BasicSR-Curation/1.0'}
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}


def api_json(path):
    url = f'{HF_BASE}/api/datasets/{REPO}/tree/main/{urllib.parse.quote(path)}'
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode('utf-8'))


def list_sequence_images(seq_path):
    """List image files inside a sequence folder (handling nested img/ subfolder if present)."""
    try:
        items = api_json(seq_path)
    except Exception:
        return []
    imgs = [x['path'] for x in items if x.get('type') == 'file' and os.path.splitext(x['path'])[1].lower() in IMG_EXTS]
    if imgs:
        return sorted(imgs)
    for x in items:
        if x.get('type') == 'directory' and os.path.basename(x['path']).lower() in ('img', 'imgs', 'images', 'frames'):
            try:
                sub = api_json(x['path'])
                imgs = [y['path'] for y in sub if y.get('type') == 'file' and os.path.splitext(y['path'])[1].lower() in IMG_EXTS]
                if imgs:
                    return sorted(imgs)
            except Exception:
                pass
    return []


def download_file(rel_path, dst_path, retries=4):
    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 1024:
        return 'skip'
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    url = f'{HF_BASE}/datasets/{REPO}/resolve/main/{urllib.parse.quote(rel_path)}'
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            if len(data) > 1024:
                tmp = dst_path + '.tmp'
                with open(tmp, 'wb') as f:
                    f.write(data)
                os.replace(tmp, dst_path)
                return 'ok'
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return 'fail'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--frames-per-seq', type=int, default=20)
    ap.add_argument('--threads', type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    seqs = []
    for split in ('train', 'test'):
        try:
            items = api_json(split)
            for x in items:
                if x.get('type') == 'directory':
                    seqs.append(x['path'])
        except Exception as e:
            print(f'[MVTD] WARN listing {split}: {e}', flush=True)
    seqs.sort()
    print(f'[MVTD] Found {len(seqs)} sequences; listing image trees...', flush=True)

    tasks = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(list_sequence_images, s): s for s in seqs}
        for fut in concurrent.futures.as_completed(futs):
            seq = futs[fut]
            imgs = fut.result()
            if not imgs:
                continue
            n = len(imgs)
            k = min(args.frames_per_seq, n)
            if k == 1:
                chosen = [imgs[0]]
            else:
                idxs = sorted(set(int(round(i * (n - 1) / (k - 1))) for i in range(k)))
                chosen = [imgs[i] for i in idxs]
            safe_seq = seq.replace('/', '__')
            for p in chosen:
                fn = os.path.basename(p)
                dst = os.path.join(args.out_dir, f'{safe_seq}__{fn}')
                tasks.append((p, dst))

    print(f'[MVTD] Scheduled {len(tasks)} keyframes across {len(seqs)} sequences', flush=True)
    ok = skip = fail = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.threads) as ex:
        futs = [ex.submit(download_file, p, d) for p, d in tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            st = fut.result()
            if st == 'ok':
                ok += 1
            elif st == 'skip':
                skip += 1
            else:
                fail += 1
            if idx % 500 == 0 or idx == len(tasks):
                print(f'[MVTD] {idx}/{len(tasks)} ok={ok} skip={skip} fail={fail} ({time.time()-t0:.1f}s)', flush=True)
    print(f'[MVTD] DONE ok={ok} skip={skip} fail={fail} total_time={time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
