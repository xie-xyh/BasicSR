#!/usr/bin/env python3
"""Fast resumable multi-connection HTTP Range downloader with fallback."""
import argparse
import concurrent.futures
import os
import sys
import time
import urllib.request
import ssl

CTX = ssl.create_default_context()
HEADERS = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) BasicSR-Curation/1.0'}

def probe(url, timeout=20):
    req = urllib.request.Request(url, method='HEAD', headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
            cl = int(r.headers.get('Content-Length', 0))
            ar = 'bytes' in (r.headers.get('Accept-Ranges', '') or '').lower()
            return cl, ar, r.geturl()
    except Exception:
        req = urllib.request.Request(url, headers={**HEADERS, 'Range': 'bytes=0-0'})
        with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
            cr = r.headers.get('Content-Range', '')
            cl = int(cr.split('/')[-1]) if '/' in cr and cr.split('/')[-1].isdigit() else int(r.headers.get('Content-Length', 0))
            ar = (r.status == 206) or ('bytes' in (r.headers.get('Accept-Ranges', '') or '').lower())
            return cl, ar, r.geturl()

def download_part(url, start, end, part_path, retries=8):
    expected = end - start + 1
    if os.path.exists(part_path) and os.path.getsize(part_path) == expected:
        return expected
    for attempt in range(retries):
        cur = os.path.getsize(part_path) if os.path.exists(part_path) else 0
        if cur > expected:
            os.remove(part_path)
            cur = 0
        if cur == expected:
            return expected
        s = start + cur
        req = urllib.request.Request(url, headers={**HEADERS, 'Range': f'bytes={s}-{end}'})
        try:
            with urllib.request.urlopen(req, timeout=45, context=CTX) as r:
                mode = 'ab' if cur > 0 else 'wb'
                with open(part_path, mode) as f:
                    while True:
                        chunk = r.read(262144)
                        if not chunk:
                            break
                        f.write(chunk)
            if os.path.getsize(part_path) == expected:
                return expected
        except Exception as e:
            time.sleep(min(2 * (attempt + 1), 10))
    raise RuntimeError(f'Failed part {start}-{end} after {retries} retries')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('url')
    ap.add_argument('output')
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    t0 = time.time()
    cl, ar, final_url = probe(args.url)
    print(f'[fast_dl] {os.path.basename(args.output)}: size={cl/1e6:.2f}MB range={ar}', flush=True)

    if os.path.exists(args.output) and cl > 0 and os.path.getsize(args.output) == cl:
        print(f'[fast_dl] Already complete: {args.output}', flush=True)
        return

    if cl > 2 * 1024 * 1024 and ar:
        n = max(1, min(args.threads, cl // (2 * 1024 * 1024)))
        part_size = cl // n
        parts = []
        for i in range(n):
            s = i * part_size
            e = cl - 1 if i == n - 1 else (i + 1) * part_size - 1
            parts.append((s, e, f'{args.output}.part{i}'))
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            futs = [ex.submit(download_part, final_url, s, e, p) for s, e, p in parts]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
        tmp_out = args.output + '.assembling'
        with open(tmp_out, 'wb') as out_f:
            for _, _, p in parts:
                with open(p, 'rb') as pf:
                    while True:
                        buf = pf.read(4 * 1024 * 1024)
                        if not buf:
                            break
                        out_f.write(buf)
        os.replace(tmp_out, args.output)
        for _, _, p in parts:
            os.remove(p)
        dt = time.time() - t0
        print(f'[fast_dl] DONE {os.path.basename(args.output)} ({cl/1e6:.2f}MB in {dt:.1f}s, {cl/1e6/max(dt,0.1):.2f}MB/s)', flush=True)
    else:
        # Single stream fallback
        req = urllib.request.Request(final_url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=60, context=CTX) as r, open(args.output, 'wb') as f:
            while True:
                buf = r.read(262144)
                if not buf:
                    break
                f.write(buf)
        sz = os.path.getsize(args.output)
        dt = time.time() - t0
        print(f'[fast_dl] DONE (single) {os.path.basename(args.output)} ({sz/1e6:.2f}MB in {dt:.1f}s)', flush=True)

if __name__ == '__main__':
    main()
