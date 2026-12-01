#!/usr/bin/env python3
"""Extract well-spaced RGB keyframes from MODD2 rectified video sequences and MULTIAQUA sample,
preserving exact sequence name and frame index in the filename for 100% traceability."""
import argparse
import os
import re
import shutil
import zipfile
from collections import defaultdict

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}


def extract_modd2(zip_path: str, out_dir: str, stride: int = 12):
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        by_seq = defaultdict(list)
        for info in zf.infolist():
            if info.is_dir():
                continue
            p = info.filename.replace('\\', '/')
            low = p.lower()
            if '__macosx' in low:
                continue
            ext = os.path.splitext(low)[1]
            if ext not in IMG_EXTS:
                continue
            # MODD2 rectified stereo pairs have L/R frames; keep ONLY left camera (avoid stereo duplicates!)
            bn = os.path.basename(p)
            if re.search(r'(^|[_-])right|[_-]r\.', bn.lower()) or '/right/' in low:
                continue
            seq = os.path.dirname(p).replace('/', '__') or 'root'
            by_seq[seq].append(info)

        saved = 0
        for seq, infos in sorted(by_seq.items()):
            infos.sort(key=lambda x: x.filename)
            chosen = infos[::max(1, stride)]
            for info in chosen:
                fn = os.path.basename(info.filename)
                dst = os.path.join(out_dir, f'{seq}__{fn}')
                if not os.path.exists(dst):
                    with zf.open(info) as src, open(dst, 'wb') as out_f:
                        shutil.copyfileobj(src, out_f)
                saved += 1
        print(f'[MODD2] sequences={len(by_seq)}, saved_keyframes={saved} -> {out_dir}', flush=True)
        return saved


def extract_multiaqua(zip_path: str, out_dir: str, stride: int = 3):
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        by_seq = defaultdict(list)
        for info in zf.infolist():
            if info.is_dir():
                continue
            p = info.filename.replace('\\', '/')
            low = p.lower()
            if '__macosx' in low:
                continue
            ext = os.path.splitext(low)[1]
            if ext not in IMG_EXTS:
                continue
            # Keep RGB left/main camera images ONLY (exclude masks, depth, lidar, thermal, right stereo)
            if any(bad in low for bad in ('mask', 'depth', 'seg', 'label', 'lidar', 'thermal', 'right', 'disp', 'imu', 'anno')):
                continue
            seq = os.path.dirname(p).replace('/', '__') or 'root'
            by_seq[seq].append(info)

        saved = 0
        for seq, infos in sorted(by_seq.items()):
            infos.sort(key=lambda x: x.filename)
            chosen = infos[::max(1, stride)]
            for info in chosen:
                fn = os.path.basename(info.filename)
                dst = os.path.join(out_dir, f'{seq}__{fn}')
                if not os.path.exists(dst):
                    with zf.open(info) as src, open(dst, 'wb') as out_f:
                        shutil.copyfileobj(src, out_f)
                saved += 1
        print(f'[MULTIAQUA] sequences={len(by_seq)}, saved_keyframes={saved} -> {out_dir}', flush=True)
        return saved


def extract_ots_sea_clear_only(zip_path: str, out_dir: str):
    """Extract ONLY clean GT (and skip synthetic hazy) from OTS_SEA.zip."""
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        names = [i for i in zf.infolist() if not i.is_dir() and os.path.splitext(i.filename)[1].lower() in IMG_EXTS and '__macosx' not in i.filename.lower()]
        # Inspect top dirs
        dirs = sorted(set(os.path.dirname(i.filename) for i in names))
        print(f'[OTS_SEA] subdirs found: {dirs[:20]}', flush=True)
        saved = 0
        for info in names:
            low = info.filename.lower()
            # Keep clear/gt/clean ONLY; skip synthetic hazy
            if any(k in low for k in ('hazy', 'haze', 'fog')) and not any(k in low for k in ('clear', 'gt', 'clean', 'real')):
                continue
            dst = os.path.join(out_dir, info.filename.replace('/', '__'))
            if not os.path.exists(dst):
                with zf.open(info) as src, open(dst, 'wb') as out_f:
                    shutil.copyfileobj(src, out_f)
            saved += 1
        print(f'[OTS_SEA] extracted clean/real images={saved} -> {out_dir}', flush=True)
        return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['modd2', 'multiaqua', 'ots_sea'], required=True)
    ap.add_argument('--zip-path', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--stride', type=int, default=12)
    args = ap.parse_args()
    if args.mode == 'modd2':
        extract_modd2(args.zip_path, args.out_dir, args.stride)
    elif args.mode == 'multiaqua':
        extract_multiaqua(args.zip_path, args.out_dir, args.stride)
    elif args.mode == 'ots_sea':
        extract_ots_sea_clear_only(args.zip_path, args.out_dir)


if __name__ == '__main__':
    main()
