#!/usr/bin/env python3
"""Evaluate six no-reference metrics for externally generated OWH Real-Test results."""

import argparse
import concurrent.futures
import csv
import hashlib
import json
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyiqa
import torch
from pyfade import fade_array

METRICS = ['FADE', 'NIQE', 'BRISQUE', 'MUSIQ', 'MANIQA', 'CLIP_IQA']
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg'}
DEFAULT_METHODS = {
    'DCP': 'results/_baidu_resluts/extracted/Resluts/DCP/Real-Test',
    'AOD-Net': 'results/_baidu_resluts/extracted/Resluts/AOD-Net/Dense/Real-Test',
    'GridDehazeNet': 'results/_baidu_resluts/extracted/Resluts/GridDehazeNet/Dense/Real-Test',
    'FFA-Net': 'results/_baidu_resluts/extracted/Resluts/FFA-Net/Dense/Real-Test',
    'Dehamer': 'results/_baidu_resluts/extracted/Resluts/Dehamer/Dense/Real-Test',
    'DehazeFormer': 'results/_baidu_resluts/extracted/Resluts/DehazeFormer/Real-Test/Real-Test',
}
PRIMARY_METHODS = list(DEFAULT_METHODS)
for _method in ['AOD-Net', 'GridDehazeNet', 'FFA-Net', 'Dehamer']:
    for _subset in ['Dense', 'Moderate', 'Mist']:
        DEFAULT_METHODS[f'{_method}_{_subset}'] = f'results/_baidu_resluts/extracted/Resluts/{_method}/{_subset}/Real-Test'
_CPU_METRICS = None


def image_files(path):
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def image_key(path):
    return path.stem.removesuffix('_dehazed')


def init_cpu_worker():
    global _CPU_METRICS
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    _CPU_METRICS = {
        'niqe': pyiqa.create_metric('niqe', device='cpu'),
        'brisque': pyiqa.create_metric('brisque', device='cpu'),
    }


def cpu_metrics(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'Cannot read {path}')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
    with torch.inference_mode():
        return image_key(path), {
            'FADE': float(fade_array(rgb)),
            'NIQE': float(_CPU_METRICS['niqe'](tensor).item()),
            'BRISQUE': float(_CPU_METRICS['brisque'](tensor).item()),
        }


def as_list(value):
    return value.detach().float().cpu().numpy().reshape(-1).tolist()


def evaluate_method(method, files, output_root, device, workers, batch_size):
    method_dir = output_root / method
    method_dir.mkdir(parents=True, exist_ok=True)
    csv_path = method_dir / 'realtest_per_image.csv'
    summary_path = method_dir / 'eval_summary.json'
    records = []
    if csv_path.is_file():
        with csv_path.open(newline='') as f:
            records = list(csv.DictReader(f))
    completed = {r['stem'] for r in records}
    pending = [p for p in files if image_key(p) not in completed]
    if pending:
        m_musiq = pyiqa.create_metric('musiq', device=device)
        m_maniqa = pyiqa.create_metric('maniqa', device=device)
        m_clipiqa = pyiqa.create_metric('clipiqa', device=device)
        context = mp.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(
                max_workers=workers, mp_context=context, initializer=init_cpu_worker) as pool:
            cpu_futures = {image_key(p): pool.submit(cpu_metrics, p) for p in pending}
            groups = defaultdict(list)
            for path in pending:
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f'Cannot read {path}')
                groups[bgr.shape[:2]].append(path)
            gpu_records = {}
            done = 0
            for paths in groups.values():
                for start in range(0, len(paths), batch_size):
                    batch_paths = paths[start:start + batch_size]
                    images = [cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for p in batch_paths]
                    tensors = [torch.from_numpy(im).permute(2, 0, 1).float().div_(255.0) for im in images]
                    batch = torch.stack(tensors).to(device)
                    with torch.inference_mode():
                        musiq = as_list(m_musiq(batch))
                        maniqa = as_list(m_maniqa(batch))
                        clipiqa = as_list(m_clipiqa(batch))
                    for i, path in enumerate(batch_paths):
                        gpu_records[image_key(path)] = {
                            'MUSIQ': float(musiq[i]),
                            'MANIQA': float(maniqa[i]),
                            'CLIP_IQA': float(clipiqa[i]),
                        }
                    done += len(batch_paths)
                    print(f'{method} GPU {done}/{len(pending)}', flush=True)
            with csv_path.open('a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['stem', *METRICS])
                if not completed:
                    writer.writeheader()
                for path in pending:
                    stem, cpu_record = cpu_futures[image_key(path)].result()
                    record = {'stem': stem, **cpu_record, **gpu_records[stem]}
                    if not all(np.isfinite(record[k]) for k in METRICS):
                        raise ValueError(f'{method}/{stem}: non-finite metric')
                    writer.writerow(record)
                    records.append(record)
                f.flush()
        del m_musiq, m_maniqa, m_clipiqa
        torch.cuda.empty_cache()

    digest = hashlib.sha256('\n'.join(p.name for p in files).encode()).hexdigest()
    summary = {
        'method': method,
        'source_dir': str(files[0].parent),
        'n_real': len(records),
        'file_list_sha256': digest,
        'protocol': 'RGB native resolution; no resizing; pyiqa; per-image arithmetic mean',
        **{k: float(np.mean([float(r[k]) for r in records])) for k in METRICS},
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo-root', type=Path, default=None)
    parser.add_argument('--real-dir', type=Path, default=Path('datasets/OWH/real-test'))
    parser.add_argument('--output-root', type=Path, default=Path('results/_midterm_selection/realtest_nr'))
    parser.add_argument('--methods', nargs='*', default=PRIMARY_METHODS)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()

    repo = args.repo_root or next(p for p in Path(__file__).resolve().parents if (p / 'basicsr').is_dir())
    repo = repo.resolve()
    real_files = image_files(repo / args.real_dir)
    expected = {image_key(p) for p in real_files}
    if len(real_files) != 500:
        raise ValueError(f'Expected 500 Real-Test images, found {len(real_files)}')
    output_root = repo / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for method in args.methods:
        files = image_files(repo / DEFAULT_METHODS[method])
        if {image_key(p) for p in files} != expected or len(files) != len(real_files):
            raise ValueError(f'{method}: filenames do not match the 500-image Real-Test set')
        if args.limit is not None:
            files = files[:args.limit]
        evaluate_method(method, files, output_root, device, args.workers, args.batch_size)


if __name__ == '__main__':
    main()
