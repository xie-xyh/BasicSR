import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from basicsr.archs.haze_prompt_arch import HazePromptLearner


class PromptEvaluationDataset(Dataset):

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record['path']) as image:
            image = image.convert('RGB').resize((256, 256), Image.Resampling.LANCZOS)
            array = np.array(image)
        tensor = torch.from_numpy(np.ascontiguousarray(array)).float().permute(2, 0, 1) / 255.0
        tensor = F.interpolate(
            tensor.unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False, antialias=True).squeeze(0)
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]
        tensor = (tensor - mean) / std
        return tensor, index


def collect_records(dataset_root):
    records = []
    for subset in ('Mist', 'Moderate', 'Dense'):
        for category, label in (('hazy', 0), ('clear', 1)):
            folder = dataset_root / subset / 'test' / category
            paths = sorted(path for path in folder.iterdir() if path.is_file() and not path.name.startswith('.'))
            if not paths:
                raise RuntimeError(f'No images found in {folder}.')
            for path in paths:
                records.append({
                    'dataset': f'OWH-{subset}-test',
                    'subset': subset,
                    'category': category,
                    'path': str(path),
                    'label': label,
                })
    folder = dataset_root / 'real-test'
    paths = sorted(path for path in folder.iterdir() if path.is_file() and not path.name.startswith('.'))
    if not paths:
        raise RuntimeError(f'No images found in {folder}.')
    for path in paths:
        records.append({
            'dataset': 'OWH-real-test',
            'subset': 'real-test',
            'category': 'hazy',
            'path': str(path),
            'label': 0,
        })
    return records


def classification_stats(records):
    probabilities = np.array([record['p_haze'] for record in records])
    labels = np.array([record['label'] for record in records])
    predictions = (probabilities < 0.5).astype(np.int64)
    target_probabilities = np.where(labels == 0, probabilities, 1 - probabilities)
    correct = predictions == labels
    return {
        'count': len(records),
        'accuracy': float(correct.mean()),
        'correct': int(correct.sum()),
        'errors': int((~correct).sum()),
        'mean_target_probability': float(target_probabilities.mean()),
        'mean_p_hazy': float(probabilities.mean()),
        'std_p_hazy': float(probabilities.std()),
        'median_p_hazy': float(np.median(probabilities)),
        'p10_p_hazy': float(np.quantile(probabilities, 0.1)),
        'p90_p_hazy': float(np.quantile(probabilities, 0.9)),
    }


def summarize(records):
    summary = {}
    for dataset_name in ('OWH-Mist-test', 'OWH-Moderate-test', 'OWH-Dense-test', 'OWH-real-test'):
        dataset_records = [record for record in records if record['dataset'] == dataset_name]
        result = {}
        for category in ('hazy', 'clear'):
            category_records = [record for record in dataset_records if record['category'] == category]
            if category_records:
                result[category] = classification_stats(category_records)
        result['overall_accuracy'] = classification_stats(dataset_records)['accuracy']
        summary[dataset_name] = result
    synthetic = [record for record in records if record['dataset'] != 'OWH-real-test']
    summary['OWH-synthetic-all'] = {
        'hazy': classification_stats([record for record in synthetic if record['category'] == 'hazy']),
        'clear': classification_stats([record for record in synthetic if record['category'] == 'clear']),
        'overall_accuracy': classification_stats(synthetic)['accuracy'],
    }
    return summary


def evaluate(args):
    records = collect_records(args.dataset_root)
    loader = DataLoader(
        PromptEvaluationDataset(records),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    model = HazePromptLearner(
        clip_model='ViT-B/32',
        clip_download_root=args.clip_download_root,
        prompt_init=str(args.prompt),
    ).to(args.device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    all_probabilities = np.zeros((len(records), 2), dtype=np.float64)
    seen = np.zeros(len(records), dtype=bool)
    processed = 0
    print(f'Evaluating {len(records)} images in {len(loader)} batches.', flush=True)
    with torch.no_grad():
        for images, indices in loader:
            probabilities = model(images.to(args.device, non_blocking=True)).softmax(dim=-1).cpu().numpy()
            processed += len(indices)
            batch_indices = indices.numpy()
            all_probabilities[batch_indices] = probabilities
            seen[batch_indices] = True
            for index, probability in zip(indices.tolist(), probabilities):
                records[index]['p_hazy'] = float(probability[0])
                records[index]['p_clean'] = float(probability[1])
                records[index]['prediction'] = 'hazy' if probability[0] >= 0.5 else 'clear'
                records[index]['correct'] = bool((probability[0] >= 0.5) == (records[index]['label'] == 0))

    if processed != len(records) or not seen.all():
        raise RuntimeError(f'Processed {processed} images; missing {np.count_nonzero(~seen)} predictions.')
    for index, record in enumerate(records):
        probability = all_probabilities[index]
        record['p_haze'] = float(probability[0])
        record['p_clean'] = float(probability[1])
        record['prediction'] = 'hazy' if probability[0] >= 0.5 else 'clear'
        record['correct'] = bool((probability[0] >= 0.5) == (record['label'] == 0))

    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        'prompt': str(args.prompt.resolve()),
        'clip_model': 'ViT-B/32',
        'threshold': 0.5,
        'image_count': len(records),
        'preprocessing': 'RGB -> LANCZOS 256x256 -> bilinear antialias 224x224 -> CLIP normalization',
        'results': summarize(records),
    }
    with (args.output / 'summary.json').open('w') as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    with (args.output / 'predictions.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate the OWH haze prompt on synthetic and real OWH test images.')
    parser.add_argument('--dataset-root', type=Path, default=Path('datasets/OWH'))
    parser.add_argument(
        '--prompt', type=Path, default=Path('experiments/016a_HazePrompt_OWHunpaired_8k_B16G1/haze_prompt.pth'))
    parser.add_argument('--clip-download-root', default='experiments/pretrained_models/clip')
    parser.add_argument('--output', type=Path, default=Path('results/016a_haze_prompt_classification'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--num-workers', type=int, default=8)
    evaluate(parser.parse_args())
