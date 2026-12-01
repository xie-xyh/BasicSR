"""Extract official OWH 2,711-pair PSNR/SSIM from completed BasicSR test logs."""
import hashlib
import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS = [
    'options/test/MaritimeSFNet/test_MaritimeSFNet_015e_owh_official.yml',
    'options/test/MaritimeSFNet/test_MaritimeSFNet_018a_control_owh_official.yml',
    'options/test/MaritimeLoRA/test_MaritimeLoRA_017o_owh_official.yml',
    'options/test/MaritimeLoRA/test_MaritimeLoRA_017n_owh_official.yml',
]
EXPECTED_COUNTS = {'OWH-Dense-test': 905, 'OWH-Mist-test': 892, 'OWH-Moderate-test': 914}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def parse_log(path):
    counts, metrics = {}, {}
    current = None
    for line in path.read_text().splitlines():
        line = line.strip()
        if 'Number of test images in ' in line:
            dataset, count = line.split('Number of test images in ', 1)[1].split(': ')
            counts[dataset] = int(count)
        elif 'INFO: Validation ' in line:
            current = line.split('INFO: Validation ', 1)[1]
            metrics[current] = {}
        elif current is not None and line.startswith('# psnr:'):
            metrics[current]['psnr'] = float(line.split(':', 1)[1].split()[0])
        elif current is not None and line.startswith('# ssim:'):
            metrics[current]['ssim'] = float(line.split(':', 1)[1].split()[0])
    assert counts == EXPECTED_COUNTS, (path, counts)
    assert set(metrics) == set(EXPECTED_COUNTS), (path, metrics)
    assert all(set(values) == {'psnr', 'ssim'} for values in metrics.values()), (path, metrics)
    return counts, metrics


def main():
    rows = []
    for relative in CONFIGS:
        config_path = REPO_ROOT / relative
        config = yaml.safe_load(config_path.read_text())
        result_dir = REPO_ROOT / 'results' / config['name']
        logs = sorted(result_dir.glob(f'test_{config["name"]}_*.log'))
        assert logs, f'No test log found in {result_dir}'
        log_path = logs[-1]
        if len(logs) > 1:
            print(f'[INFO] {config["name"]}: using latest log {log_path.name}')
        counts, metrics = parse_log(log_path)
        ckpt = REPO_ROOT / config['path']['pretrain_network_g']
        rows.append({
            'name': config['name'], 'config': relative, 'config_sha256': sha256(config_path),
            'checkpoint': config['path']['pretrain_network_g'], 'checkpoint_sha256': sha256(ckpt),
            'param_key': config['path']['param_key_g'], 'log': str(log_path.relative_to(REPO_ROOT)),
            'log_sha256': sha256(log_path), 'counts': counts, 'metrics': metrics,
        })
    total = sum(EXPECTED_COUNTS.values())
    assert total == 2711
    base = rows[0]['metrics']
    lines = [
        '# OWH 官方 2,711 对合成图终评', '',
        'BasicSR `test.py`，RGB、原尺寸、crop_border=0；无旋转或翻转集成。Dense/Mist/Moderate 分别为 905/892/914 对。括号表示相对 015e 的 PSNR 差值。', '',
        '| 模型 | Dense PSNR / SSIM | Mist PSNR / SSIM | Moderate PSNR / SSIM | 加权 PSNR (Δ) |',
        '|---|---:|---:|---:|---:|',
    ]
    for row in rows:
        cells = []
        for subset in ('Dense', 'Mist', 'Moderate'):
            values = row['metrics'][f'OWH-{subset}-test']
            delta = values['psnr'] - base[f'OWH-{subset}-test']['psnr']
            cells.append(f'{values["psnr"]:.4f} ({delta:+.4f}) / {values["ssim"]:.4f}')
        weighted = sum(
            row['metrics'][name]['psnr'] * EXPECTED_COUNTS[name]
            for name in EXPECTED_COUNTS
        ) / total
        base_weighted = sum(
            base[name]['psnr'] * EXPECTED_COUNTS[name]
            for name in EXPECTED_COUNTS
        ) / total
        lines.append(f'| {row["name"]} | ' + ' | '.join(cells) + f' | {weighted:.4f} ({weighted - base_weighted:+.4f}) |')
    lines.extend(['', '## 日志与配置', ''])
    for row in rows:
        lines.append(f'- `{row["name"]}`：`{row["log"]}`；配置 `{row["config"]}`；checkpoint `{row["checkpoint"]}` (`{row["param_key"]}`).')
    out_md = REPO_ROOT / 'research/018_photometric_pt/official_synthetic_comparison.md'
    out_json = REPO_ROOT / 'research/018_photometric_pt/official_synthetic_comparison.json'
    out_md.write_text('\n'.join(lines) + '\n')
    out_json.write_text(json.dumps(rows, indent=2) + '\n')
    print(f'Saved {out_md} and {out_json}')


if __name__ == '__main__':
    main()
