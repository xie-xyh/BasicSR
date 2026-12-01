"""Verify final model, metric, visual and SwanLab evidence; fail on partial artifacts."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DOC_ROOT = REPO_ROOT / 'research/018_photometric_pt'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def main():
    checks = []

    def require(condition, message):
        if not condition:
            raise AssertionError(message)

    smoke = load_json(DOC_ROOT / 'verification.json')
    for key in ('config_audit', 'augmentation_unit', 'gt_passthrough'):
        require(smoke[key] == 'pass', f'018a/b smoke failed: {key}')
    for model, record in smoke['two_gpu_smoke'].items():
        require(record['exit_code'] == 0 and record['ema_strict_reload'] is True, model)
        require(record['mixed_validation'] is True and record['smoke_artifacts_cleaned'] is True, model)
    plain = load_json(DOC_ROOT / 'plain_eval_verification.json')
    for key in ('plain_backbone_strict_load', 'base_vis_diagnostics', 'real_and_synthetic_eval', 'visual_audits'):
        require(plain[key] == 'pass', f'Plain-backbone regression failed: {key}')
    require((DOC_ROOT / plain['smoke_log']).is_file(), 'Missing plain-backbone smoke log')
    pseudo = load_json(DOC_ROOT / 'pseudo_verification.json')
    for key in ('dataset_gt_alignment', 'supervised_lora_smoke', 'ema_checkpoint'):
        require(pseudo[key] == 'pass', f'Pseudo-pair smoke failed: {key}')
    audit = load_json(DOC_ROOT / 'pseudo_bila_audit_summary.json')
    require(audit['n_input'] == 1858 and audit['n_accepted'] == 1609 and audit['n_rejected'] == 249, 'Pseudo audit mismatch')
    for key, count in (('pseudo_bila_accepted.txt', 1609), ('pseudo_bila_rejected.txt', 249)):
        actual = sum(1 for line in (DOC_ROOT / key).read_text().splitlines() if line.strip())
        require(actual == count, f'{key}: expected {count}, got {actual}')
    checks.append('018a/b dual-GPU smoke, plain real+synthetic regression and 1609/249 pseudo-pair audit')

    manifest = load_json(DOC_ROOT / 'weights_manifest.json')
    require(len(manifest['models']) == 6, 'Expected six model entries')
    for model in manifest['models']:
        path = REPO_ROOT / model['path']
        require(path.is_file(), f'Missing checkpoint: {path}')
        require(path.stat().st_size == model['bytes'], f'Checkpoint size mismatch: {path}')
        require(sha256(path) == model['sha256'], f'Checkpoint hash mismatch: {path}')
        state = torch.load(path, map_location='cpu')[manifest['state_key']]
        require(len(state) == model['tensors'], f'Tensor count mismatch: {path}')
        require(sum(value.numel() for value in state.values()) == model['stored_parameter_values'], path)
        require(all(torch.isfinite(value).all() for value in state.values()), f'Nonfinite weights: {path}')
        for key in ('train_config', 'real_evaluation'):
            require((REPO_ROOT / model[key]).is_file(), f'Missing {key} for {model["id"]}')
        require(model['swanlab'].startswith('https://swanlab.cn/@xieyh/'), model['id'])
    checks.append('6 checkpoints: SHA256, size, tensor count, finite values and SwanLab links')

    for method in ('017n', '017o'):
        model = next(item for item in manifest['models'] if item['id'] == method)
        train = yaml.safe_load((REPO_ROOT / model['train_config']).read_text())
        test = yaml.safe_load((REPO_ROOT / model['test_config']).read_text())
        require(train['network_g'] == test['network_g'], f'Train/test network mismatch: {method}')
        require(test['path']['pretrain_network_g'] == model['path'], method)
        require(test['path']['param_key_g'] == manifest['state_key'], method)
        require(test['path']['strict_load_g'] is False, method)
    checks.append('017n/o official test networks exactly match their training networks')

    comparison = load_json(DOC_ROOT / 'evaluation_comparison.json')
    require(len(comparison) == 7, f'Expected base plus six candidates, got {len(comparison)}')
    for row in comparison:
        require(row['n_real'] == 500 and row['syn_dense_v2_n'] == 94, row['label'])
        source = REPO_ROOT / row['source']
        require(source.is_file(), source)
        per_image = source.parent / 'realtest_per_image.csv'
        require(sum(1 for _ in per_image.open()) == 501, f'Incomplete per-image CSV: {per_image}')
    require(any(row['label'] == '018a control @8k' for row in comparison), 'Missing 018a@8k')
    checks.append('7 real-test summaries: all 500 images and 94 synthetic pairs complete')

    stats = load_json(DOC_ROOT / 'paired_realtest_statistics.json')
    require(stats['n_real'] == 500 and stats['bootstrap_samples'] == 5000, 'Paired statistics incomplete')
    require(len(stats['models']) == len(comparison) - 1, 'Paired statistics do not match model table')
    checks.append('Paired fixed-seed bootstrap statistics are complete')

    visual = load_json(DOC_ROOT / 'visual_audit_manifest.json')
    require(visual['n_scenes'] == 8 and visual['n_source_images'] == 48, 'Visual manifest incomplete')
    for record in visual['source_images']:
        source = REPO_ROOT / record['source']
        require(source.is_file(), source)
        require(sha256(source) == record['sha256'], f'Visual source changed: {source}')
    for key in ('full_scene_sheet', 'native_crop_sheet'):
        path = REPO_ROOT / visual[key]
        require(path.is_file(), path)
        require(sha256(path) == visual[f'{key}_sha256'], f'Visual sheet changed: {path}')
    checks.append('48 original-resolution visual sources and two audit sheets verified by SHA256')

    official = load_json(DOC_ROOT / 'official_synthetic_comparison.json')
    require(len(official) == 4, 'Expected 015e, 018a, 017o and 017n official tests')
    checkpoints = {model['path']: model['sha256'] for model in manifest['models']}
    for row in official:
        require(sum(row['counts'].values()) == 2711, row['name'])
        require(row['counts'] == {'OWH-Dense-test': 905, 'OWH-Mist-test': 892, 'OWH-Moderate-test': 914}, row['name'])
        require(checkpoints[row['checkpoint']] == row['checkpoint_sha256'], row['name'])
        require(sha256(REPO_ROOT / row['checkpoint']) == row['checkpoint_sha256'], row['name'])
        require(sha256(REPO_ROOT / row['config']) == row['config_sha256'], row['name'])
        require(sha256(REPO_ROOT / row['log']) == row['log_sha256'], row['name'])
        require(len(row['metrics']) == 3, row['name'])
    checks.append('Official Dense/Mist/Moderate 2,711-pair results and source hashes complete')

    for relative in ('run_018a_control/swanlab/console.log', 'run_018e_conservative_lora/console.log'):
        text = (DOC_ROOT / relative).read_text()
        require('Upload complete:' in text, f'SwanLab upload not finished: {relative}')
    checks.append('018a and 018e local SwanLab bridges confirm completed uploads')

    output = {
        'status': 'passed',
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'git_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT, text=True).strip(),
        'checks': checks,
    }
    output_path = DOC_ROOT / 'delivery_verification.json'
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
