"""Compare cached real-test outputs at full scene scale and unresized native crops."""
import csv
import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TOP20_DIR = REPO_ROOT / 'research/017_maritime_lora/paper_top20'
TOOLS_DIR = REPO_ROOT / 'research/017_maritime_lora/tools'
SPEC = importlib.util.spec_from_file_location('top20_comparison', TOOLS_DIR / 'build_top20_comparison.py')
TOP20 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOP20)

METHODS = [
    ('Hazy input', None),
    ('015e frozen base', 'results/015e_MaritimeSFNetV2_100k_base_realtest'),
    ('017n conservative', 'results/017n_MaritimeLoRA_PairedCoOp3_Veil_015e_2400_B4G1_realtest'),
    ('017o strong real', 'results/017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_2400_B4G1_realtest'),
    ('018a control @8k', 'results/018a_015e_control_8k_realtest'),
    ('018e pseudo @2k', 'results/018e_015e_PseudoBase_LoRAConservative_2k_realtest'),
]
SCENES = [
    ('126.jpeg', 'paper candidate: open sea'),
    ('385.jpeg', 'paper candidate: distant bridge'),
    ('100.jpeg', 'paper candidate: container ship'),
    ('454.jpeg', 'paper candidate: skyline'),
    ('396.jpeg', 'paper candidate: cargo ship'),
    ('243.jpeg', 'paper candidate: harbor details'),
    ('430.jpeg', 'caution: darkened trees and sky'),
    ('137.jpeg', 'caution: color shift and high-frequency gain'),
]


def read_metrics(result):
    if result is None:
        return {}
    with (REPO_ROOT / result / 'realtest_per_image.csv').open(newline='') as handle:
        return {row['name']: row for row in csv.DictReader(handle)}


def main():
    selection_path = TOP20_DIR / '017o_top20.csv'
    with selection_path.open(newline='') as handle:
        selected = {row['filename']: row for row in csv.DictReader(handle)}
    metrics = {label: read_metrics(result) for label, result in METHODS}
    output_root = REPO_ROOT / 'results/018_photometric_pt'
    full_rows, crop_rows, records = [], [], []
    for filename, role in SCENES:
        selection = selected[filename]
        x, y, size = (int(selection[key]) for key in ('crop_x', 'crop_y', 'crop_size'))
        images = []
        for label, result in METHODS:
            source = REPO_ROOT / f'datasets/OWH/real-test/{filename}' if result is None else (
                REPO_ROOT / result / 'visualization/OWH-real-test' / f'{Path(filename).stem}.png')
            image = TOP20.read_bgr(source)
            images.append((label, result, source, image))
        shape = images[0][3].shape
        assert all(image.shape == shape for _, _, _, image in images), filename
        full_panels, crop_panels = [], []
        for label, result, source, image in images:
            record = metrics[label].get(filename, {})
            subtitle = 'Original OWH real-test' if result is None else (
                f'F {float(record["fade"]):.3f} | N {float(record["niqe"]):.3f} | '
                f'B {float(record["brisque"]):.2f}')
            full_panels.append(TOP20.panel(image, f'{filename} | {label}', subtitle, target_width=480))
            crop = image[y:y + size, x:x + size]
            assert crop.shape[:2] == (size, size), (filename, label, crop.shape)
            crop_panels.append(TOP20.panel(crop, f'{filename} | {label}', '1:1 native pixels; no resize'))
            records.append({
                'filename': filename, 'role': role, 'method': label,
                'source': str(source.relative_to(REPO_ROOT)), 'sha256': TOP20.sha256(source),
                'crop_x': x, 'crop_y': y, 'crop_size': size,
            })
        full_rows.append(TOP20.join_panels(full_panels))
        crop_rows.append(TOP20.join_panels(crop_panels))
    full_path = output_root / 'final_real_8scenes.png'
    crop_path = output_root / 'final_real_8scenes_native1to1.png'
    TOP20.save_png(full_path, TOP20.stack_rows(
        full_rows, 'Final real maritime comparison: base, CLIP-LoRA and 018 alternatives',
        'Full-scene panels are resized for layout only; original PNG paths and hashes are in visual_audit_manifest.json.'))
    TOP20.save_png(crop_path, TOP20.stack_rows(
        crop_rows, 'Final real maritime comparison: native-pixel audit',
        'Every crop uses identical source coordinates from the 017o Top20 audit; no crop is resized.'))
    manifest = {
        'n_scenes': len(SCENES), 'n_source_images': len(records),
        'selection_csv': str(selection_path.relative_to(REPO_ROOT)),
        'selection_csv_sha256': TOP20.sha256(selection_path),
        'full_scene_sheet': str(full_path.relative_to(REPO_ROOT)),
        'full_scene_sheet_sha256': TOP20.sha256(full_path),
        'native_crop_sheet': str(crop_path.relative_to(REPO_ROOT)),
        'native_crop_sheet_sha256': TOP20.sha256(crop_path),
        'crop_policy': '017o Top20 fixed coordinates; identical for every method',
        'source_images': records,
    }
    manifest_path = REPO_ROOT / 'research/018_photometric_pt/visual_audit_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Saved {full_path}, {crop_path} and {manifest_path}')


if __name__ == '__main__':
    main()
