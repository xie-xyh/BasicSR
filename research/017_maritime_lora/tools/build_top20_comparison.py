"""Select per-experiment NR-metric Top-K cases and build publication comparison sheets."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
BASE_RESULT = 'results/015e_MaritimeSFNetV2_100k_base_realtest'
EXPERIMENTS = {
    '017o': {
        'label': 'Paired CoOp3 + Veil + cosine lock',
        'result': 'results/017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_2400_B4G1_realtest',
        'config': 'options/train/MaritimeLoRA/train_MaritimeLoRA_017o_paired_coop3_veil_cos.yml',
        'ckpt': 'experiments/017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_2400_B4G1/models/net_g_latest.pth',
    },
    '017n': {
        'label': 'Paired CoOp3 + Veil + inst-norm lock',
        'result': 'results/017n_MaritimeLoRA_PairedCoOp3_Veil_015e_2400_B4G1_realtest',
        'config': 'options/train/MaritimeLoRA/train_MaritimeLoRA_017n_paired_coop3_veil.yml',
        'ckpt': 'experiments/017n_MaritimeLoRA_PairedCoOp3_Veil_015e_2400_B4G1/models/net_g_latest.pth',
    },
    '017q': {
        'label': 'Zero-Shot QA + Veil + calibrated cosine lock',
        'result': 'results/017q_MaritimeLoRA_ZSQA_VeilCosCal_015e_2400_B4G1_realtest',
        'config': 'options/train/MaritimeLoRA/train_MaritimeLoRA_017q_zs_qa_veil_cos_cal.yml',
        'ckpt': 'experiments/017q_MaritimeLoRA_ZSQA_VeilCosCal_015e_2400_B4G1/models/net_g_latest.pth',
    },
}
LOWER_BETTER = ('fade', 'niqe', 'brisque', 'niqe_640', 'brisque_640')
HIGHER_BETTER = ('musiq', 'maniqa', 'clipiqa')
RANK_METRICS = ('fade', 'niqe', 'brisque')
IMAGE_DIR = Path('visualization/OWH-real-test')
PRIMARY_SHOWCASE = [
    ('126.jpeg', '开阔海面、船体与礁石；去雾自然且曝光变化相对温和'),
    ('385.jpeg', '长桥透视与远景桥塔；清晰度和纵深感提升直观'),
    ('100.jpeg', '浓雾集装箱船；船体轮廓与集装箱颜色恢复显著'),
    ('454.jpeg', '城市天际线与江面；远景层次提升，自动审计无标记'),
    ('396.jpeg', '大型货轮；从浓雾遮蔽到船体可见的变化直观'),
    ('243.jpeg', '港机与船体细节丰富；也是 017n 第 1，适合跨模型同图比较'),
]
CROSS_MODEL_SHOWCASE = ('243.jpeg', '454.jpeg', '055.jpeg', '174.jpeg')
VISUAL_CAUTION = [
    ('430.jpeg', '去雾幅度大，但树冠和天空明显压暗；可作强适应示例，不宜单独证明自然度。'),
    ('137.jpeg / 234.jpeg', '蓝紫色温增强明显；不宜单独支撑“无偏色”的表述。'),
    ('302.jpeg / 259.jpeg', '主体更突出，但整体曝光下压较强；投稿前需与同场基座并排检查。'),
    ('174.jpeg / 204.jpeg', '原始场景偏暗，LoRA 后进一步压暗；保留作对照，不列入六张主图。'),
    ('385.jpeg / 444.jpeg / 455.jpeg', '同为在建桥梁的相近场景，主文版面只建议保留一个代表。'),
    ('432.jpeg / 055.jpeg / 208.jpeg', '相似船舶场景且部分 sHF 较高，建议只留一个代表并附 1:1 局部图。'),
]


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f'No rows to write: {path}')
    fields = fieldnames or list(rows[0])
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_bgr(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f'Cannot read image: {path}')
    return image


def put_fitted_text(canvas, text, x, y, max_width, scale, color, thickness=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    while scale > 0.28:
        (width, _), _ = cv2.getTextSize(text, font, scale, thickness)
        if width <= max_width:
            break
        scale -= 0.025
    cv2.putText(canvas, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def panel(image, title, subtitle, target_width=None, bar_height=64):
    if target_width is not None and image.shape[1] != target_width:
        height = max(1, round(image.shape[0] * target_width / image.shape[1]))
        interpolation = cv2.INTER_AREA if image.shape[1] > target_width else cv2.INTER_CUBIC
        image = cv2.resize(image, (target_width, height), interpolation=interpolation)
    width = image.shape[1]
    canvas = np.full((image.shape[0] + bar_height, width, 3), 248, dtype=np.uint8)
    canvas[bar_height:] = image
    scale = max(0.42, min(0.60, width / 1050))
    put_fitted_text(canvas, title, 10, 23, width - 20, scale, (18, 24, 34), 2)
    put_fitted_text(canvas, subtitle, 10, 49, width - 20, scale * 0.82, (38, 75, 125), 1)
    return canvas


def join_panels(panels, separator=6):
    max_height = max(p.shape[0] for p in panels)
    padded = []
    for item in panels:
        if item.shape[0] < max_height:
            pad = np.full((max_height - item.shape[0], item.shape[1], 3), 255, dtype=np.uint8)
            item = np.concatenate([item, pad], axis=0)
        padded.append(item)
    sep = np.full((max_height, separator, 3), 255, dtype=np.uint8)
    output = []
    for index, item in enumerate(padded):
        if index:
            output.append(sep)
        output.append(item)
    return np.concatenate(output, axis=1)


def save_png(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(f'Failed to write {path}')


def metric_value(row, name):
    value = float(row[name])
    if not math.isfinite(value):
        raise ValueError(f'Non-finite {name} in {row["name"]}')
    return value


def build_rows(exp, lora_rows, base_rows):
    output = []
    for lora in lora_rows:
        name = lora['name']
        base = base_rows[name]
        row = {
            'experiment': exp,
            'filename': name,
            'stem': Path(name).stem,
            'hazy_path': f'datasets/OWH/real-test/{name}',
            'base_path': f'{BASE_RESULT}/{IMAGE_DIR}/{Path(name).stem}.png',
            'lora_path': f'{EXPERIMENTS[exp]["result"]}/{IMAGE_DIR}/{Path(name).stem}.png',
        }
        for metric in LOWER_BETTER:
            base_value = metric_value(base, metric)
            lora_value = metric_value(lora, metric)
            improvement = base_value - lora_value
            row[f'base_{metric}'] = base_value
            row[f'lora_{metric}'] = lora_value
            row[f'improve_{metric}'] = improvement
            row[f'reduction_{metric}_pct'] = 100 * improvement / max(abs(base_value), 1e-12)
        for metric in HIGHER_BETTER:
            base_value = metric_value(base, metric)
            lora_value = metric_value(lora, metric)
            row[f'base_{metric}'] = base_value
            row[f'lora_{metric}'] = lora_value
            row[f'improve_{metric}'] = lora_value - base_value
        row['composite_reduction_pct'] = float(np.mean([
            row[f'reduction_{metric}_pct'] for metric in RANK_METRICS
        ]))
        row['eligible_all_three_improved'] = int(all(row[f'improve_{m}'] > 0 for m in RANK_METRICS))
        row['base_smooth_hf'] = metric_value(base, 'smooth_hf')
        row['lora_smooth_hf'] = metric_value(lora, 'smooth_hf')
        row['smooth_hf_ratio_vs_base'] = metric_value(lora, 'smooth_hf_ratio')
        row['base_dark_clip_pct'] = metric_value(base, 'dark_clip_pct')
        row['lora_dark_clip_pct'] = metric_value(lora, 'dark_clip_pct')
        row['dark_clip_change_pp'] = row['lora_dark_clip_pct'] - row['base_dark_clip_pct']
        row['delta_l1_vs_base'] = metric_value(lora, 'delta_l1')
        for channel in ('r', 'g', 'b'):
            row[f'shift_{channel}'] = metric_value(lora, f'shift_{channel}')
        row['rgb_shift_span'] = max(row['shift_r'], row['shift_g'], row['shift_b']) - min(
            row['shift_r'], row['shift_g'], row['shift_b'])
        flags = []
        if row['smooth_hf_ratio_vs_base'] > 1.50:
            flags.append('sHF>1.50x')
        if row['dark_clip_change_pp'] > 0.50:
            flags.append(f'dark+{row["dark_clip_change_pp"]:.2f}pp')
        if row['rgb_shift_span'] > 0.01:
            flags.append('RGB-imbalance')
        if row['improve_niqe_640'] <= 0 or row['improve_brisque_640'] <= 0:
            flags.append('@640-regression')
        row['audit_flags'] = ';'.join(flags)
        output.append(row)
    eligible = sorted(
        (r for r in output if r['eligible_all_three_improved']),
        key=lambda r: (-r['composite_reduction_pct'], r['filename']))
    for rank, row in enumerate(eligible, 1):
        row['eligible_rank'] = rank
    selected = eligible[:20]
    for rank, row in enumerate(selected, 1):
        row['rank'] = rank
    selected_names = {r['filename'] for r in selected}
    for row in output:
        row['selected_top20'] = int(row['filename'] in selected_names)
        row.setdefault('eligible_rank', '')
        row.setdefault('rank', '')
    output.sort(key=lambda r: (r['eligible_rank'] == '', r['eligible_rank'] or 0, r['filename']))
    return output, selected


def best_native_crop(hazy, base, lora, crop_size):
    height, width = hazy.shape[:2]
    size = min(crop_size, height, width)
    if size == height and size == width:
        return 0, 0, size
    diff = np.mean(np.abs(lora.astype(np.float32) - base.astype(np.float32)), axis=2) / 255.0
    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 3.0)
    diff_scale = max(float(np.percentile(diff, 95)), 1e-6)
    edge_scale = max(float(np.percentile(edge, 95)), 1e-6)
    score_map = 0.65 * np.clip(diff / diff_scale, 0, 2) + 0.35 * np.clip(edge / edge_scale, 0, 2)
    integral = cv2.integral(score_map)
    stride = max(16, size // 4)
    margin_x = min(width // 20, max(0, (width - size) // 2))
    margin_y = min(height // 20, max(0, (height - size) // 2))
    xs = list(range(margin_x, width - size - margin_x + 1, stride))
    ys = list(range(margin_y, height - size - margin_y + 1, stride))
    if not xs:
        xs = [(width - size) // 2]
    if not ys:
        ys = [(height - size) // 2]
    if xs[-1] != width - size - margin_x:
        xs.append(width - size - margin_x)
    if ys[-1] != height - size - margin_y:
        ys.append(height - size - margin_y)
    best = (-1.0, 0, 0)
    for y in ys:
        for x in xs:
            score = integral[y + size, x + size] - integral[y, x + size] - integral[y + size, x] + integral[y, x]
            score /= size * size
            if score > best[0]:
                best = (score, x, y)
    return best[1], best[2], size


def full_triplet(row, images, target_width, native=False):
    hazy, base, lora = images
    suffix = '1:1 native crop' if native else f'{hazy.shape[1]}x{hazy.shape[0]} OWH real-test'
    width = None if native else min(target_width, hazy.shape[1])
    p1 = panel(hazy, f'#{row["rank"]:02d} {row["filename"]} | Hazy input', suffix, width)
    base_metrics = (f'F {row["base_fade"]:.3f} | N {row["base_niqe"]:.3f} | '
                    f'B {row["base_brisque"]:.2f}')
    p2 = panel(base, '015e frozen base (no fine-tuning)', base_metrics, width)
    lora_metrics = (f'F {row["lora_fade"]:.3f} (-{row["improve_fade"]:.3f}) | '
                    f'N {row["lora_niqe"]:.3f} (-{row["improve_niqe"]:.3f}) | '
                    f'B {row["lora_brisque"]:.2f} (-{row["improve_brisque"]:.2f})')
    p3 = panel(lora, f'{row["experiment"]} LoRA fine-tuned', lora_metrics, width)
    return join_panels([p1, p2, p3])


def sheet_header(width, title, subtitle):
    header = np.full((82, width, 3), 235, dtype=np.uint8)
    put_fitted_text(header, title, 14, 31, width - 28, 0.76, (15, 25, 45), 2)
    put_fitted_text(header, subtitle, 14, 62, width - 28, 0.52, (45, 65, 90), 1)
    return header


def stack_rows(rows, title, subtitle):
    width = max(row.shape[1] for row in rows)
    padded = []
    for row in rows:
        if row.shape[1] < width:
            row = np.concatenate(
                [row, np.full((row.shape[0], width - row.shape[1], 3), 255, dtype=np.uint8)], axis=1)
            padded.append(row)
        else:
            padded.append(row)
    separator = np.full((7, width, 3), 215, dtype=np.uint8)
    parts = [sheet_header(width, title, subtitle)]
    for row in padded:
        parts.extend([row, separator])
    return np.concatenate(parts[:-1], axis=0)


def cross_model_row(primary_row, lookup_by_exp):
    name = primary_row['filename']
    paths = [REPO_ROOT / primary_row['hazy_path'], REPO_ROOT / primary_row['base_path']]
    paths.extend(REPO_ROOT / lookup_by_exp[exp][name]['lora_path'] for exp in ('017n', '017o', '017q'))
    images = [read_bgr(path) for path in paths]
    target_width = 350
    subtitles = [
        'OWH real-test',
        f'F {primary_row["base_fade"]:.3f} | N {primary_row["base_niqe"]:.3f} | B {primary_row["base_brisque"]:.2f}',
    ]
    for exp in ('017n', '017o', '017q'):
        row = lookup_by_exp[exp][name]
        subtitles.append(f'F {row["lora_fade"]:.3f} | N {row["lora_niqe"]:.3f} | B {row["lora_brisque"]:.2f}')
    titles = [f'#{primary_row["rank"]:02d} {name} | Hazy', '015e base', '017n conservative', '017o primary', '017q Zero-Shot']
    return join_panels([
        panel(image, title, subtitle, target_width)
        for image, title, subtitle in zip(images, titles, subtitles)
    ])


def make_document(doc_dir, selected_by_exp, all_by_exp, source_hashes):
    lines = [
        '# 017o / 017n / 017q 真实海雾 LoRA 论文选图 Top20',
        '',
        '本目录是 500 张 `OWH/real-test` 上、相对同一 `015e` 未微调基座的逐图筛选记录。主图均按 **数据集原雾图 → 015e 未微调去雾图 → LoRA 微调后去雾图** 排列；另提供五列跨模型对照与 1:1 原像素局部图。',
        '',
        '## 1. 论文优先查看的图',
        '',
        '- **主方案 Top20 总览（017o）**：[`PAPER_MAIN_017o_top20.png`](../../../results/017_paper_top20/overview/PAPER_MAIN_017o_top20.png)',
        '- **人工复核后的六场景主图候选**：[`PAPER_RECOMMENDED_017o_6.png`](../../../results/017_paper_top20/overview/PAPER_RECOMMENDED_017o_6.png)（严格为 017o Top20 子集）',
        '- **同一批 017o Top20 的五列跨模型比较**：[`CROSS_MODEL_017o_top20.png`](../../../results/017_paper_top20/overview/CROSS_MODEL_017o_top20.png)（原图 / 基座 / 017n / 017o / 017q）',
        '- **四场景精简跨模型图**：[`PAPER_CROSS_MODEL_4.png`](../../../results/017_paper_top20/overview/PAPER_CROSS_MODEL_4.png)（243 / 454 / 055 / 174）',
        '- **保守方案 Top20（017n）**：[`017n_top20.png`](../../../results/017_paper_top20/overview/017n_top20.png)',
        '- **Zero-Shot Top20（017q）**：[`017q_top20.png`](../../../results/017_paper_top20/overview/017q_top20.png)',
        '- 每组 `panels/` 保存逐场景三联动图，`native_crops/` 保存完全未缩放的 1:1 局部三联图；论文裁切和伪影复核应优先使用这些文件，不要从总览缩略图截取。',
        '',
        '## 2. 数据来源与模型对应',
        '',
        '| 列 / 实验 | 含义 | 权重或输入 | 逐图指标来源 |',
        '|---|---|---|---|',
        '| Hazy input | 数据集原始真实海雾 | `datasets/OWH/real-test/<文件名>` | 本筛选不重算原图指标 |',
        '| Frozen base | 无 LoRA 微调的 015e | `experiments/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth` (`params_ema`) | `results/015e_MaritimeSFNetV2_100k_base_realtest/realtest_per_image.csv` |',
    ]
    for exp, info in EXPERIMENTS.items():
        lines.append(
            f'| {exp} | {info["label"]} | `{info["ckpt"]}` (`params_ema`) | '
            f'`{info["result"]}/realtest_per_image.csv` |')
    lines.extend([
        '',
        '三组使用完全相同的 500 个文件名、同一基座和相同输入尺寸；所有输出均为对应评估脚本保存的原尺寸 PNG。本脚本**直接读取既有逐图指标，不重跑模型、不重算 pyiqa/FADE**，避免评价器版本或运行差异改变榜单。源 CSV 的 SHA256 见 `manifest.json`。',
        '',
        '## 3. Top20 筛选规则（固定、可复现）',
        '',
        '1. 分别对 `017o`、`017n`、`017q` 独立排名，不把不同实验混成一个池。',
        '2. 主榜仅保留原生分辨率下 **FADE、NIQE、BRISQUE 三项同时优于 015e 基座** 的图片，即 `I_m = base_m - LoRA_m > 0`。',
        '3. 对合格图片计算三项相对改善率的等权均值：',
        '',
        '   `Score(%) = 100 / 3 × Σ_m (base_m - LoRA_m) / |base_m|`，其中 `m ∈ {FADE, NIQE, BRISQUE}`。',
        '',
        '4. 按 `Score` 从高到低取前 20；并列时按文件名升序。分数只用于选图，不是新评价指标，也不参与模型优劣的统计推断。',
        '5. `NIQE@640w / BRISQUE@640w / MUSIQ / MANIQA / CLIP-IQA` 只作辅助审计，不参与主榜排名。`audit_flags` 标出 `sHF>1.50×`、暗部截断增加超过 0.50 个百分点、RGB 偏移不均衡或 @640w 回退，**这些标记不自动淘汰主榜样本**，需结合 1:1 图人工判断。',
        '',
        '| 实验 | 全部图片 | 三指标共同改善候选 | 入选 | Top20 Score 范围 |',
        '|---|---:|---:|---:|---:|',
    ])
    for exp in EXPERIMENTS:
        selected = sorted(selected_by_exp[exp].values(), key=lambda r: r['rank'])
        scores = [r['composite_reduction_pct'] for r in selected]
        lines.append(
            f'| {exp} | {len(all_by_exp[exp])} | {sum(r["eligible_all_three_improved"] for r in all_by_exp[exp])} | '
            f'{len(selected)} | {min(scores):.2f}% – {max(scores):.2f}% |')
    lines.extend([
        '',
        '## 4. Top20 图片清单与指标变化',
        '',
        '下表所有 `ΔF / ΔN / ΔB` 均定义为 **基座值 − LoRA 值**，正数表示改善；`sHF` 为 LoRA 相对基座的平滑区高频比值。完整精度、@640w 和其余无参考指标见同目录 CSV。',
        '',
    ])
    for exp in EXPERIMENTS:
        lines.extend([
            f'### {exp} — {EXPERIMENTS[exp]["label"]}',
            '',
            '| Rank | 图片 | Score | FADE base→LoRA (Δ) | NIQE base→LoRA (Δ) | BRISQUE base→LoRA (Δ) | sHF | 审计提示 |',
            '|---:|---|---:|---:|---:|---:|---:|---|',
        ])
        for row in sorted(selected_by_exp[exp].values(), key=lambda r: r['rank']):
            lines.append(
                f'| {row["rank"]} | `{row["filename"]}` | {row["composite_reduction_pct"]:.2f}% | '
                f'{row["base_fade"]:.3f}→{row["lora_fade"]:.3f} (**+{row["improve_fade"]:.3f}**) | '
                f'{row["base_niqe"]:.3f}→{row["lora_niqe"]:.3f} (**+{row["improve_niqe"]:.3f}**) | '
                f'{row["base_brisque"]:.2f}→{row["lora_brisque"]:.2f} (**+{row["improve_brisque"]:.2f}**) | '
                f'{row["smooth_hf_ratio_vs_base"]:.3f}× | {row["audit_flags"] or "—"} |')
        lines.append('')
    lines.extend([
        '## 5. 论文使用建议与边界',
        '',
        '### 5.1 人工视觉复核后的主图候选（不改变客观 Top20 排名）',
        '',
        '以下六图均为 `017o` 指标 Top20 的真子集，兼顾场景差异、去雾可辨识度与自然观感；精选图见 `PAPER_RECOMMENDED_017o_6.png`。',
        '',
        '| 图片 | 017o 原排名 | 推荐理由 |',
        '|---|---:|---|',
    ])
    for filename, note in PRIMARY_SHOWCASE:
        row = selected_by_exp['017o'][filename]
        lines.append(f'| `{filename}` | {row["rank"]} | {note} |')
    lines.extend([
        '',
        '- `017n` 跨模型对照优先看 `243 / 454 / 055`：改善较温和，但曝光和颜色更接近基座。',
        '- `017q` 优先看 `190 / 227` 的真实去雾变化；`131` 的高排名主要由 BRISQUE 大幅下降贡献，FADE 仅改善 0.045，不应描述成强去雾案例。',
        '',
        '### 5.2 谨慎使用或避免重复占版面的样本',
        '',
        '| 图片 | 复核意见 |',
        '|---|---|',
    ])
    for filenames, note in VISUAL_CAUTION:
        lines.append(f'| `{filenames}` | {note} |')
    lines.extend([
        '',
        '本次已逐张查看 `017o` 的 20 张三联图，并对高 sHF / 压暗代表样本检查 1:1 局部。未见 Wave-1/2 的彩色沙砾颗粒，但部分图存在明显曝光或色温风格变化，因此客观指标榜与人工推荐名单分开保存。',
        '',
        '### 5.3 引用边界',
        '',
        '- **主文去雾效果图优先用 `017o` Top20**：它展示真实域通透度提升；`017n` 用作“低保真损失”对照，`017q` 用作“无训练提示词 / Zero-Shot”对照。不要将三组各自的 Top20 均值当作全测试集性能。',
        '- **主图说明必须写成“按三指标共同改善筛选的代表性案例”**，不能写成随机抽样；500 图整体均值仍以 `research/017_maritime_lora/README.md` §6.2 为准。',
        '- FADE / NIQE / BRISQUE 都是无参考指标，不保证与人的视觉判断完全一致。特别是 `sHF` 增大可能来自真实细节恢复，也可能来自颗粒，因此交付了同坐标 1:1 局部图；最终投稿前应逐张复核天空、水面和暗部。',
        '- `native_crops/` 的局部坐标由“LoRA−基座差异 + 基座边缘”自动选取，只用于让变化和纹理更容易检查，不改变主榜；坐标保存在 Top20 CSV 的 `crop_x/crop_y/crop_size`。',
        '- 跨模型五列图固定使用 `017o` 的 Top20 场景，便于同图比较；`017n`、`017q` 自己的 Top20 榜单不同，不能混用排名编号。',
        '',
        '## 6. 文件索引与复现',
        '',
        '```text',
        'research/017_maritime_lora/paper_top20/',
        '├── SELECTION.md                 # 本说明与 60 个入选场景的总表',
        '├── selected_top20_all.csv       # 三组 Top20 合并清单（含路径、完整指标、裁切坐标）',
        '├── 017o_top20.csv / 017n_top20.csv / 017q_top20.csv',
        '├── all500/                     # 每组 500 图的改善值、资格与排名，无样本被静默丢弃',
        '└── manifest.json               # 输入 SHA256、路径、数量与产物校验信息',
        '',
        'results/017_paper_top20/',
        '├── overview/                   # 三组 Top20 总览 + 同场景五列跨模型总览',
        '├── panels/<实验>/              # 逐场景三联动图',
        '└── native_crops/<实验>/        # 逐场景 1:1 三联图与 20 行审计总图',
        '```',
        '',
        '在仓库根目录复现（仅做表和图片排版，不重跑模型）：',
        '',
        '```bash',
        '/home/xieyuhang/miniconda3/envs/basicsr/bin/python \\',
        '  research/017_maritime_lora/tools/build_top20_comparison.py --topk 20',
        '```',
        '',
        f'本次源 CSV 校验：base `{source_hashes["base"][:16]}…`，017o `{source_hashes["017o"][:16]}…`，017n `{source_hashes["017n"][:16]}…`，017q `{source_hashes["017q"][:16]}…`。',
        '',
    ])
    (doc_dir / 'SELECTION.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--topk', type=int, default=20)
    parser.add_argument('--output-dir', type=Path, default=Path('results/017_paper_top20'))
    parser.add_argument('--doc-dir', type=Path, default=Path('research/017_maritime_lora/paper_top20'))
    parser.add_argument('--panel-width', type=int, default=800)
    parser.add_argument('--overview-width', type=int, default=440)
    parser.add_argument('--crop-size', type=int, default=360)
    args = parser.parse_args()
    if args.topk != 20:
        raise ValueError('The document and output naming are intentionally fixed to Top20; use --topk 20.')
    output_dir = REPO_ROOT / args.output_dir
    doc_dir = REPO_ROOT / args.doc_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    doc_dir.mkdir(parents=True, exist_ok=True)

    base_csv = REPO_ROOT / BASE_RESULT / 'realtest_per_image.csv'
    base_list = read_csv(base_csv)
    base_rows = {row['name']: row for row in base_list}
    if len(base_rows) != 500 or len(base_list) != 500:
        raise ValueError(f'Expected 500 unique base rows, got {len(base_list)} rows / {len(base_rows)} names')
    source_hashes = {'base': sha256(base_csv)}

    all_by_exp = {}
    selected_by_exp = {}
    for exp, info in EXPERIMENTS.items():
        csv_path = REPO_ROOT / info['result'] / 'realtest_per_image.csv'
        rows = read_csv(csv_path)
        source_hashes[exp] = sha256(csv_path)
        if len(rows) != 500 or {r['name'] for r in rows} != set(base_rows):
            raise ValueError(f'{exp}: image names differ from the 500-image base evaluation')
        all_rows, selected = build_rows(exp, rows, base_rows)
        if len(selected) != args.topk:
            raise ValueError(f'{exp}: only {len(selected)} eligible images, cannot select Top{args.topk}')
        all_by_exp[exp] = all_rows
        selected_by_exp[exp] = {r['filename']: r for r in selected}
        write_csv(doc_dir / 'all500' / f'{exp}_all500_ranked.csv', all_rows)
        print(f'{exp}: {sum(r["eligible_all_three_improved"] for r in all_rows)} eligible; Top20 selected')

    for exp in EXPERIMENTS:
        overview_rows = []
        crop_rows = []
        for row in selected_by_exp[exp].values():
            hazy_path = REPO_ROOT / row['hazy_path']
            base_path = REPO_ROOT / row['base_path']
            lora_path = REPO_ROOT / row['lora_path']
            images = tuple(read_bgr(path) for path in (hazy_path, base_path, lora_path))
            shape = images[0].shape
            if any(image.shape != shape for image in images[1:]):
                raise ValueError(f'{exp}/{row["filename"]}: hazy/base/LoRA dimensions differ')
            row['width'], row['height'] = shape[1], shape[0]
            x, y, size = best_native_crop(*images, args.crop_size)
            row['crop_x'], row['crop_y'], row['crop_size'] = x, y, size

            triplet = full_triplet(row, images, args.panel_width)
            save_png(output_dir / 'panels' / exp / f'rank{row["rank"]:02d}_{row["stem"]}_triplet.png', triplet)
            overview_rows.append(full_triplet(row, images, args.overview_width))
            crops = tuple(image[y:y + size, x:x + size] for image in images)
            native = full_triplet(row, crops, None, native=True)
            save_png(output_dir / 'native_crops' / exp / f'rank{row["rank"]:02d}_{row["stem"]}_native1to1.png', native)
            crop_rows.append(native)

        title = f'{exp} | NR-metric concordant Top20 vs frozen 015e'
        subtitle = 'Columns: hazy input | 015e no fine-tuning | LoRA | Rank: mean relative FADE/NIQE/BRISQUE reduction'
        overview_name = 'PAPER_MAIN_017o_top20.png' if exp == '017o' else f'{exp}_top20.png'
        save_png(output_dir / 'overview' / overview_name,
                 stack_rows(overview_rows, title, subtitle))
        save_png(output_dir / 'native_crops' / exp / f'{exp}_top20_native1to1_sheet.png',
                 stack_rows(crop_rows, f'{exp} | 1:1 native-pixel crop audit (NO resize)',
                            'Same crop coordinates for hazy / base / LoRA; see selected CSV for crop_x, crop_y, crop_size'))
        print(f'{exp}: wrote 20 full-scene panels, 20 native-crop panels and overview sheets')

    for exp in EXPERIMENTS:
        selected = sorted(selected_by_exp[exp].values(), key=lambda r: r['rank'])
        write_csv(doc_dir / f'{exp}_top20.csv', selected)
    combined = [
        row for exp in EXPERIMENTS
        for row in sorted(selected_by_exp[exp].values(), key=lambda r: r['rank'])
    ]
    write_csv(doc_dir / 'selected_top20_all.csv', combined)

    cross_rows = []
    lookup_by_exp = {
        exp: {row['filename']: row for row in all_by_exp[exp]} for exp in EXPERIMENTS
    }
    primary = sorted(selected_by_exp['017o'].values(), key=lambda r: r['rank'])
    for row in primary:
        cross_rows.append(cross_model_row(row, lookup_by_exp))
    save_png(output_dir / 'overview' / 'CROSS_MODEL_017o_top20.png',
             stack_rows(cross_rows, 'Cross-model comparison on the same 017o Top20 scenes',
                        'Hazy | 015e base | 017n conservative | 017o primary | 017q Zero-Shot'))

    recommended_rows = []
    for filename, _ in PRIMARY_SHOWCASE:
        row = selected_by_exp['017o'][filename]
        images = tuple(read_bgr(REPO_ROOT / row[key]) for key in ('hazy_path', 'base_path', 'lora_path'))
        recommended_rows.append(full_triplet(row, images, 600))
    save_png(output_dir / 'overview' / 'PAPER_RECOMMENDED_017o_6.png',
             stack_rows(recommended_rows, '017o | Visually audited six-scene paper shortlist',
                        'A subjective subset of the fixed NR-metric Top20; original ranks are retained'))

    focused_rows = [cross_model_row(selected_by_exp['017o'][name], lookup_by_exp)
                    for name in CROSS_MODEL_SHOWCASE]
    save_png(output_dir / 'overview' / 'PAPER_CROSS_MODEL_4.png',
             stack_rows(focused_rows, 'Four-scene cross-model paper shortlist',
                        'Hazy | 015e base | 017n conservative | 017o primary | 017q Zero-Shot'))

    overview_hashes = {
        path.name: sha256(path) for path in sorted((output_dir / 'overview').glob('*.png'))
    }
    manifest = {
        'selection': {
            'rank_metrics': list(RANK_METRICS),
            'eligible': 'FADE, NIQE and BRISQUE all strictly lower than frozen 015e base',
            'score': 'mean of per-image relative reductions of FADE, NIQE and BRISQUE, in percent',
            'topk_per_experiment': args.topk,
            'auxiliary_metrics_not_used_for_ranking': ['niqe_640', 'brisque_640', 'musiq', 'maniqa', 'clipiqa'],
        },
        'n_images_per_experiment': 500,
        'eligible_counts': {
            exp: sum(r['eligible_all_three_improved'] for r in all_by_exp[exp]) for exp in EXPERIMENTS
        },
        'source_csv_sha256': source_hashes,
        'source_csv': {
            'base': f'{BASE_RESULT}/realtest_per_image.csv',
            **{exp: f'{info["result"]}/realtest_per_image.csv' for exp, info in EXPERIMENTS.items()},
        },
        'configs': {exp: info['config'] for exp, info in EXPERIMENTS.items()},
        'checkpoints': {
            'base': 'experiments/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth',
            **{exp: info['ckpt'] for exp, info in EXPERIMENTS.items()},
        },
        'overview_sha256': overview_hashes,
        'panel_counts': {
            exp: {
                'full_scene': len(list((output_dir / 'panels' / exp).glob('rank*.png'))),
                'native_crop': len(list((output_dir / 'native_crops' / exp).glob('rank*.png'))),
            } for exp in EXPERIMENTS
        },
    }
    (doc_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    make_document(doc_dir, selected_by_exp, all_by_exp, source_hashes)
    print(f'Documentation: {doc_dir}')
    print(f'Figures: {output_dir}')


if __name__ == '__main__':
    main()
