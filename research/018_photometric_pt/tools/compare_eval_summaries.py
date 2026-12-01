"""Build a unified Markdown/JSON comparison of frozen base, CLIP-LoRA and 018 candidates."""
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
ENTRIES = [
    ('015e frozen base', 'results/015e_MaritimeSFNetV2_100k_base_realtest/eval_summary.json'),
    ('017n CLIP conservative', 'results/017n_MaritimeLoRA_PairedCoOp3_Veil_015e_2400_B4G1_realtest/eval_summary.json'),
    ('017o CLIP strong', 'results/017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_2400_B4G1_realtest/eval_summary.json'),
    ('017q zero-shot calibrated', 'results/017q_MaritimeLoRA_ZSQA_VeilCosCal_015e_2400_B4G1_realtest/eval_summary.json'),
    ('018a control @8k', 'results/018a_015e_control_8k_realtest/eval_summary.json'),
    ('018a control @6k', 'results/018a_015e_control_6k_realtest/eval_summary.json'),
    ('018e pseudo conservative @2k', 'results/018e_015e_PseudoBase_LoRAConservative_2k_realtest/eval_summary.json'),
]
FIELDS = [
    ('FADE', 'FADE', 4), ('NIQE', 'NIQE', 4), ('BRISQUE', 'BRISQUE', 3),
    ('MUSIQ', 'MUSIQ', 3), ('MANIQA', 'MANIQA', 4), ('CLIP_IQA', 'CLIP-IQA', 4),
    ('smooth_hf_ratio_vs_base', 'sHF×', 3), ('dark_clip_pct', 'Dark%', 3),
    ('syn_dense_psnr', 'Dense PSNR', 4),
]


def main():
    rows = []
    for label, relative in ENTRIES:
        path = REPO_ROOT / relative
        if not path.is_file():
            continue
        summary = json.loads(path.read_text())
        if summary.get('n_real') != 500 or summary.get('syn_dense_v2_n') != 94:
            raise RuntimeError(f'Incomplete evaluation: {path}')
        rows.append((label, summary, path.parent))
    if not rows:
        raise RuntimeError('No completed evaluation summaries found')
    base_dense = rows[0][1]['syn_dense_psnr']
    lines = [
        '# 真实海雾 500 图统一评估对照', '',
        '除特别说明外，所有指标均来自同一 `eval_017_realtest.py` 协议。FADE/NIQE/BRISQUE 越低越好，MUSIQ/MANIQA/CLIP-IQA 越高越好。Dense 为 94 对 internal-v2，括号统一表示相对 015e 的 ΔPSNR；普通主干评估器给出的自对照零值不直接采用。', '',
        '| 模型 | FADE↓ | NIQE↓ | BRISQUE↓ | MUSIQ↑ | MANIQA↑ | CLIP-IQA↑ | sHF | Dark% | Dense PSNR (Δ) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for label, summary, out_dir in rows:
        values = []
        for key, _, digits in FIELDS:
            value = summary.get(key)
            if key == 'syn_dense_psnr':
                delta = value - base_dense if value is not None else None
                values.append(f'{value:.{digits}f} ({delta:+.{digits}f})' if delta is not None else '—')
            else:
                values.append(f'{value:.{digits}f}' if value is not None else '—')
        lines.append(f'| {label} | ' + ' | '.join(values) + ' |')
    lines.extend(['', '## 产物路径', ''])
    for label, _, out_dir in rows:
        lines.append(f'- {label}: `{out_dir.relative_to(REPO_ROOT)}`')
    output = REPO_ROOT / 'research/018_photometric_pt/evaluation_comparison.md'
    output.write_text('\n'.join(lines) + '\n')
    json_path = REPO_ROOT / 'research/018_photometric_pt/evaluation_comparison.json'
    json_path.write_text(json.dumps([
        {'label': label, 'source': str((out_dir / 'eval_summary.json').relative_to(REPO_ROOT)), **summary}
        for label, summary, out_dir in rows
    ], indent=2) + '\n')
    print(f'Wrote {output} and {json_path}')


if __name__ == '__main__':
    main()
