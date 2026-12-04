#!/usr/bin/env python3
"""Build one slide with four independent academic three-line tables."""

import csv
import subprocess
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
TEMPLATE = Path('/Users/xieyh/Documents/汇报/组会/中期报告- 谢宇航.pptx')
DATA_CSV = ROOT / 'quantitative_comparison_by_subset.csv'
OUTPUT = ROOT / 'Quantitative_Comparison_ThreeLine.pptx'
PREVIEW = ROOT / 'Quantitative_Comparison_ThreeLine.png'
FONT = '微软雅黑'
NAVY = '1F3864'
BLUE = '2F5597'
TEXT = '202124'
MUTED = '5F6368'
PALE_BLUE = 'EDF2F8'
PALE_GOLD = 'FBF4E8'
WHITE = 'FFFFFF'
SUBSETS = [
    ('Mist', 'Mist｜合成轻雾（n=73）'),
    ('Moderate', 'Moderate｜合成中雾（n=110）'),
    ('Dense', 'Dense｜合成浓雾（n=97）'),
]
REAL_METRICS = ['FADE', 'NIQE', 'BRISQUE', 'MUSIQ', 'MANIQA', 'CLIP_IQA']
REAL_LABELS = ['FADE ↓', 'NIQE ↓', 'BRISQUE ↓', 'MUSIQ ↑', 'MANIQA ↑', 'CLIP-IQA ↑']
DIRECTIONS = {'PSNR': 1, 'SSIM': 1, 'FADE': -1, 'NIQE': -1, 'BRISQUE': -1, 'MUSIQ': 1, 'MANIQA': 1, 'CLIP_IQA': 1}
DECIMALS = {'PSNR': 2, 'SSIM': 4, 'FADE': 4, 'NIQE': 4, 'BRISQUE': 2, 'MUSIQ': 2, 'MANIQA': 4, 'CLIP_IQA': 4}


def rgb(value):
    return RGBColor.from_string(value)


def set_run(run, size, bold=False, color=TEXT, italic=False, underline=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.underline = underline
    run.font.color.rgb = rgb(color)
    rpr = run._r.get_or_add_rPr()
    rpr.set('lang', 'zh-CN')
    for tag in ('a:latin', 'a:ea', 'a:cs'):
        element = rpr.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            rpr.append(element)
        element.set('typeface', FONT)


def add_text(slide, text, x, y, w, h, size, bold=False, color=TEXT,
             align=PP_ALIGN.LEFT, fill=None, margin=0.08):
    if fill:
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(fill)
        shape.line.fill.background()
        shape.adjustments[0] = 0.05
    else:
        shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.clear()
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_before = p.space_after = Pt(0)
    run = p.add_run()
    run.text = text
    set_run(run, size, bold, color)
    return shape


def set_border(cell, edge, width=None, color='000000'):
    tc_pr = cell._tc.get_or_add_tcPr()
    tag = qn(f'a:ln{edge}')
    for old in list(tc_pr.findall(tag)):
        tc_pr.remove(old)
    line = OxmlElement(f'a:ln{edge}')
    line.set('cap', 'flat')
    line.set('cmpd', 'sng')
    line.set('algn', 'ctr')
    if width is None:
        line.append(parse_xml(f'<a:noFill {nsdecls("a")}/>'))
    else:
        line.set('w', str(int(width * 12700)))
        line.append(parse_xml(f'<a:solidFill {nsdecls("a")}><a:srgbClr val="{color}"/></a:solidFill>'))
        line.append(parse_xml(f'<a:prstDash {nsdecls("a")} val="solid"/>'))
    line_tags = [qn(f'a:ln{edge}') for edge in ('L', 'R', 'T', 'B', 'TlToBr', 'BlToTr')]
    target_order = line_tags.index(tag)
    insert_at = len(tc_pr)
    for index, child in enumerate(tc_pr):
        if child.tag in line_tags:
            if line_tags.index(child.tag) > target_order:
                insert_at = index
                break
        else:
            insert_at = index
            break
    tc_pr.insert(insert_at, line)


def format_cell(cell, text, size, bold=False, color=TEXT, fill=WHITE,
                align=PP_ALIGN.CENTER, italic=False, underline=False):
    cell.fill.solid()
    cell.fill.fore_color.rgb = rgb(fill)
    cell.margin_left = cell.margin_right = Inches(0.018)
    cell.margin_top = cell.margin_bottom = Inches(0.002)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf = cell.text_frame
    tf.clear()
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_before = p.space_after = Pt(0)
    p.line_spacing = 1.0
    run = p.add_run()
    run.text = text
    set_run(run, size, bold, color, italic, underline)


def load_rows():
    with DATA_CSV.open(newline='') as f:
        rows = list(csv.DictReader(f))
    required = {'Method', *REAL_METRICS}
    for subset, _ in SUBSETS:
        required.update([f'{subset}_PSNR', f'{subset}_SSIM'])
    if len(rows) != 10 or not required.issubset(rows[0]):
        raise ValueError(f'{DATA_CSV} must contain 10 methods and {sorted(required)}')
    for row in rows:
        for key in required - {'Method'}:
            row[key] = float(row[key])
    return rows


def rank_map(rows, value_key, direction):
    eligible = [r for r in rows if r['Method'] != 'Hazy Input']
    ordered = sorted(eligible, key=lambda r: r[value_key], reverse=direction > 0)
    return {ordered[0]['Method']: 'best', ordered[1]['Method']: 'second'}


def row_style(method):
    is_ours = method.startswith('ASF-Net') or method.startswith('PV-LoRA')
    fill = PALE_GOLD if 'Strong' in method else PALE_BLUE if is_ours else WHITE
    return is_ours, fill


def add_three_line_table(slide, rows, title, metric_specs, x, y, w,
                         method_width, font_size, title_size):
    n_rows = len(rows) + 2
    n_cols = len(metric_specs) + 1
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(2.56))
    table = shape.table
    table.first_row = False
    table.first_col = False
    table.horz_banding = False
    table.columns[0].width = Inches(method_width)
    metric_width = (w - method_width) / len(metric_specs)
    for col in range(1, n_cols):
        table.columns[col].width = Inches(metric_width)
    table.rows[0].height = Inches(0.28)
    table.rows[1].height = Inches(0.30)
    for row in list(table.rows)[2:]:
        row.height = Inches(0.22)
    table.cell(0, 0).merge(table.cell(0, n_cols - 1))
    for r in range(n_rows):
        for c in range(n_cols):
            for edge in ('L', 'R', 'T', 'B'):
                set_border(table.cell(r, c), edge)
    for c in range(n_cols):
        set_border(table.cell(0, c), 'T', 1.35)
        set_border(table.cell(1, c), 'B', 0.8)
        set_border(table.cell(n_rows - 1, c), 'B', 1.35)
    format_cell(table.cell(0, 0), title, title_size, True, NAVY, WHITE, PP_ALIGN.LEFT)
    table.cell(0, 0).margin_left = Inches(0.06)
    format_cell(table.cell(1, 0), '方法', font_size, True)
    for c, (_, label, _, _) in enumerate(metric_specs, 1):
        format_cell(table.cell(1, c), label, font_size, True)

    for r, row in enumerate(rows, 2):
        method = row['Method']
        is_ours, fill = row_style(method)
        format_cell(table.cell(r, 0), method, font_size - 0.2, is_ours,
                    NAVY if is_ours else TEXT, fill, PP_ALIGN.LEFT, method == 'Hazy Input')
        table.cell(r, 0).margin_left = Inches(0.07)
        for c, (value_key, _, metric, ranks) in enumerate(metric_specs, 1):
            rank = ranks.get(method)
            format_cell(
                table.cell(r, c), f"{row[value_key]:.{DECIMALS[metric]}f}", font_size,
                bold=rank == 'best', color=NAVY if rank == 'best' else TEXT,
                fill=fill, underline=rank == 'second')
    return table


def build():
    rows = [row for row in load_rows() if row['Method'] != 'Hazy Input']
    prs = Presentation(str(TEMPLATE))
    for slide_id in list(prs.slides._sldIdLst):
        prs.part.drop_rel(slide_id.rId)
        prs.slides._sldIdLst.remove(slide_id)
    blank = next((layout for layout in prs.slide_layouts if '空白' in layout.name or 'Blank' in layout.name), prs.slide_layouts[-1])
    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(WHITE)

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.32), Inches(0.31), Inches(0.07), Inches(0.55))
    accent.fill.solid()
    accent.fill.fore_color.rgb = rgb(NAVY)
    accent.line.fill.background()
    add_text(slide, '四组数据集多方法定量对比', 0.47, 0.27, 7.2, 0.45, 23, True, NAVY)
    add_text(slide, 'MIST  ·  MODERATE  ·  DENSE  ·  REAL-TEST', 0.48, 0.75, 6.6, 0.23, 10, False, MUTED)
    add_text(slide, '实验进展｜分组均值', 10.45, 0.39, 2.45, 0.34, 12, True, BLUE, PP_ALIGN.RIGHT)
    add_text(slide, 'ASF-Net 三档合成最优｜Strong：MUSIQ 最优，FADE / CLIP-IQA 次优',
             7.03, 0.74, 5.87, 0.27, 8.6, True, NAVY, PP_ALIGN.CENTER, PALE_BLUE, 0.06)

    for index, (subset, title) in enumerate(SUBSETS):
        specs = [
            (f'{subset}_PSNR', 'PSNR ↑ (dB)', 'PSNR', rank_map(rows, f'{subset}_PSNR', DIRECTIONS['PSNR'])),
            (f'{subset}_SSIM', 'SSIM ↑', 'SSIM', rank_map(rows, f'{subset}_SSIM', DIRECTIONS['SSIM'])),
        ]
        add_three_line_table(slide, rows, title, specs, 0.35 + index * 4.27, 1.06, 4.08, 1.92, 8.0, 10.0)

    real_specs = [
        (metric, label, metric, rank_map(rows, metric, DIRECTIONS[metric]))
        for metric, label in zip(REAL_METRICS, REAL_LABELS)
    ]
    add_three_line_table(slide, rows, 'Real-Test｜真实海雾（500 图 · 无参考评价）', real_specs,
                         0.35, 3.94, 12.62, 2.50, 8.6, 10.5)

    add_text(slide, '注：四个表分别计算算术平均；合成公共集 Mist / Moderate / Dense = 73 / 110 / 97 对，Real-Test = 500 图。',
             0.38, 7.19, 12.48, 0.14, 8.0, False, MUTED)
    add_text(slide, 'RGB 原尺寸，crop_border=0；四个多浓度基线的 Real-Test 取三档宏平均。粗体最优，下划线次优。',
             0.38, 7.35, 12.48, 0.14, 8.0, False, MUTED)

    prs.core_properties.title = '四组数据集多方法定量对比'
    prs.core_properties.subject = 'Mist、Moderate、Dense 与 Real-Test 独立平均指标'
    prs.core_properties.author = '谢宇航'
    prs.save(str(OUTPUT))
    subprocess.run(['qlmanage', '-t', '-s', '2400', '-o', str(ROOT), str(OUTPUT)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    generated = ROOT / f'{OUTPUT.name}.png'
    if generated.exists():
        generated.replace(PREVIEW)
    print(f'Saved {OUTPUT}')
    print(f'Saved {PREVIEW}')


if __name__ == '__main__':
    build()
