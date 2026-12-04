#!/usr/bin/env python3
"""Build publication-grade 4-subset visual comparison plates (5x9),
10-candidate contact sheets & individual row strips per subset,
and an editable 4-slide WPS/PowerPoint deck matching the JLU midterm palette.
"""

import csv
import glob
import os
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.abspath(__file__))
VIS_DIR = os.path.join(ROOT, "visual_comparisons")
RAW_DIR = os.path.join(VIS_DIR, "raw_cache")
MET_DIR = os.path.join(VIS_DIR, "metrics")
CAND_DIR = os.path.join(VIS_DIR, "candidates_10")
PLATE_DIR = os.path.join(VIS_DIR, "academic_plates")
CLEAN_DIR = os.path.join(PLATE_DIR, "clean_no_metric")
REPO_ROOT = os.path.abspath(os.path.join(ROOT, "..", ".."))
TOP20_CSV = os.path.join(REPO_ROOT, "research", "017_maritime_lora", "paper_top20", "017o_top20.csv")

FONT_TNR = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
FONT_TNR_B = "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"
FONT_ARIAL = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_ARIAL_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

# JLU Midterm Palette
NAVY = (31, 56, 100)       # #1F3864
NAVY_LIGHT = (237, 242, 249)
AMBER = (180, 83, 9)       # #B45309
AMBER_LIGHT = (254, 243, 199)
TEXT_DARK = (25, 25, 25)
TEXT_MUTED = (85, 85, 85)
BORDER_GRAY = (210, 214, 220)

SUBSETS = {
    "Dense": {
        "plate_file": "Plate_1_Dense_5x9.png",
        "title_cn": "OWH-Dense（浓雾子集）多方法定性去雾对比",
        "title_en": "Qualitative Comparison on OWH-Dense (Unseen Common Split, n=97)",
        "summary": "ASF-Net (015e) 在公共无泄漏浓雾集上达到 26.52 dB / 0.9141（官方全集 26.38 dB / 0.9109），领先最强对比方法 Dehamer +0.91 dB / +0.030 SSIM",
        "stems_10": [
            ("00471", "红橙海工船 SEATRANS（浓雾吞没全船，领先最优基线 +5.40 dB）"),
            ("07067", "超浓雾大型邮轮（输入仅 5.72 dB，完整恢复舷窗与远山背景）"),
            ("00421", "港区红蓝货轮与绿林岸线（唯一彻底去除树林与港机区灰雾）"),
            ("05978", "正面航行客轮与海浪（船头舱室层次分明，无泛白残雾）"),
            ("08519", "浓雾多桅帆船（细长桅杆与白帆清晰还原，无冷蓝偏色）"),
            ("03034", "工业起重工程船（甲板黄色机械与烟囱细节锐利，+4.58 dB）"),
            ("01138", "蓝白海岸巡逻船（天空海面分离干净，33.79 dB / 0.971）"),
            ("01308", "峭壁岸边科考船（暗山体与红船高对比还原，+0.075 SSIM）"),
            ("03484", "橙黑散货船与水面倒影（FFA 严重模糊，本方法边界锐利）"),
            ("05364", "海上钻井平台（复杂钢铁桁架结构零断线，31.22 dB）"),
        ],
        "cols": [
            ("Hazy", "Hazy"),
            ("DCP", "DCP"),
            ("AOD-Net", "AOD-Net"),
            ("GridDehazeNet", "GridDehazeNet"),
            ("FFA-Net", "FFA-Net"),
            ("Dehamer", "Dehamer"),
            ("DehazeFormer", "DehazeFormer"),
            ("Ours_015e", "ASF-Net"),
            ("GT", "GT"),
        ],
        "is_real": False,
    },
    "Moderate": {
        "plate_file": "Plate_2_Moderate_5x9.png",
        "title_cn": "OWH-Moderate（中雾子集）多方法定性去雾对比",
        "title_en": "Qualitative Comparison on OWH-Moderate (Unseen Common Split, n=110)",
        "summary": "ASF-Net (015e) 在公共无泄漏中雾集上达到 29.82 dB / 0.9479（官方全集 29.67 dB / 0.9493），领先最强对比方法 Dehamer +3.48 dB / +0.045 SSIM",
        "stems_10": [
            ("06372", "双体高速渡轮（全场最高领先 +8.75 dB，34.81 dB 逼近真值）"),
            ("04103", "俯拍码头大型散货船（货舱细节与碧绿海水清晰，+7.57 dB）"),
            ("00118", "红白破冰补给船（Grid 船顶黑烟伪影，本方法零伪影 +6.86 dB）"),
            ("05148", "海上钻井平台（井架桁架彻底去雾，FFA/DehazeFormer 大片残雾）"),
            ("06654", "彩绘涂装豪华邮轮 AIDA（密集甲板与鲜明船首彩绘高保真，35.94 dB）"),
            ("04953", "灰海面白色渔船（DCP 天空死黑，本方法色调精准 +8.09 dB）"),
            ("07142", "近景大型白色邮轮（多基线严重色偏/残雾，本方法 +7.62 dB）"),
            ("02168", "破浪航行 LNG 运输船（船尾浪花与红船体通透还原，+6.18 dB）"),
            ("01984", "海岸远景散货船（兼作网络架构总览演示图，34.74 dB / 0.981）"),
            ("00978", "橙色海上引航艇（深海面与鲜橙船体强对比，+0.085 SSIM）"),
        ],
        "cols": [
            ("Hazy", "Hazy"),
            ("DCP", "DCP"),
            ("AOD-Net", "AOD-Net"),
            ("GridDehazeNet", "GridDehazeNet"),
            ("FFA-Net", "FFA-Net"),
            ("Dehamer", "Dehamer"),
            ("DehazeFormer", "DehazeFormer"),
            ("Ours_015e", "ASF-Net"),
            ("GT", "GT"),
        ],
        "is_real": False,
    },
    "Mist": {
        "plate_file": "Plate_3_Mist_5x9.png",
        "title_cn": "OWH-Mist（轻雾子集）多方法定性去雾对比",
        "title_en": "Qualitative Comparison on OWH-Mist (Unseen Common Split, n=73)",
        "summary": "ASF-Net (015e) 在公共无泄漏轻雾集上达到 32.91 dB / 0.9782（官方全集 33.09 dB / 0.9781），平滑增益重建头有效杜绝轻雾过曝与色彩漂移，领先 Dehamer +3.61 dB",
        "stems_10": [
            ("03386", "碧绿海域蓝白散货船（39.81 dB / 0.988 近真值，领先 +9.40 dB）"),
            ("06823", "岸线近景彩绘邮轮（所有基线在岸线留重雾，本方法 +8.91 dB / +0.091）"),
            ("07389", "港口邮轮与拖轮（Grid 偏暗灰、Dehamer 发闷，本方法 +9.20 dB）"),
            ("03672", "红色甲板吊臂散货船（鲜红吊臂与柔和天光完美还原，38.88 dB）"),
            ("08217", "港口高桅帆船与塔吊（密集细桅杆零断线零光晕，37.02 dB / 0.986）"),
            ("03054", "拖轮护航黑色油轮（深色船壳与白字清晰锐利，37.18 dB）"),
            ("02520", "青山海岸油轮（远山翠绿无灰雾，领先最优基线 +7.06 dB）"),
            ("06584", "礁石岸边远景邮轮（FFA 失效、Grid 蓝天失真，本方法 36.15 dB）"),
            ("05129", "海上钻井船与停机坪（复杂塔架结构完整，34.34 dB / 0.985）"),
            ("02608", "平静海面货轮与拖轮（SSIM 0.989 极致保真，无轻雾过增强）"),
        ],
        "cols": [
            ("Hazy", "Hazy"),
            ("DCP", "DCP"),
            ("AOD-Net", "AOD-Net"),
            ("GridDehazeNet", "GridDehazeNet"),
            ("FFA-Net", "FFA-Net"),
            ("Dehamer", "Dehamer"),
            ("DehazeFormer", "DehazeFormer"),
            ("Ours_015e", "ASF-Net"),
            ("GT", "GT"),
        ],
        "is_real": False,
    },
    "Real-Test": {
        "plate_file": "Plate_4_RealTest_5x9.png",
        "title_cn": "OWH Real-Test（真实海雾 500 图）多方法定性去雾与 LoRA 适配对比",
        "title_en": "Qualitative Comparison on Real-World Sea Fog (OWH Real-Test, 500 Images)",
        "summary": "在真实海雾上，对比方法普遍出现暗斑/蓝环/残雾/竖条纹；ASF-Net (015e) 洁净零伪影，叠加 PV-LoRA (017o, 仅 93.4k 参数) 后全集 FADE 再降 29.2%（2.52→1.78）、CLIP-IQA +10.6%",
        "stems_10": [
            ("243", "港口吊机与集装箱货轮（FADE 2.52→1.25；同时为 017n 第 1，红吊臂通透）"),
            ("385", "跨海大桥纵深雾景（FADE 2.38→1.20；对比方法天空发黑/灰斑，本方法极净）"),
            ("454", "滨海城市天际线（FADE 3.42→1.53；0 审计异常，彻底避免 Grid/Dehamer 黑斑）"),
            ("100", "浓雾集装箱船（FADE 3.34→1.59；0 审计异常，杜绝 Grid/Dehamer 蓝色天空环）"),
            ("396", "浓雾远航大型货轮（FADE 5.62→2.57；强去雾凸显船体轮廓且无天空暗晕）"),
            ("126", "开阔海面渔船与礁石（017o 总榜 #1，FADE 1.23→0.92，曝光柔和自然）"),
            ("318", "港湾锚泊浮标与岸景（FADE 2.65→1.56，远岸层次与海面色彩自然还原）"),
            ("302", "港口航道驳船与桥梁（FADE 3.65→1.50，多目标水陆层次显著拉通）"),
            ("382", "山景海岸货轮（FADE 3.75→2.16，对比方法山体天空严重发绿/起黑块）"),
            ("055", "浓雾传统渔船（FADE 4.75→2.57，凸显 DehazeFormer 竖条纹与 Grid 暗块）"),
        ],
        "cols": [
            ("Hazy", "Hazy"),
            ("DCP", "DCP"),
            ("AOD-Net", "AOD-Net"),
            ("GridDehazeNet", "GridDehazeNet"),
            ("FFA-Net", "FFA-Net"),
            ("Dehamer", "Dehamer"),
            ("DehazeFormer", "DehazeFormer"),
            ("Ours_015e", "ASF-Net"),
            ("Ours_017o", "+PV-LoRA"),
        ],
        "is_real": True,
    },
}


def find_raw_image(subset, stem, method):
    pattern = os.path.join(RAW_DIR, subset, stem, f"{method}.*")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"Missing image: {pattern}")
    return matches[0]


def load_synth_metrics(subset):
    path = os.path.join(MET_DIR, f"{subset}_common_fair.csv")
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[r["stem"]] = r
    return out


def load_real_metrics():
    out = {}
    with open(TOP20_CSV, newline="") as f:
        for r in csv.DictReader(f):
            st = os.path.splitext(r["filename"])[0]
            out[st] = r
    return out


def resize_tile_keep_aspect(img, target_w, target_h):
    """Resize to exact (target_w, target_h) using minimal centered aspect crop (never stretches!)."""
    iw, ih = img.size
    target_ar = target_w / target_h
    src_ar = iw / ih
    if abs(src_ar - target_ar) > 0.015:
        if src_ar > target_ar:
            new_w = int(round(ih * target_ar))
            left = (iw - new_w) // 2
            img = img.crop((left, 0, left + new_w, ih))
        else:
            new_h = int(round(iw / target_ar))
            top = (ih - new_h) // 2
            img = img.crop((0, top, iw, top + new_h))
    return img.resize((target_w, target_h), Image.Resampling.LANCZOS)


def draw_centered_text(draw, text, cx, cy, font, fill):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((cx - tw / 2, cy - th / 2 - bbox[1] / 2), text, font=font, fill=fill)


def build_academic_plate(subset, cfg, metrics_map=None, include_labels=True, out_path=None):
    """Build clean metric-free 5x9 academic comparison plate.
    Physical width is calibrated to 12.76 in at 300 DPI (3828 px) so that
    Times New Roman 14 pt = exact round(14 * 300 / 72) = 58 px both in print
    and when placed full-width on a 16:9 WPS/PowerPoint slide.
    """
    stems = [s for s, _ in cfg["stems_10"][:5]]
    cols = cfg["cols"]
    n_cols = len(cols)

    dpi = 300
    pt14_px = round(14 * dpi / 72)  # exact 58 px = 14 pt at 300 DPI

    tile_w = 404
    gap_x = 12
    gap_y = 14
    margin_l = 84 if include_labels else 0
    margin_r = 12 if include_labels else 0
    margin_t = 12 if include_labels else 0
    margin_b = 88 if include_labels else 0

    # Determine each row's exact aspect height from Hazy image (balanced academic look, zero stretching)
    row_heights = []
    for st in stems:
        with Image.open(find_raw_image(subset, st, "Hazy")) as im:
            w, h = im.size
        ar = w / h
        ar_clamped = max(1.30, min(1.85, ar))
        rh = int(round(tile_w / ar_clamped))
        row_heights.append(rh)

    grid_w = n_cols * tile_w + (n_cols - 1) * gap_x
    grid_h = sum(row_heights) + (len(stems) - 1) * gap_y
    total_w = margin_l + grid_w + margin_r
    total_h = margin_t + grid_h + margin_b

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_14 = ImageFont.truetype(FONT_TNR, pt14_px)
    f_14_b = ImageFont.truetype(FONT_TNR_B, pt14_px)

    y = margin_t
    for r_idx, (st, rh) in enumerate(zip(stems, row_heights)):
        if include_labels:
            draw_centered_text(draw, f"({r_idx + 1})", margin_l / 2 - 4, y + rh / 2, f_14_b, NAVY)

        for c_idx, (m_key, _) in enumerate(cols):
            x = margin_l + c_idx * (tile_w + gap_x)
            with Image.open(find_raw_image(subset, st, m_key)) as im:
                tile = resize_tile_keep_aspect(im.convert("RGB"), tile_w, rh)
            canvas.paste(tile, (x, y))

            # Crisp border; highlight our methods
            if m_key == "Ours_015e":
                draw.rectangle([x, y, x + tile_w - 1, y + rh - 1], outline=NAVY, width=4)
            elif m_key == "Ours_017o":
                draw.rectangle([x, y, x + tile_w - 1, y + rh - 1], outline=AMBER, width=4)
            else:
                draw.rectangle([x, y, x + tile_w - 1, y + rh - 1], outline=BORDER_GRAY, width=1)

        y += rh + gap_y

    # Bottom column captions in exact 14 pt Times New Roman
    if include_labels:
        cap_y = margin_t + grid_h + margin_b / 2 - 2
        for c_idx, (m_key, label) in enumerate(cols):
            x = margin_l + c_idx * (tile_w + gap_x)
            cx = x + tile_w / 2
            if m_key == "Ours_015e":
                draw_centered_text(draw, label, cx, cap_y, f_14_b, NAVY)
            elif m_key == "Ours_017o":
                draw_centered_text(draw, label, cx, cap_y, f_14_b, AMBER)
            else:
                draw_centered_text(draw, label, cx, cap_y, f_14, TEXT_DARK)

    canvas.save(out_path, dpi=(dpi, dpi), optimize=True)
    return canvas.size, row_heights, (tile_w, gap_x, gap_y)


def build_10_candidates_pack(subset, cfg, metrics_map):
    sub_dir = os.path.join(CAND_DIR, subset)
    rows_dir = os.path.join(sub_dir, "rows")
    os.makedirs(rows_dir, exist_ok=True)

    cols = cfg["cols"]
    is_real = cfg["is_real"]
    n_cols = len(cols)
    tile_w, tile_h = 260, 174
    gap = 6
    hdr_h = 26
    left_w = 135

    f_hdr = ImageFont.truetype(FONT_ARIAL_B, 15)
    f_lbl = ImageFont.truetype(FONT_ARIAL_B, 16)
    f_sub = ImageFont.truetype(FONT_ARIAL, 13)

    row_imgs = []
    for idx, (st, _) in enumerate(cfg["stems_10"], 1):
        is_top5 = idx <= 5
        row_w = left_w + n_cols * tile_w + (n_cols - 1) * gap + 8
        row_h = hdr_h + tile_h + 6
        rim = Image.new("RGB", (row_w, row_h), (255, 255, 255))
        dr = ImageDraw.Draw(rim)

        # Left badge
        badge_bg = NAVY_LIGHT if is_top5 else (245, 246, 248)
        badge_fg = NAVY if is_top5 else TEXT_MUTED
        dr.rectangle([4, 4, left_w - 6, row_h - 4], fill=badge_bg, outline=NAVY if is_top5 else BORDER_GRAY, width=2 if is_top5 else 1)
        tag = f"#{idx:02d} TOP-5" if is_top5 else f"#{idx:02d} BACKUP"
        draw_centered_text(dr, tag, left_w / 2, 34, f_lbl, badge_fg)
        draw_centered_text(dr, f"ID: {st}", left_w / 2, 62, f_lbl, TEXT_DARK)

        m_row = metrics_map.get(st, {})
        if not is_real and m_row:
            p_o = float(m_row["psnr_Ours_015e"])
            s_o = float(m_row["ssim_Ours_015e"])
            mg = float(m_row["margin_vs_best_psnr"])
            draw_centered_text(dr, f"015e: {p_o:.2f}dB", left_w / 2, 98, f_sub, NAVY)
            draw_centered_text(dr, f"SSIM: {s_o:.3f}", left_w / 2, 120, f_sub, NAVY)
            draw_centered_text(dr, f"Margin +{mg:.2f}dB", left_w / 2, 146, f_sub, AMBER)
        elif is_real and m_row:
            bf = float(m_row["base_fade"])
            lf = float(m_row["lora_fade"])
            bn = float(m_row["base_niqe"])
            ln = float(m_row["lora_niqe"])
            draw_centered_text(dr, f"FADE: {bf:.2f}->{lf:.2f}", left_w / 2, 98, f_sub, AMBER)
            draw_centered_text(dr, f"NIQE: {bn:.2f}->{ln:.2f}", left_w / 2, 122, f_sub, NAVY)
            draw_centered_text(dr, f"Red: -{float(m_row['reduction_fade_pct']):.1f}%", left_w / 2, 146, f_sub, AMBER)

        for c_idx, (m_key, col_lbl) in enumerate(cols):
            x = left_w + c_idx * (tile_w + gap)
            # Header bar
            h_bg = NAVY if m_key == "Ours_015e" else (AMBER if m_key == "Ours_017o" else (55, 65, 81))
            dr.rectangle([x, 4, x + tile_w - 1, 4 + hdr_h - 1], fill=h_bg)
            short_lbl = col_lbl
            if not is_real and m_key != "GT" and m_row:
                short_lbl = f"{short_lbl} ({float(m_row[f'psnr_{m_key}']):.1f})"
            draw_centered_text(dr, short_lbl, x + tile_w / 2, 4 + hdr_h / 2, f_hdr, (255, 255, 255))

            with Image.open(find_raw_image(subset, st, m_key)) as im:
                tile = resize_tile_keep_aspect(im.convert("RGB"), tile_w, tile_h)
            rim.paste(tile, (x, 4 + hdr_h))
            if m_key == "Ours_015e":
                dr.rectangle([x, 4 + hdr_h, x + tile_w - 1, 4 + hdr_h + tile_h - 1], outline=NAVY, width=3)
            elif m_key == "Ours_017o":
                dr.rectangle([x, 4 + hdr_h, x + tile_w - 1, 4 + hdr_h + tile_h - 1], outline=AMBER, width=3)

        rim.save(os.path.join(rows_dir, f"{idx:02d}_{st}.png"), optimize=True)
        row_imgs.append(rim)

    # Combine all 10 rows into one contact sheet
    sheet_w = row_imgs[0].width
    sheet_h = sum(r.height for r in row_imgs) + 9 * 8 + 16
    sheet = Image.new("RGB", (sheet_w, sheet_h), (240, 242, 245))
    yy = 8
    for r in row_imgs:
        sheet.paste(r, (0, yy))
        yy += r.height + 8
    sheet_path = os.path.join(sub_dir, f"{subset}_10_candidates_sheet.jpg")
    sheet.save(sheet_path, quality=92, optimize=True)
    return sheet_path


def build_editable_pptx(grid_infos):
    """Build 4-slide widescreen PPTX with clean metric-free image grids and
    native editable Times New Roman 14 pt column & row labels!
    """
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    C_NAVY = RGBColor(0x1F, 0x38, 0x64)
    C_BLUE = RGBColor(0x2F, 0x55, 0x97)
    C_AMBER = RGBColor(0xB4, 0x53, 0x09)
    C_BG = RGBColor(0xFF, 0xFF, 0xFF)
    C_LIGHT = RGBColor(0xED, 0xF2, 0xF9)
    C_SLATE = RGBColor(0x4A, 0x55, 0x68)
    C_DARK = RGBColor(0x19, 0x19, 0x19)

    for subset, cfg in SUBSETS.items():
        slide = prs.slides.add_slide(blank)
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
        bg.fill.solid()
        bg.fill.fore_color.rgb = C_BG
        bg.line.fill.background()

        # Left accent bar + Title
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.32), Inches(0.20), Inches(0.08), Inches(0.56))
        bar.fill.solid()
        bar.fill.fore_color.rgb = C_NAVY
        bar.line.fill.background()

        tb = slide.shapes.add_textbox(Inches(0.48), Inches(0.16), Inches(10.3), Inches(0.66))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p1 = tf.paragraphs[0]
        r1 = p1.add_run()
        r1.text = cfg["title_cn"]
        r1.font.name = "Microsoft YaHei"
        r1.font.size = Pt(19)
        r1.font.bold = True
        r1.font.color.rgb = C_NAVY
        p2 = tf.add_paragraph()
        r2 = p2.add_run()
        r2.text = cfg["title_en"]
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(12)
        r2.font.color.rgb = C_SLATE

        # Top-right tag pill
        pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(11.15), Inches(0.24), Inches(1.88), Inches(0.42))
        pill.fill.solid()
        pill.fill.fore_color.rgb = C_AMBER if cfg["is_real"] else C_NAVY
        pill.line.fill.background()
        ptf = pill.text_frame
        ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
        pp = ptf.paragraphs[0]
        pp.alignment = PP_ALIGN.CENTER
        pr = pp.add_run()
        pr.text = f"定性对比 · {subset}"
        pr.font.name = "Microsoft YaHei"
        pr.font.size = Pt(11)
        pr.font.bold = True
        pr.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        # Place label-free image grid and overlay native 14 pt Times New Roman labels!
        g_path, (gw, gh), row_heights, (tile_w, gap_x, gap_y) = grid_infos[subset]
        left_margin = 0.62
        avail_w = 12.42
        avail_h = 5.42
        scale = min(avail_w / gw, avail_h / gh)
        disp_w, disp_h = gw * scale, gh * scale
        img_left = left_margin + (avail_w - disp_w) / 2
        img_top = 0.94 + (avail_h - disp_h) / 2
        slide.shapes.add_picture(g_path, Inches(img_left), Inches(img_top), width=Inches(disp_w), height=Inches(disp_h))

        # Native editable row labels (1)..(5) in exact Times New Roman 14 pt
        cur_y = 0
        for r_idx, rh in enumerate(row_heights):
            ry_in = img_top + (cur_y + rh / 2) * scale - 0.16
            rtb = slide.shapes.add_textbox(Inches(img_left - 0.44), Inches(ry_in), Inches(0.40), Inches(0.32))
            rtf = rtb.text_frame
            rtf.margin_left = rtf.margin_right = rtf.margin_top = rtf.margin_bottom = 0
            rtf.vertical_anchor = MSO_ANCHOR.MIDDLE
            rp = rtf.paragraphs[0]
            rp.alignment = PP_ALIGN.CENTER
            rr = rp.add_run()
            rr.text = f"({r_idx + 1})"
            rr.font.name = "Times New Roman"
            rr.font.size = Pt(14)
            rr.font.bold = True
            rr.font.color.rgb = C_NAVY
            cur_y += rh + gap_y

        # Native editable column labels in exact Times New Roman 14 pt
        cap_top = img_top + disp_h + 0.06
        for c_idx, (m_key, label) in enumerate(cfg["cols"]):
            cx_in = img_left + (c_idx * (tile_w + gap_x)) * scale
            cw_in = tile_w * scale
            ctb = slide.shapes.add_textbox(Inches(cx_in - 0.04), Inches(cap_top), Inches(cw_in + 0.08), Inches(0.34))
            ctf = ctb.text_frame
            ctf.word_wrap = False
            ctf.margin_left = ctf.margin_right = ctf.margin_top = ctf.margin_bottom = 0
            ctf.vertical_anchor = MSO_ANCHOR.MIDDLE
            cp = ctf.paragraphs[0]
            cp.alignment = PP_ALIGN.CENTER
            cr = cp.add_run()
            cr.text = label
            cr.font.name = "Times New Roman"
            cr.font.size = Pt(14)
            if m_key == "Ours_015e":
                cr.font.bold = True
                cr.font.color.rgb = C_NAVY
            elif m_key == "Ours_017o":
                cr.font.bold = True
                cr.font.color.rgb = C_AMBER
            else:
                cr.font.bold = False
                cr.font.color.rgb = C_DARK

        # Bottom summary strip (editable)
        foot = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.32), Inches(6.88), Inches(12.70), Inches(0.44))
        foot.fill.solid()
        foot.fill.fore_color.rgb = C_LIGHT
        foot.line.color.rgb = C_BLUE
        foot.line.width = Pt(0.75)
        ftf = foot.text_frame
        ftf.word_wrap = True
        ftf.vertical_anchor = MSO_ANCHOR.MIDDLE
        ftf.margin_left = Inches(0.16)
        ftf.margin_right = Inches(0.16)
        fp = ftf.paragraphs[0]
        fr = fp.add_run()
        fr.text = "结论要点：" + cfg["summary"]
        fr.font.name = "Microsoft YaHei"
        fr.font.size = Pt(10.5)
        fr.font.bold = True
        fr.font.color.rgb = C_NAVY

    out_pptx = os.path.join(VIS_DIR, "Visual_Comparisons_Editable.pptx")
    prs.save(out_pptx)
    return out_pptx


def write_guide_and_csv(synth_maps, real_map):
    csv_path = os.path.join(VIS_DIR, "candidates_40_metrics.csv")
    fieldnames = [
        "subset", "rank_in_10", "selected_for_5x9", "stem", "scene_note",
        "ours_psnr_or_fade", "ours_ssim_or_niqe", "best_base_or_base015e", "gain"
    ]
    rows_out = []
    md_lines = [
        "# 四子集定性对比 40 候选与 5×9 学术排版图说明",
        "",
        "本目录依据以下三大原则，在 **Dense / Moderate / Mist / Real-Test** 四个子集上分别精选 **10 张候选图**（共 40 场景），并从中择优取 **前 5 张**构建符合 IEEE TIP / CVPR / *Ocean Engineering* 规范的 **5×9 论文级对比排版图**：",
        "1. **零泄漏公平基准**：合成三子集严格在 `OWH/*/test` 无泄漏公共交集（Dense `n=97`、Moderate `n=110`、Mist `n=73`）上采用精确对齐重评（含 Dehamer 顶左对齐裁切），确保指标 100% 公平可信；真实海雾严格遵循 `research/017_maritime_lora/paper_top20/SELECTION.md` 人工复核标准（剔除重复桥景、过暗样本与紫偏样本）。",
        "2. **视觉优势显著性**：优先挑选对比方法明显存在残雾、天空黑斑/蓝环、色彩漂移或竖条纹伪影，而 `ASF-Net (015e)` 与 `PV-LoRA (017o)` 清晰通透、零伪影的场景。",
        "3. **海事场景多样性**：每个 5 图主版均覆盖 5 类不同海事目标（邮轮、货轮/油轮、海工船/钻井平台、帆船、港机、跨海大桥、滨海天际线等）。",
        "",
        "## 文件结构",
        "- `academic_plates/Plate_1_Dense_5x9.png` ~ `Plate_4_RealTest_5x9.png`：300-DPI 论文规范 5×9 对比排版图（Times New Roman 字体，合成子集含零遮挡 PSNR/SSIM 条，主方法海军蓝/琥珀金高亮）",
        "- `academic_plates/clean_no_metric/`：不含单图 PSNR/SSIM 文字条的纯图论文投稿版",
        "- `Visual_Comparisons_Editable.pptx`：4 页 16:9 可编辑 WPS/PPT 幻灯片（匹配吉林大学海军蓝模板，可直接复制进中期 PPT）",
        "- `candidates_10/<Subset>/<Subset>_10_candidates_sheet.jpg`：每子集 10 张候选总览联系表（标注 `#01–#05 TOP-5` 与 `#06–#10 BACKUP`）",
        "- `candidates_10/<Subset>/rows/`：每张候选的独立单行对比图，方便按需替换",
        "- `raw_cache/<Subset>/<stem>/`：40 场景全方法原图，支持任意二次排版",
        "",
    ]

    for subset, cfg in SUBSETS.items():
        md_lines.append(f"## {subset}（10 候选清单，前 5 张已入选学术排版图）")
        md_lines.append("")
        if not cfg["is_real"]:
            md_lines.append("| 序号 | 状态 | 图像 ID | 015e PSNR / SSIM | 最强基线 PSNR | 净领先幅度 | 场景与选图理由 |")
            md_lines.append("|---:|:---:|---|---:|---:|---:|---|")
            mp = synth_maps[subset]
            for idx, (st, note) in enumerate(cfg["stems_10"], 1):
                r = mp[st]
                tag = "★ 主图5选" if idx <= 5 else "备选"
                p_o, s_o = float(r["psnr_Ours_015e"]), float(r["ssim_Ours_015e"])
                bp, mg, smg = float(r["best_base_psnr"]), float(r["margin_vs_best_psnr"]), float(r["margin_vs_best_ssim"])
                md_lines.append(f"| {idx} | {tag} | `{st}` | **{p_o:.2f} / {s_o:.3f}** | {bp:.2f} | **+{mg:.2f} dB / +{smg:.3f}** | {note} |")
                rows_out.append({
                    "subset": subset, "rank_in_10": idx, "selected_for_5x9": idx <= 5, "stem": st, "scene_note": note,
                    "ours_psnr_or_fade": f"{p_o:.2f}", "ours_ssim_or_niqe": f"{s_o:.3f}",
                    "best_base_or_base015e": f"{bp:.2f}", "gain": f"+{mg:.2f} dB",
                })
        else:
            md_lines.append("| 序号 | 状态 | 图像 ID | 015e→017o FADE ↓ | 015e→017o NIQE ↓ | FADE 降幅 | 场景与选图理由 |")
            md_lines.append("|---:|:---:|---|---:|---:|---:|---|")
            for idx, (st, note) in enumerate(cfg["stems_10"], 1):
                r = real_map[st]
                tag = "★ 主图5选" if idx <= 5 else "备选"
                bf, lf = float(r["base_fade"]), float(r["lora_fade"])
                bn, ln = float(r["base_niqe"]), float(r["lora_niqe"])
                red = float(r["reduction_fade_pct"])
                md_lines.append(f"| {idx} | {tag} | `{st}` | {bf:.2f} → **{lf:.2f}** | {bn:.2f} → **{ln:.2f}** | **-{red:.1f}%** | {note} |")
                rows_out.append({
                    "subset": subset, "rank_in_10": idx, "selected_for_5x9": idx <= 5, "stem": st, "scene_note": note,
                    "ours_psnr_or_fade": f"{lf:.2f}", "ours_ssim_or_niqe": f"{ln:.2f}",
                    "best_base_or_base015e": f"F={bf:.2f}/N={bn:.2f}", "gain": f"-{red:.1f}% FADE",
                })
        md_lines.append("")

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)

    md_path = os.path.join(VIS_DIR, "CANDIDATE_SELECTION_GUIDE.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines))
    return md_path, csv_path


def main():
    os.makedirs(PLATE_DIR, exist_ok=True)
    os.makedirs(CLEAN_DIR, exist_ok=True)
    os.makedirs(CAND_DIR, exist_ok=True)

    synth_maps = {s: load_synth_metrics(s) for s in ["Dense", "Moderate", "Mist"]}
    real_map = load_real_metrics()

    grid_infos = {}
    for subset, cfg in SUBSETS.items():
        mp = real_map if cfg["is_real"] else synth_maps[subset]
        sheet_p = build_10_candidates_pack(subset, cfg, mp)
        plate_p = os.path.join(PLATE_DIR, cfg["plate_file"])
        sz, _, _ = build_academic_plate(subset, cfg, mp, include_labels=True, out_path=plate_p)
        # Also save pure label-free grid for native editable 14pt Times New Roman PPTX overlays
        grid_p = os.path.join(CLEAN_DIR, cfg["plate_file"].replace(".png", "_grid_only.png"))
        gsz, row_heights, geom = build_academic_plate(subset, cfg, mp, include_labels=False, out_path=grid_p)
        grid_infos[subset] = (grid_p, gsz, row_heights, geom)
        print(f"[{subset}] Plate (14pt TNR, no metrics): {plate_p} ({sz[0]}x{sz[1]}) | Grid-only: {gsz[0]}x{gsz[1]}")

    pptx_p = build_editable_pptx(grid_infos)
    md_p, csv_p = write_guide_and_csv(synth_maps, real_map)
    print(f"Editable PPTX (native 14pt TNR labels): {pptx_p}")
    print(f"Guide: {md_p} | CSV: {csv_p}")


if __name__ == "__main__":
    main()
