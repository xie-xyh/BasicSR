"""Build 100% natively editable PowerPoint (.pptx) architecture diagrams for:
  Slide 1: ASF-Net (015e) Split U-Shape Architecture + 5 Sub-Module Cards (Upgrading arch_v4)
  Slide 2: ASF-Net (015e) Horizontal Ribbon Pipeline + 2x2 Detailed Cards (Upgrading arch_v5)
  Slide 3: PV-LoRA (017n / 017o) Physics-Decoupled Real-Maritime LoRA Adaptation Framework

Design principles:
  - Strictly harmonized with the user's WPS midterm PPT theme palette
    (JLU Navy #1F3864, Accent1 #4472C4, Accent5 #5B9BD5, Accent6 #70AD47,
     Accent2 #ED7D31, Dark2 #44546A, Light2 #E7E6E6).
  - Diverse native editable UI/geometric components: tapered trapezoids,
    3D-offset stacked tensor slabs, hexagons, chevrons, proportional anisotropic
    kernel bars, mini 2D radial FFT spectrum graphics, 1D axial profile icons,
    native C^2 zero-curvature tanh curve plot, padlock badges, and pill tags.
  - Clear, scannable Chinese + English technical annotations (no cryptic 2-letter labels).
  - Realistic maritime hazy input & sharply restored 015e / 017o outputs.
"""
import math
import os
import subprocess
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

BASE_PPTX = "/Users/xieyh/Documents/汇报/组会/中期报告- 谢宇航.pptx"
KIT_DIR = "/Users/xieyh/Desktop/BasicSR/research/midterm_report_kit"
ASSETS_DIR = os.path.join(KIT_DIR, "assets")
OUT_PPTX = os.path.join(KIT_DIR, "ASFNet_Architecture_Editable.pptx")
PREVIEW_DIR = os.path.join(KIT_DIR, "arch_previews")

# ---------------------------------------------------------------------------
# Unified WPS Midterm PPT Palette (derived strictly from theme1.xml + JLU Navy)
# ---------------------------------------------------------------------------
C_NAVY = RGBColor(0x1F, 0x38, 0x64)        # JLU Navy (headers, primary text)
C_NAVY_SOFT = RGBColor(0xE9, 0xEE, 0xF7)   # Soft navy tint
C_BLUE_DARK = RGBColor(0x2F, 0x55, 0x97)   # Accent1 shade (backbone stroke)
C_BLUE = RGBColor(0x44, 0x72, 0xC4)        # Accent1 primary (Rep5-CD / backbone)
C_BLUE_MID = RGBColor(0xB4, 0xC7, 0xE7)    # Accent1 mid tint
C_BLUE_SOFT = RGBColor(0xEB, 0xF1, 0xFA)   # Accent1 light card tint
C_BLUE_PALE = RGBColor(0xF5, 0xF8, 0xFD)   # Ultra-soft scale strip 1

C_OCEAN_DARK = RGBColor(0x2E, 0x75, 0xB6)  # Accent5 shade (ASFB / Axial stroke)
C_OCEAN = RGBColor(0x5B, 0x9B, 0xD5)       # Accent5 primary
C_OCEAN_MID = RGBColor(0xBD, 0xD7, 0xEE)   # Accent5 mid tint
C_OCEAN_SOFT = RGBColor(0xEE, 0xF6, 0xFC)  # Accent5 soft card tint

C_GREEN_DARK = RGBColor(0x54, 0x82, 0x35)  # Accent6 shade (FCSF / Structure stroke)
C_GREEN = RGBColor(0x70, 0xAD, 0x47)       # Accent6 primary
C_GREEN_MID = RGBColor(0xC5, 0xE0, 0xB4)   # Accent6 mid tint
C_GREEN_SOFT = RGBColor(0xF1, 0xF8, 0xEC)  # Accent6 soft card tint

C_CORAL_DARK = RGBColor(0xC5, 0x5A, 0x11)  # Accent2 shade (BASR / LoRA stroke)
C_CORAL = RGBColor(0xED, 0x7D, 0x31)       # Accent2 primary
C_CORAL_MID = RGBColor(0xF8, 0xCB, 0xAD)   # Accent2 mid tint
C_CORAL_SOFT = RGBColor(0xFE, 0xF3, 0xEB)  # Accent2 soft card tint

C_SLATE_DARK = RGBColor(0x33, 0x3F, 0x50)  # Dark2 shade (lines, arrows, dark text)
C_SLATE = RGBColor(0x44, 0x54, 0x6A)       # Dark2 primary (frozen backbone, secondary)
C_SLATE_MID = RGBColor(0x84, 0x97, 0xB0)   # Muted border
C_SLATE_LIGHT = RGBColor(0xD6, 0xDC, 0xE5) # Frozen fill
C_SLATE_SOFT = RGBColor(0xF3, 0xF5, 0xF8)  # Neutral panel tint
C_TEXT_MUTED = RGBColor(0x59, 0x65, 0x75)  # Captions
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


# ---------------------------------------------------------------------------
# Low-level XML helpers for crisp WPS/PowerPoint rendering
# ---------------------------------------------------------------------------
def _set_run_font(run, size_pt, bold=False, color=C_NAVY, italic=False,
                  latin="Arial", ea="微软雅黑"):
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = latin
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        for old in rPr.findall(f"{{{rPr.nsmap['a']}}}{tag.split(':')[1]}"):
            rPr.remove(old)
    el_lat = OxmlElement("a:latin")
    el_lat.set("typeface", latin)
    el_ea = OxmlElement("a:ea")
    el_ea.set("typeface", ea)
    rPr.append(el_lat)
    rPr.append(el_ea)


def _clear_shadow(shape):
    shape.shadow.inherit = False
    spPr = shape._element.spPr
    for child in list(spPr):
        if child.tag.endswith("}effectLst"):
            spPr.remove(child)
    spPr.append(OxmlElement("a:effectLst"))


def _set_arrow_end(connector, tail=True, head=False, w="med", length="med"):
    ln = connector.line._get_or_add_ln()
    if tail:
        te = OxmlElement("a:tailEnd")
        te.set("type", "triangle")
        te.set("w", w)
        te.set("len", length)
        ln.append(te)
    if head:
        he = OxmlElement("a:headEnd")
        he.set("type", "triangle")
        he.set("w", w)
        he.set("len", length)
        ln.append(he)


def add_line(slide, x1, y1, x2, y2, color=C_SLATE_DARK, width_pt=1.25,
             arrow=False, dashed=False, arrow_w="sm", arrow_len="med"):
    c = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    c.line.color.rgb = color
    c.line.width = Pt(width_pt)
    if dashed:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    _clear_shadow(c)
    if arrow:
        _set_arrow_end(c, tail=True, w=arrow_w, length=arrow_len)
    return c


def add_poly_arrow(slide, pts, color=C_SLATE_DARK, width_pt=1.25,
                   dashed=False, arrow=True, arrow_w="sm", arrow_len="med"):
    """Draw multi-segment orthogonal path using native straight connectors."""
    objs = []
    for i in range(len(pts) - 1):
        is_last = (i == len(pts) - 2)
        objs.append(
            add_line(
                slide, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1],
                color=color, width_pt=width_pt,
                arrow=(arrow and is_last), dashed=dashed,
                arrow_w=arrow_w, arrow_len=arrow_len,
            )
        )
    return objs


def add_shape(slide, shape_type, x, y, w, h, fill=None, line_color=None,
              line_pt=1.0, dashed=False, adj=None, rotation=0):
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line_color is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line_color
        sh.line.width = Pt(line_pt)
        if dashed:
            sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if adj is not None:
        try:
            sh.adjustments[0] = adj
        except Exception:
            pass
    if rotation:
        sh.rotation = rotation
    _clear_shadow(sh)
    return sh


def set_text(shape, lines, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
             margin=(0.03, 0.03, 0.015, 0.015), line_spacing=1.08):
    """lines: list of (text, size_pt, bold, color[, italic]) tuples."""
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin[0])
    tf.margin_right = Inches(margin[1])
    tf.margin_top = Inches(margin[2])
    tf.margin_bottom = Inches(margin[3])
    for idx, spec in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        txt = spec[0]
        sz = spec[1]
        bold = spec[2] if len(spec) > 2 else False
        col = spec[3] if len(spec) > 3 else C_NAVY
        ital = spec[4] if len(spec) > 4 else False
        r = p.add_run()
        r.text = txt
        _set_run_font(r, sz, bold=bold, color=col, italic=ital)
    return shape


def add_textbox(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE,
                margin=(0.01, 0.01, 0.0, 0.0), line_spacing=1.08):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    _clear_shadow(tb)
    return set_text(tb, lines, align=align, valign=valign, margin=margin, line_spacing=line_spacing)


# ---------------------------------------------------------------------------
# Reusable UI & Domain-Specific Component Builders (100% Native Editable PPT)
# ---------------------------------------------------------------------------
def add_slide_header(slide, title, subtitle, tag_text="ASF-Net · 015e"):
    # Thin JLU Navy top bar accent + vertical indicator
    add_shape(slide, MSO_SHAPE.RECTANGLE, 0.0, 0.0, 13.333, 0.07, fill=C_NAVY)
    add_shape(slide, MSO_SHAPE.RECTANGLE, 0.26, 0.17, 0.09, 0.44, fill=C_NAVY)
    add_textbox(
        slide, 0.43, 0.14, 9.6, 0.30,
        [(title, 15.5, True, C_NAVY)], align=PP_ALIGN.LEFT
    )
    add_textbox(
        slide, 0.43, 0.43, 10.1, 0.21,
        [(subtitle, 8.8, False, C_TEXT_MUTED)], align=PP_ALIGN.LEFT
    )
    # Right pill badge
    pill = add_shape(
        slide, MSO_SHAPE.ROUNDED_RECTANGLE, 11.20, 0.19, 1.88, 0.34,
        fill=C_NAVY, line_color=None, adj=0.5
    )
    set_text(pill, [(tag_text, 9.2, True, C_WHITE)])
    # Crisp bottom hairline divider
    add_line(slide, 0.26, 0.67, 13.07, 0.67, color=C_SLATE_LIGHT, width_pt=0.9)


def add_pill(slide, x, y, w, h, text, fill, border=None, text_color=C_NAVY,
             size=8.0, bold=True, line_pt=0.9):
    sh = add_shape(
        slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h,
        fill=fill, line_color=border, line_pt=line_pt, adj=0.5
    )
    set_text(sh, [(text, size, bold, text_color)], margin=(0.02, 0.02, 0.0, 0.0))
    return sh


def add_op_circle(slide, cx, cy, r, sym, fill=C_WHITE, border=C_SLATE_DARK,
                  text_color=C_SLATE_DARK, size=9.5, line_pt=1.1):
    sh = add_shape(
        slide, MSO_SHAPE.OVAL, cx - r, cy - r, 2 * r, 2 * r,
        fill=fill, line_color=border, line_pt=line_pt
    )
    set_text(sh, [(sym, size, True, text_color)], margin=(0.0, 0.0, 0.0, 0.0))
    return sh


def add_lora_dot(slide, cx, cy, label="L", r=0.095):
    sh = add_shape(
        slide, MSO_SHAPE.OVAL, cx - r, cy - r, 2 * r, 2 * r,
        fill=C_CORAL, line_color=C_WHITE, line_pt=1.0
    )
    set_text(sh, [(label, 6.8, True, C_WHITE)], margin=(0.0, 0.0, 0.0, 0.0))
    return sh


def add_stacked_tensor_block(slide, x, y, w, h, lines, fill=C_BLUE_MID,
                             border=C_BLUE_DARK, back_fill=C_BLUE_SOFT,
                             layers=2, offset=0.045):
    """3D-offset stacked feature cards (visually communicates multi-channel tensor depth)."""
    for i in range(layers, 0, -1):
        add_shape(
            slide, MSO_SHAPE.ROUNDED_RECTANGLE,
            x + i * offset, y - i * offset * 0.7, w, h,
            fill=back_fill if i == layers else C_BLUE_SOFT,
            line_color=border, line_pt=0.75, adj=0.14
        )
    front = add_shape(
        slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h,
        fill=fill, line_color=border, line_pt=1.15, adj=0.14
    )
    set_text(front, lines, margin=(0.03, 0.03, 0.02, 0.02))
    return front


def add_trapezoid_sampler(slide, x, y, w, h, label, is_up=False,
                          fill=C_NAVY_SOFT, border=C_NAVY, text_color=C_NAVY,
                          size=7.5, horizontal=False):
    """Tapered trapezoid for Down (narrower) / Up (wider) spatial resampling."""
    rot = 0
    if horizontal:
        rot = 270 if is_up else 90
    else:
        rot = 0 if is_up else 180
    sh = add_shape(
        slide, MSO_SHAPE.TRAPEZOID, x, y, w, h,
        fill=fill, line_color=border, line_pt=1.05, adj=0.22, rotation=rot
    )
    # Put clean unrotated textbox over trapezoid so text stays upright!
    add_textbox(
        slide, x - 0.04, y, w + 0.08, h,
        [(label, size, True, text_color)], align=PP_ALIGN.CENTER
    )
    return sh


def add_hex_node(slide, x, y, w, h, lines, fill=C_OCEAN_MID, border=C_OCEAN_DARK,
                 line_pt=1.05, adj=0.18):
    sh = add_shape(
        slide, MSO_SHAPE.HEXAGON, x, y, w, h,
        fill=fill, line_color=border, line_pt=line_pt, adj=adj
    )
    set_text(sh, lines, margin=(0.03, 0.03, 0.01, 0.01))
    return sh


def add_module_card(slide, x, y, w, h, title, badge_text,
                    bg=C_BLUE_PALE, border=C_BLUE_DARK, header_bg=C_BLUE_DARK,
                    dashed=True, hdr_w=None, badge_w=None):
    """Clean card with subtle tinted surface + crisp top title pill & right badge."""
    card = add_shape(
        slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h,
        fill=bg, line_color=border, line_pt=1.0, dashed=dashed, adj=0.04
    )
    if badge_text:
        bw = badge_w if badge_w is not None else min(1.55, max(0.88, len(badge_text) * 0.085 + 0.24))
    else:
        bw = 0.0
    max_hdr_w = w - bw - (0.28 if badge_text else 0.18)
    hw = hdr_w if hdr_w is not None else min(max_hdr_w, max(1.80, len(title) * 0.095 + 0.30))
    hw = min(hw, max_hdr_w)
    hdr = add_shape(
        slide, MSO_SHAPE.ROUNDED_RECTANGLE, x + 0.09, y + 0.07, hw, 0.25,
        fill=header_bg, line_color=None, adj=0.35
    )
    set_text(hdr, [(title, 8.0, True, C_WHITE)], align=PP_ALIGN.LEFT,
             margin=(0.08, 0.05, 0.0, 0.0))
    if badge_text and bw > 0.55:
        add_pill(
            slide, x + w - bw - 0.09, y + 0.08, bw, 0.22,
            badge_text, fill=C_WHITE, border=border,
            text_color=header_bg, size=6.9, bold=True, line_pt=0.8
        )
    return card


def add_photo_card(slide, img_path, x, y, w, h, title, subtitle,
                   border_color=C_NAVY, badge_fill=C_NAVY, sub_inside=False):
    """Rounded framed image card with crisp title pill and optional bottom badge."""
    add_shape(
        slide, MSO_SHAPE.ROUNDED_RECTANGLE, x - 0.03, y - 0.03, w + 0.06, h + 0.06,
        fill=C_WHITE, line_color=border_color, line_pt=1.35, adj=0.05
    )
    slide.shapes.add_picture(img_path, Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    add_pill(
        slide, x + 0.04, y - 0.22, w - 0.08, 0.22, title,
        fill=badge_fill, border=None, text_color=C_WHITE, size=7.8, bold=True
    )
    if subtitle:
        if sub_inside:
            # Clean translucent-look crisp pill docked at bottom inside photo frame (no connector collision!)
            add_pill(
                slide, x + 0.05, y + h - 0.21, w - 0.10, 0.19, subtitle,
                fill=C_WHITE, border=border_color, text_color=C_NAVY, size=6.5, bold=True, line_pt=0.7
            )
        else:
            add_textbox(
                slide, x - 0.06, y + h + 0.05, w + 0.12, 0.26,
                [(subtitle, 7.1, False, C_TEXT_MUTED)], align=PP_ALIGN.CENTER
            )


def add_mini_fft_icon(slide, x, y, size=0.42):
    """Native PPT mini 2D radial low-pass spectrum icon."""
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, size, size,
              fill=C_NAVY, line_color=C_OCEAN_DARK, line_pt=0.8, adj=0.14)
    # Crosshair axes
    add_line(slide, x + 0.04, y + size / 2, x + size - 0.04, y + size / 2,
             color=C_SLATE_MID, width_pt=0.5, dashed=True)
    add_line(slide, x + size / 2, y + 0.04, x + size / 2, y + size - 0.04,
             color=C_SLATE_MID, width_pt=0.5, dashed=True)
    # Concentric low-pass soft ring
    r1 = size * 0.34
    r2 = size * 0.18
    add_shape(slide, MSO_SHAPE.OVAL, x + size / 2 - r1, y + size / 2 - r1, 2 * r1, 2 * r1,
              fill=C_OCEAN, line_color=C_OCEAN_MID, line_pt=0.7)
    add_shape(slide, MSO_SHAPE.OVAL, x + size / 2 - r2, y + size / 2 - r2, 2 * r2, 2 * r2,
              fill=C_WHITE, line_color=None)


def add_mini_grid_icon(slide, x, y, size=0.34, cells=3, fill=C_OCEAN_SOFT, stroke=C_OCEAN_DARK):
    """Native PPT mini grid icon representing 8x8 / 16x16 adaptive pooling."""
    add_shape(slide, MSO_SHAPE.RECTANGLE, x, y, size, size,
              fill=fill, line_color=stroke, line_pt=0.85)
    step = size / cells
    for k in range(1, cells):
        add_line(slide, x + k * step, y, x + k * step, y + size, color=stroke, width_pt=0.5)
        add_line(slide, x, y + k * step, x + size, y + k * step, color=stroke, width_pt=0.5)


def add_mini_c2_curve(slide, x, y, w, h):
    """Native PPT freeform plot of C^2 zero-curvature asymmetric tanh gain G_sym(k)."""
    # Plot container
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h,
              fill=C_WHITE, line_color=C_CORAL, line_pt=0.9, adj=0.08)
    # Axes
    ox = x + w * 0.34
    oy = y + h * 0.66
    add_line(slide, x + 0.08, oy, x + w - 0.08, oy, color=C_SLATE_MID, width_pt=0.75, arrow=True, arrow_w="sm")
    add_line(slide, ox, y + h - 0.08, ox, y + 0.08, color=C_SLATE_MID, width_pt=0.75, arrow=True, arrow_w="sm")
    # Dashed upper/lower asymptotes g_max=6.0, g_min=0.5
    add_line(slide, x + 0.10, y + 0.14, x + w - 0.10, y + 0.14, color=C_CORAL_MID, width_pt=0.65, dashed=True)
    # Freeform smooth curve for G_sym(k)
    n_pts = 18
    pts = []
    for i in range(n_pts + 1):
        k = -2.0 + 6.5 * (i / n_pts)
        g = (1.0 + 5.0 * math.tanh(k / 5.0)) if k >= 0 else (1.0 + 0.5 * math.tanh(k / 0.5))
        px = ox + (k / 6.5) * (w * 0.72)
        py = oy - ((g - 1.0) / 5.2) * (h * 0.52)
        px = max(x + 0.08, min(x + w - 0.08, px))
        py = max(y + 0.12, min(y + h - 0.10, py))
        pts.append((px, py))
    fb = slide.shapes.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]))
    fb.add_line_segments([(Inches(px), Inches(py)) for px, py in pts[1:]], close=False)
    curve = fb.convert_to_shape()
    curve.fill.background()
    curve.line.color.rgb = C_CORAL_DARK
    curve.line.width = Pt(1.8)
    _clear_shadow(curve)
    # Origin inflection point dot (G(0)=1, G''(0)=0)
    add_shape(slide, MSO_SHAPE.OVAL, ox - 0.045, oy - 0.045, 0.09, 0.09,
              fill=C_NAVY, line_color=C_WHITE, line_pt=0.8)
    add_textbox(slide, x + 0.08, y + 0.14, w * 0.65, 0.20,
                [("增益上限 6.0", 6.2, True, C_CORAL_DARK)], align=PP_ALIGN.LEFT)
    add_textbox(slide, x + 0.04, y + h - 0.22, w - 0.08, 0.19,
                [("轻雾平滑起步 (G=1)", 6.1, True, C_NAVY)], align=PP_ALIGN.CENTER)


def add_lock_icon(slide, cx, cy, s=0.19, color=C_SLATE):
    """Crisp native editable padlock icon (arch + body)."""
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, cx - s * 0.30, cy - s * 0.62, s * 0.60, s * 0.62,
              fill=None, line_color=color, line_pt=1.8, adj=0.5)
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, cx - s * 0.48, cy - s * 0.12, s * 0.96, s * 0.68,
              fill=color, line_color=C_WHITE, line_pt=0.5, adj=0.20)
    add_shape(slide, MSO_SHAPE.OVAL, cx - s * 0.12, cy + s * 0.11, s * 0.24, s * 0.24,
              fill=C_WHITE, line_color=None)


# ---------------------------------------------------------------------------
# SLIDE 1: ASF-Net (015e) Split U-Shape Architecture (Upgraded arch_v4)
# ---------------------------------------------------------------------------
def build_slide1_ushape(prs, blank_layout):
    slide = prs.slides.add_slide(blank_layout)
    add_slide_header(
        slide,
        "空频双域去雾网络 ASF-Net（015e）架构总览（竖向 U 形视图）",
        "3 尺度无归一化编解码主干 · 训练 7.93M → 无损合并 4.65M（−41.9%）· OWH 官方加权 29.70 dB",
        tag_text="015e 主干 · U形视图",
    )

    hazy_img = os.path.join(ASSETS_DIR, "01984.jpg")
    clear_img = os.path.join(ASSETS_DIR, "01984_015e_MaritimeSFNetV2_OWHscreened_100k_B16G2_official.png")

    # ---------------- LEFT PANEL: (a) 3-Scale U-Shape Backbone ----------------
    # Subtle soft scale tier strips (monochromatic blue progression - clean!)
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 0.26, 2.26, 5.50, 1.32,
              fill=C_BLUE_PALE, line_color=C_BLUE_MID, line_pt=0.6, adj=0.05)
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 0.26, 3.96, 5.50, 1.24,
              fill=C_BLUE_SOFT, line_color=C_BLUE_MID, line_pt=0.6, adj=0.05)
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 0.26, 5.58, 5.50, 1.16,
              fill=C_OCEAN_SOFT, line_color=C_OCEAN_MID, line_pt=0.75, adj=0.05)

    # Scale labels centered cleanly in middle gutter (clear of all arrows!)
    add_textbox(slide, 2.08, 2.52, 1.72, 0.34, [
        ("阶段 1 · 全分辨率 (1×)", 7.5, True, C_NAVY),
        ("H × W × 36", 6.9, False, C_TEXT_MUTED),
    ], align=PP_ALIGN.CENTER)
    add_textbox(slide, 2.08, 4.00, 1.72, 0.34, [
        ("阶段 2 · 中尺度 (1/2)", 7.5, True, C_NAVY),
        ("H/2 × W/2 × 72", 6.9, False, C_TEXT_MUTED),
    ], align=PP_ALIGN.CENTER)
    add_textbox(slide, 0.36, 5.61, 5.30, 0.24, [
        ("阶段 3 · 1/4 空频瓶颈层（H/4 × W/4 × 144 · 协同处理大范围雾层与水平海天线）", 7.2, True, C_OCEAN_DARK),
    ], align=PP_ALIGN.CENTER)

    # Top realistic hazy & restored images (caption cleanly docked inside photo frame -> zero arrow crossing!)
    add_photo_card(
        slide, hazy_img, 0.62, 0.98, 1.66, 1.10,
        title="有雾输入 I", subtitle="合成中雾 10.46 dB",
        border_color=C_SLATE, badge_fill=C_SLATE, sub_inside=True
    )
    add_photo_card(
        slide, clear_img, 3.74, 0.98, 1.66, 1.10,
        title="去雾输出 Ĵ", subtitle="015e: 34.74 dB (+24.3)",
        border_color=C_BLUE_DARK, badge_fill=C_NAVY, sub_inside=True
    )

    # Raw Radiance Skip I (routed cleanly at y=2.40 ABOVE Scale 1 label!)
    add_poly_arrow(
        slide, [(2.31, 1.52), (3.00, 1.52), (3.00, 2.42), (3.76, 2.42)],
        color=C_CORAL_DARK, width_pt=1.2, dashed=True, arrow=True
    )
    add_pill(slide, 2.43, 1.40, 1.15, 0.22, "原图直连通道 I",
             fill=C_CORAL_SOFT, border=C_CORAL, text_color=C_CORAL_DARK, size=7.0)

    # MIMO input rail on far left (Input left -> Down1(+) & Down2(+))
    add_poly_arrow(slide, [(0.59, 1.52), (0.36, 1.52), (0.36, 5.38), (0.58, 5.38)],
                   color=C_CORAL, width_pt=1.05, dashed=True, arrow=True)
    add_line(slide, 0.36, 3.76, 0.58, 3.76, color=C_CORAL, width_pt=1.05, dashed=True, arrow=True)
    add_pill(slide, 0.58, 3.65, 0.62, 0.22, "原图↓2",
             fill=C_CORAL_SOFT, border=C_CORAL, text_color=C_CORAL_DARK, size=6.6)
    add_pill(slide, 0.58, 5.27, 0.62, 0.22, "原图↓4",
             fill=C_CORAL_SOFT, border=C_CORAL, text_color=C_CORAL_DARK, size=6.6)

    # --- Encoder Column (x_center = 1.45) ---
    add_line(slide, 1.45, 2.11, 1.45, 2.38, color=C_SLATE_DARK, width_pt=1.2, arrow=True)
    stem = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 0.76, 2.38, 1.38, 0.30,
                     fill=C_NAVY_SOFT, line_color=C_NAVY, line_pt=1.0, adj=0.35)
    set_text(stem, [("浅层提取 3×3 卷积", 7.2, True, C_NAVY)])
    add_line(slide, 1.45, 2.68, 1.45, 2.84, color=C_SLATE_DARK, width_pt=1.1, arrow=True)

    # Enc1 Rep5-CD x3 (stacked slab)
    add_stacked_tensor_block(
        slide, 0.70, 2.86, 1.46, 0.58,
        [("多方向重参数卷积 ×3", 7.3, True, C_NAVY), ("5分支提取边缘与纹理", 6.4, False, C_SLATE)],
        fill=C_BLUE_MID, border=C_BLUE_DARK, back_fill=C_BLUE_SOFT, layers=2, offset=0.04
    )

    # Down1 trapezoid + MIMO add
    add_line(slide, 1.45, 3.44, 1.45, 3.61, color=C_SLATE_DARK, width_pt=1.1, arrow=True)
    add_trapezoid_sampler(slide, 1.88, 3.62, 0.74, 0.27, "下采样↓2", is_up=False, size=6.8)
    add_op_circle(slide, 1.45, 3.76, 0.11, "+", fill=C_WHITE, border=C_SLATE_DARK, size=9.0)
    add_line(slide, 1.20, 3.76, 1.34, 3.76, color=C_CORAL, width_pt=1.0, arrow=True)
    add_line(slide, 1.88, 3.76, 1.56, 3.76, color=C_NAVY, width_pt=0.8, dashed=True)
    add_line(slide, 1.45, 3.87, 1.45, 4.24, color=C_SLATE_DARK, width_pt=1.1, arrow=True)

    # Enc2 Rep5-CD x3
    add_stacked_tensor_block(
        slide, 0.70, 4.26, 1.46, 0.66,
        [("多方向重参数卷积 ×3", 7.3, True, C_NAVY), ("中尺度局部纹理编码", 6.4, False, C_SLATE)],
        fill=C_BLUE_MID, border=C_BLUE_DARK, back_fill=C_BLUE_SOFT, layers=2, offset=0.04
    )

    # Down2 trapezoid + MIMO add -> routed cleanly into Bot x2 (x=0.78)!
    add_line(slide, 1.45, 4.92, 1.45, 5.25, color=C_SLATE_DARK, width_pt=1.1, arrow=True)
    add_trapezoid_sampler(slide, 1.88, 5.25, 0.74, 0.27, "下采样↓2", is_up=False, size=6.8)
    add_op_circle(slide, 1.45, 5.38, 0.11, "+", fill=C_WHITE, border=C_SLATE_DARK, size=9.0)
    add_line(slide, 1.20, 5.38, 1.34, 5.38, color=C_CORAL, width_pt=1.0, arrow=True)
    add_line(slide, 1.88, 5.38, 1.56, 5.38, color=C_NAVY, width_pt=0.8, dashed=True)
    add_poly_arrow(slide, [(1.45, 5.49), (1.45, 5.55), (0.78, 5.55), (0.78, 5.91)],
                   color=C_SLATE_DARK, width_pt=1.1, arrow=True)

    # --- Scale 3 Bottleneck sequence (y = 5.93..6.54) ---
    bn_specs = [
        (0.40, 0.75, [("混合注意", 6.5, True, C_NAVY), ("残差 ×2", 6.5, True, C_NAVY), ("通道+空间", 5.7, False, C_SLATE_DARK)], C_BLUE_MID, C_BLUE_DARK, False, False),
        (1.23, 0.88, [("空频瓶颈", 6.6, True, C_NAVY), ("模块", 6.6, True, C_NAVY), ("滤波+行列", 5.7, False, C_SLATE_DARK)], C_OCEAN_MID, C_OCEAN_DARK, True, True),
        (2.19, 0.75, [("混合注意", 6.5, True, C_NAVY), ("残差 ×3", 6.5, True, C_NAVY), ("通道+空间", 5.7, False, C_SLATE_DARK)], C_BLUE_MID, C_BLUE_DARK, False, False),
        (3.02, 0.88, [("空频瓶颈", 6.6, True, C_NAVY), ("模块", 6.6, True, C_NAVY), ("滤波+行列", 5.7, False, C_SLATE_DARK)], C_OCEAN_MID, C_OCEAN_DARK, True, True),
        (3.98, 0.75, [("混合注意", 6.5, True, C_NAVY), ("残差 ×3", 6.5, True, C_NAVY), ("通道+空间", 5.7, False, C_SLATE_DARK)], C_BLUE_MID, C_BLUE_DARK, False, False),
        (4.81, 0.86, [("高低频", 6.5, True, C_NAVY), ("跳连 3", 6.5, True, C_NAVY), ("低频融合", 5.7, False, C_SLATE_DARK)], C_GREEN_MID, C_GREEN_DARK, True, False),
    ]
    for i, (bx, bw, tlines, bf, bdr, has_l, is_new) in enumerate(bn_specs):
        sh = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, bx, 5.92, bw, 0.60,
                       fill=bf, line_color=bdr, line_pt=1.15, adj=0.16)
        set_text(sh, tlines, margin=(0.01, 0.01, 0.01, 0.01))
        if has_l:
            add_lora_dot(slide, bx + bw - 0.03, 5.94, "L", r=0.085)
        if is_new:
            add_pill(slide, bx + 0.06, 6.45, bw - 0.12, 0.16, "015e",
                     fill=C_NAVY, text_color=C_WHITE, size=5.8)
        if i < len(bn_specs) - 1:
            nx = bn_specs[i + 1][0]
            add_line(slide, bx + bw, 6.22, nx, 6.22, color=C_SLATE_DARK, width_pt=1.0, arrow=True)
    # Bottleneck residual F3 skip under blocks into FCSF3
    add_poly_arrow(
        slide, [(0.78, 6.52), (0.78, 6.68), (5.24, 6.68), (5.24, 6.53)],
        color=C_GREEN_DARK, width_pt=1.05, dashed=False, arrow=True
    )

    # --- Decoder Column (x_center = 4.58) ---
    # Up2 from FCSF3 -> FCSF2
    add_line(slide, 5.24, 5.92, 5.24, 5.52, color=C_SLATE_DARK, width_pt=1.1)
    add_line(slide, 5.24, 5.52, 4.58, 5.52, color=C_SLATE_DARK, width_pt=1.1)
    add_line(slide, 4.58, 5.52, 4.58, 5.14, color=C_SLATE_DARK, width_pt=1.1, arrow=True)
    add_trapezoid_sampler(slide, 4.16, 5.24, 0.84, 0.26, "上采样 ↑2×", is_up=True, size=6.7)

    # Scale 2 Decoder: FCSF2 -> Rep5-CD x3 -> L2-AnisoLK
    add_hex_node(slide, 3.80, 4.82, 1.56, 0.32,
                 [("高低频跳连 2 (自适应融合)", 6.5, True, C_GREEN_DARK)],
                 fill=C_GREEN_MID, border=C_GREEN_DARK, adj=0.14)
    add_lora_dot(slide, 5.32, 4.84, "L", r=0.085)
    add_stacked_tensor_block(
        slide, 3.84, 4.41, 1.48, 0.34,
        [("多方向重参数卷积 ×3", 6.9, True, C_NAVY)],
        fill=C_BLUE_MID, border=C_BLUE_DARK, back_fill=C_BLUE_SOFT, layers=1, offset=0.035
    )
    l2_lk = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 3.82, 4.02, 1.52, 0.30,
                      fill=C_OCEAN_MID, line_color=C_OCEAN_DARK, line_pt=1.05, adj=0.35)
    set_text(l2_lk, [("中尺度条形大核 (15×1/1×15)", 6.3, True, C_NAVY)])
    add_line(slide, 4.58, 4.82, 4.58, 4.75, color=C_SLATE_DARK, width_pt=1.0)
    add_line(slide, 4.58, 4.41, 4.58, 4.32, color=C_SLATE_DARK, width_pt=1.0)

    # Skip F2 (Enc2 -> FCSF2)
    add_poly_arrow(
        slide, [(2.20, 4.59), (2.96, 4.59), (2.96, 4.98), (3.80, 4.98)],
        color=C_GREEN_DARK, width_pt=1.15, arrow=True
    )
    add_textbox(slide, 2.22, 4.62, 1.52, 0.20,
                [("F₂ (低频自适应融合+细节)", 6.3, True, C_GREEN_DARK)], align=PP_ALIGN.CENTER)

    # Up1 from L2-AnisoLK -> FCSF1
    add_line(slide, 4.58, 4.02, 4.58, 3.53, color=C_SLATE_DARK, width_pt=1.1, arrow=True)
    add_trapezoid_sampler(slide, 4.16, 3.63, 0.84, 0.26, "上采样 ↑2×", is_up=True, size=6.7)

    # Scale 1 Decoder: FCSF1 (HP only) -> Rep5-CD x3 -> BASR + Refine
    add_hex_node(slide, 3.80, 3.21, 1.56, 0.32,
                 [("高低频跳连 1 (仅传高频细节)", 6.4, True, C_GREEN_DARK)],
                 fill=C_GREEN_MID, border=C_GREEN_DARK, adj=0.14)
    add_stacked_tensor_block(
        slide, 3.84, 2.82, 1.48, 0.32,
        [("多方向重参数卷积 ×3", 6.9, True, C_NAVY)],
        fill=C_BLUE_MID, border=C_BLUE_DARK, back_fill=C_BLUE_SOFT, layers=1, offset=0.035
    )
    basr_box = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 3.72, 2.34, 1.72, 0.42,
                         fill=C_CORAL_MID, line_color=C_CORAL_DARK, line_pt=1.25, adj=0.32)
    set_text(basr_box, [
        ("平滑增益重建 + 浓雾精修头", 6.8, True, C_CORAL_DARK),
        ("增益上限 6.0 · 015e 升级", 6.2, False, C_NAVY),
    ])
    add_line(slide, 4.58, 2.34, 4.58, 2.08, color=C_SLATE_DARK, width_pt=1.25, arrow=True)

    # Skip F1 (Enc1 -> FCSF1)
    add_poly_arrow(
        slide, [(2.20, 3.15), (2.96, 3.15), (2.96, 3.37), (3.80, 3.37)],
        color=C_GREEN_DARK, width_pt=1.15, arrow=True
    )
    add_textbox(slide, 2.22, 3.16, 1.54, 0.20,
                [("F₁ (仅传高频 · 阻断浅层雾)", 6.3, True, C_GREEN_DARK)], align=PP_ALIGN.CENTER)

    # Left panel caption
    add_textbox(slide, 0.26, 6.82, 5.50, 0.26,
                [("(a) ASF-Net（015e）三尺度无归一化主干 · 推理期自动合并多方向卷积零开销", 7.8, True, C_NAVY)],
                align=PP_ALIGN.CENTER)

    # Vertical dashed divider between Left Overview and Right Sub-modules
    add_line(slide, 5.88, 0.80, 5.88, 7.12, color=C_SLATE_MID, width_pt=0.9, dashed=True)

    # ---------------- RIGHT PANEL: 5 Rich Sub-Module Cards ----------------

    # === (b) Rep5-CD 5-Branch Reparameterization ===
    add_module_card(
        slide, 6.02, 0.80, 3.46, 1.56,
        "(b) 多方向重参数卷积（5分支可合并）", "−41.9% 参数",
        bg=C_BLUE_PALE, border=C_BLUE_DARK, header_bg=C_BLUE_DARK, badge_w=0.90
    )
    branches = [
        ("3×3 标准卷积（常规纹理）", C_NAVY_SOFT, C_NAVY),
        ("1×1 逐点卷积（通道混合）", C_SLATE_SOFT, C_SLATE),
        ("1×3 水平差分（横向边缘）", C_BLUE_MID, C_BLUE_DARK),
        ("3×1 垂直差分（纵向边缘）", C_OCEAN_MID, C_OCEAN_DARK),
        ("3×3 中心差分（轮廓增强）", C_GREEN_MID, C_GREEN_DARK),
    ]
    bx0, bw0 = 6.20, 1.48
    add_line(slide, 6.06, 1.68, 6.14, 1.68, color=C_SLATE_DARK, width_pt=1.0)
    add_line(slide, 6.14, 1.24, 6.14, 2.16, color=C_SLATE_DARK, width_pt=0.95)
    add_line(slide, 7.75, 1.24, 7.75, 2.16, color=C_SLATE_DARK, width_pt=0.95)
    for idx, (btxt, bfill, bbdr) in enumerate(branches):
        by = 1.15 + idx * 0.225
        add_line(slide, 6.14, by + 0.09, bx0, by + 0.09, color=C_SLATE_DARK, width_pt=0.85)
        add_pill(slide, bx0, by, bw0, 0.185, btxt, fill=bfill, border=bbdr,
                 text_color=C_NAVY, size=6.0, bold=True, line_pt=0.75)
        add_line(slide, bx0 + bw0, by + 0.09, 7.75, by + 0.09, color=C_SLATE_DARK, width_pt=0.85)
    add_line(slide, 7.75, 1.68, 7.83, 1.68, color=C_SLATE_DARK, width_pt=0.95)
    add_op_circle(slide, 7.91, 1.68, 0.085, "+", size=8.0)
    # Fold chevron
    chev = add_shape(slide, MSO_SHAPE.CHEVRON, 8.03, 1.54, 0.38, 0.28,
                     fill=C_NAVY, line_color=None)
    set_text(chev, [("合并", 5.5, True, C_WHITE)], margin=(0.0, 0.0, 0.0, 0.0))
    # Single dense 3x3 cube
    add_stacked_tensor_block(
        slide, 8.45, 1.36, 0.94, 0.64,
        [("单层 3×3", 7.4, True, C_WHITE), ("等价标准卷积", 6.2, False, C_BLUE_SOFT), ("零额外耗时", 6.2, True, C_CORAL_MID)],
        fill=C_BLUE_DARK, border=C_NAVY, back_fill=C_BLUE_MID, layers=1, offset=0.035
    )

    # === (c) DCA-PA Norm-Free Dual Attention ===
    add_module_card(
        slide, 9.60, 0.80, 3.48, 1.56,
        "(c) 混合注意力残差模块（无归一化）", "保留全局雾浓度",
        bg=C_SLATE_SOFT, border=C_SLATE, header_bg=C_SLATE, badge_w=1.06
    )
    add_line(slide, 9.68, 1.64, 9.82, 1.64, color=C_SLATE_DARK, width_pt=1.0)
    # Top residual rail
    add_poly_arrow(slide, [(9.76, 1.64), (9.76, 1.22), (12.84, 1.22), (12.84, 1.55)],
                   color=C_SLATE_DARK, width_pt=0.95, arrow=True)
    # CA + SA parallel pills
    add_line(slide, 9.82, 1.44, 9.82, 1.92, color=C_SLATE_DARK, width_pt=0.95)
    add_line(slide, 9.82, 1.44, 9.92, 1.44, color=C_SLATE_DARK, width_pt=0.95)
    add_line(slide, 9.82, 1.92, 9.92, 1.92, color=C_SLATE_DARK, width_pt=0.95)
    add_pill(slide, 9.92, 1.31, 0.96, 0.27, "通道注意力 (池化)", fill=C_BLUE_MID, border=C_BLUE_DARK, size=6.0)
    add_pill(slide, 9.92, 1.78, 0.96, 0.27, "空间注意力 (7×7)", fill=C_OCEAN_MID, border=C_OCEAN_DARK, size=6.0)
    add_line(slide, 10.88, 1.44, 10.97, 1.44, color=C_SLATE_DARK, width_pt=0.9)
    add_line(slide, 10.88, 1.92, 10.97, 1.92, color=C_SLATE_DARK, width_pt=0.9)
    add_line(slide, 10.97, 1.44, 10.97, 1.92, color=C_SLATE_DARK, width_pt=0.9)
    add_op_circle(slide, 11.06, 1.68, 0.085, "+", size=8.0)
    add_line(slide, 11.145, 1.68, 11.23, 1.68, color=C_SLATE_DARK, width_pt=0.95, arrow=True)
    # Interleaved grouped DW 7x7 hexagon
    add_hex_node(slide, 11.23, 1.45, 0.92, 0.46,
                 [("像素注意力", 6.4, True, C_NAVY), ("分组 7×7 卷积", 5.9, True, C_OCEAN_DARK)],
                 fill=C_OCEAN_SOFT, border=C_OCEAN_DARK, adj=0.16)
    add_line(slide, 12.15, 1.68, 12.23, 1.68, color=C_SLATE_DARK, width_pt=0.95, arrow=True)
    add_pill(slide, 12.23, 1.53, 0.44, 0.30, "0~2\n门控", fill=C_GREEN_MID, border=C_GREEN_DARK,
             text_color=C_GREEN_DARK, size=5.9)
    add_line(slide, 12.67, 1.68, 12.75, 1.68, color=C_SLATE_DARK, width_pt=0.95)
    add_op_circle(slide, 12.84, 1.68, 0.09, "×", size=8.0)
    add_line(slide, 12.93, 1.68, 13.02, 1.68, color=C_SLATE_DARK, width_pt=1.0, arrow=True)
    add_textbox(slide, 9.68, 2.09, 3.32, 0.22,
                [("输出门控 ∈ (0, 2) · 不做归一化完整保留画面雾度 · 精准分离船体边界", 6.3, False, C_TEXT_MUTED)],
                align=PP_ALIGN.CENTER)

    # === (d) ASFB-V2: MS-LFM + AnisoLK + AxialGlobalProfile (015e CORE HERO) ===
    add_module_card(
        slide, 6.02, 2.46, 7.06, 2.06,
        "(d) 空频多尺度瓶颈模块（015e 核心升级）", "低频微调挂载域",
        bg=C_OCEAN_SOFT, border=C_OCEAN_DARK, header_bg=C_OCEAN_DARK, badge_w=1.18
    )

    # Sub-column dividers + sequential flow chevrons (① -> ② -> ③) inside (d)
    add_line(slide, 8.32, 2.88, 8.32, 4.40, color=C_OCEAN_MID, width_pt=0.9, dashed=True)
    add_line(slide, 10.74, 2.88, 10.74, 4.40, color=C_OCEAN_MID, width_pt=0.9, dashed=True)
    add_shape(slide, MSO_SHAPE.CHEVRON, 8.22, 3.55, 0.20, 0.22, fill=C_OCEAN_DARK)
    add_shape(slide, MSO_SHAPE.CHEVRON, 10.64, 3.55, 0.20, 0.22, fill=C_CORAL_DARK)

    # -- Col 1: MS-LFM (x = 6.10..8.26) --
    add_textbox(slide, 6.10, 2.82, 2.16, 0.22,
                [("① 傅里叶低频滤波模块", 7.3, True, C_NAVY)], align=PP_ALIGN.CENTER)
    # Mini grid + Mod predictor
    add_mini_grid_icon(slide, 6.18, 3.14, size=0.34, cells=3)
    add_textbox(slide, 6.08, 3.49, 0.56, 0.18, [("8²+16²", 6.0, True, C_OCEAN_DARK)], align=PP_ALIGN.CENTER)
    add_line(slide, 6.54, 3.31, 6.68, 3.31, color=C_SLATE_DARK, width_pt=0.9, arrow=True)
    mod_p = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 6.68, 3.13, 0.88, 0.36,
                      fill=C_CORAL_SOFT, line_color=C_CORAL_DARK, line_pt=1.0, adj=0.22)
    set_text(mod_p, [("3×3→调制权重", 6.3, True, C_CORAL_DARK)])
    add_lora_dot(slide, 7.53, 3.15, "L", r=0.075)

    # FFT path below
    add_hex_node(slide, 6.12, 3.78, 0.62, 0.34, [("傅里叶", 6.2, True, C_NAVY)],
                 fill=C_WHITE, border=C_OCEAN_DARK, adj=0.2)
    add_line(slide, 6.74, 3.95, 6.82, 3.95, color=C_SLATE_DARK, width_pt=0.85, arrow=True)
    add_mini_fft_icon(slide, 6.83, 3.74, size=0.40)
    add_line(slide, 7.24, 3.95, 7.31, 3.95, color=C_SLATE_DARK, width_pt=0.85, arrow=True)
    add_hex_node(slide, 7.31, 3.78, 0.58, 0.34, [("逆变换", 6.2, True, C_NAVY)],
                 fill=C_WHITE, border=C_OCEAN_DARK, adj=0.2)
    add_line(slide, 7.89, 3.95, 7.96, 3.95, color=C_SLATE_DARK, width_pt=0.85)
    add_op_circle(slide, 8.05, 3.95, 0.085, "×", size=8.0)
    add_poly_arrow(slide, [(7.56, 3.31), (8.05, 3.31), (8.05, 3.86)],
                   color=C_CORAL_DARK, width_pt=0.9, arrow=True)
    add_textbox(slide, 6.10, 4.21, 2.16, 0.22,
                [("分离大面积平滑雾层 · 多尺度自适应调权", 6.2, False, C_TEXT_MUTED)], align=PP_ALIGN.CENTER)

    # -- Col 2: AnisoLK 4-Group Proportional Kernel Icons (x = 8.40..10.68) --
    add_textbox(slide, 8.40, 2.82, 2.28, 0.22,
                [("② 十字条形大核卷积", 7.3, True, C_NAVY)], align=PP_ALIGN.CENTER)
    split_sh = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 8.44, 3.30, 0.36, 0.72,
                         fill=C_BLUE_MID, line_color=C_BLUE_DARK, line_pt=0.95, adj=0.25)
    set_text(split_sh, [("1×1", 6.5, True, C_NAVY), ("分4组", 5.8, False, C_SLATE_DARK)])
    add_lora_dot(slide, 8.78, 3.32, "L", r=0.075)

    # Proportional kernel visual icons
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 8.90, 3.16, 0.54, 0.11,
              fill=C_OCEAN_DARK, line_color=None, adj=0.45)
    add_textbox(slide, 9.48, 3.10, 0.70, 0.22, [("1×31 水平", 6.2, True, C_NAVY)], align=PP_ALIGN.LEFT)
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 9.12, 3.35, 0.10, 0.34,
              fill=C_BLUE_DARK, line_color=None, adj=0.45)
    add_textbox(slide, 9.48, 3.41, 0.70, 0.22, [("31×1 垂直", 6.2, True, C_NAVY)], align=PP_ALIGN.LEFT)
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 9.05, 3.74, 0.24, 0.24,
              fill=C_OCEAN, line_color=C_OCEAN_DARK, line_pt=0.7, adj=0.14)
    add_textbox(slide, 9.48, 3.74, 0.70, 0.22, [("15×15 团雾", 6.2, True, C_NAVY)], align=PP_ALIGN.LEFT)
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 9.11, 4.04, 0.13, 0.13,
              fill=C_SLATE, line_color=None, adj=0.15)
    add_textbox(slide, 9.48, 4.00, 0.70, 0.20, [("3×3 细边", 6.2, True, C_NAVY)], align=PP_ALIGN.LEFT)

    # Concat + Out proj
    add_op_circle(slide, 10.23, 3.66, 0.085, "拼", fill=C_WHITE, border=C_OCEAN_DARK, size=6.8)
    outp = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 10.36, 3.38, 0.30, 0.56,
                     fill=C_BLUE_MID, line_color=C_BLUE_DARK, line_pt=0.95, adj=0.25)
    set_text(outp, [("1×1", 6.2, True, C_NAVY), ("融合", 5.6, False, C_SLATE_DARK)])
    add_lora_dot(slide, 10.64, 3.40, "L", r=0.075)
    add_textbox(slide, 8.40, 4.21, 2.28, 0.22,
                [("沿水平海天线与纵深方向聚合大范围雾特征", 6.1, False, C_TEXT_MUTED)], align=PP_ALIGN.CENTER)

    # -- Col 3: AxialGlobalProfile (015e NEW!) (x = 10.80..13.00) --
    add_textbox(slide, 10.80, 2.82, 2.20, 0.22,
                [("③ 全图行列感知 (015e新增)", 7.2, True, C_CORAL_DARK)], align=PP_ALIGN.CENTER)

    # Visual Row-Profile widget (horizontal stripes -> vertical 1D Conv)
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 10.86, 3.10, 2.08, 0.44,
              fill=C_WHITE, line_color=C_OCEAN_DARK, line_pt=0.9, adj=0.18)
    for k in range(3):
        add_shape(slide, MSO_SHAPE.RECTANGLE, 10.94, 3.18 + k * 0.10, 0.34, 0.055,
                  fill=C_OCEAN if k != 1 else C_NAVY)
    add_textbox(slide, 11.32, 3.12, 1.58, 0.40, [
        ("按行全局聚合 (全宽均值+极值)", 6.4, True, C_NAVY),
        ("一维卷积：感知天空→海面渐变", 5.9, False, C_TEXT_MUTED),
    ], align=PP_ALIGN.LEFT)

    # Visual Col-Profile widget (vertical stripes -> horizontal 1D Conv)
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 10.86, 3.60, 2.08, 0.44,
              fill=C_WHITE, line_color=C_BLUE_DARK, line_pt=0.9, adj=0.18)
    for k in range(4):
        add_shape(slide, MSO_SHAPE.RECTANGLE, 10.95 + k * 0.085, 3.67, 0.045, 0.30,
                  fill=C_BLUE if k != 2 else C_NAVY)
    add_textbox(slide, 11.32, 3.62, 1.58, 0.40, [
        ("按列全局聚合 (全高均值+极值)", 6.4, True, C_NAVY),
        ("一维卷积：感知横向雾团与目标", 5.9, False, C_TEXT_MUTED),
    ], align=PP_ALIGN.LEFT)

    add_pill(slide, 10.90, 4.12, 2.00, 0.28, "100% 全图视野 · 避免自注意力暗斑",
             fill=C_NAVY, text_color=C_WHITE, size=6.2, bold=True)

    # === (e) Scene-FCSF Frequency-Decoupled Convex Skip Fusion ===
    add_module_card(
        slide, 6.02, 4.62, 3.38, 1.98,
        "(e) 高低频分离跳连模块", "浓雾阻低频",
        bg=C_GREEN_SOFT, border=C_GREEN_DARK, header_bg=C_GREEN_DARK, badge_w=0.92
    )
    add_pill(slide, 6.10, 5.14, 0.62, 0.27, "编码特征", fill=C_BLUE_MID, border=C_BLUE_DARK, size=6.4)
    add_pill(slide, 6.10, 5.86, 0.62, 0.27, "解码特征", fill=C_GREEN_MID, border=C_GREEN_DARK, size=6.4)
    add_line(slide, 6.72, 5.275, 6.82, 5.275, color=C_SLATE_DARK, width_pt=0.9, arrow=True)
    add_hex_node(slide, 6.82, 5.10, 0.68, 0.35, [("高低频分离", 5.9, True, C_NAVY)],
                 fill=C_WHITE, border=C_GREEN_DARK, adj=0.2)
    # High pass top arc cleanly below header pill (y=5.01!)
    add_poly_arrow(slide, [(7.16, 5.10), (7.16, 5.01), (8.42, 5.01), (8.42, 5.24)],
                   color=C_GREEN_DARK, width_pt=0.95, arrow=True)
    add_pill(slide, 7.42, 4.93, 0.80, 0.17, "编码高频细节", fill=C_WHITE, border=C_GREEN_MID,
             text_color=C_GREEN_DARK, size=5.8, bold=True, line_pt=0.6)

    # Gate + Scene capsule
    gate = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 6.92, 5.54, 1.14, 0.44,
                     fill=C_WHITE, line_color=C_GREEN_DARK, line_pt=1.05, adj=0.24)
    set_text(gate, [("局部卷积 + 全局场景", 6.0, True, C_GREEN_DARK), ("自适应权重 → (α, β)", 6.0, True, C_NAVY)])
    add_lora_dot(slide, 8.03, 5.56, "L", r=0.075)
    add_line(slide, 7.16, 5.45, 7.16, 5.54, color=C_SLATE_DARK, width_pt=0.9, arrow=True)
    add_line(slide, 6.72, 5.995, 7.16, 5.995, color=C_SLATE_DARK, width_pt=0.9)
    add_line(slide, 7.16, 5.995, 7.16, 5.98, color=C_SLATE_DARK, width_pt=0.9)

    # Multipliers & Sum -> 1x1 Conv
    add_op_circle(slide, 8.42, 5.33, 0.085, "×", size=8.0)
    add_op_circle(slide, 8.42, 5.88, 0.085, "×", size=8.0)
    add_poly_arrow(slide, [(8.06, 5.68), (8.22, 5.68), (8.22, 5.33), (8.33, 5.33)],
                   color=C_GREEN_DARK, width_pt=0.85, arrow=True)
    add_poly_arrow(slide, [(8.06, 5.82), (8.22, 5.82), (8.22, 5.88), (8.33, 5.88)],
                   color=C_GREEN_DARK, width_pt=0.85, arrow=True)
    add_op_circle(slide, 8.70, 5.60, 0.09, "+", size=8.5)
    add_line(slide, 8.505, 5.33, 8.64, 5.53, color=C_SLATE_DARK, width_pt=0.85)
    add_line(slide, 8.505, 5.88, 8.64, 5.67, color=C_SLATE_DARK, width_pt=0.85)
    c11 = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 8.88, 5.36, 0.44, 0.48,
                    fill=C_GREEN_MID, line_color=C_GREEN_DARK, line_pt=1.0, adj=0.22)
    set_text(c11, [("1×1", 6.8, True, C_NAVY), ("融合", 6.0, False, C_SLATE_DARK)])
    add_lora_dot(slide, 9.30, 5.38, "L", r=0.075)
    add_line(slide, 8.79, 5.60, 8.88, 5.60, color=C_SLATE_DARK, width_pt=0.9, arrow=True)
    add_textbox(slide, 6.10, 6.21, 3.22, 0.34, [
        ("低频互补加权 (1−α)解码 + α编码 + β·编码高频", 6.2, True, C_NAVY),
        ("1× 全分辨率仅传高频细节，彻底阻断浅层原雾直通", 6.1, False, C_GREEN_DARK),
    ], align=PP_ALIGN.CENTER)

    # === (f) C2-BASR + Gain-Gated Dense Refine (015e CORE HERO) ===
    add_module_card(
        slide, 9.52, 4.62, 3.56, 1.98,
        "(f) 平滑增益重建与浓雾精修头", "015e 升级",
        bg=C_CORAL_SOFT, border=C_CORAL_DARK, header_bg=C_CORAL_DARK, badge_w=0.82
    )
    # Left inputs d1, I -> 3x3 & Scene MLP
    add_pill(slide, 9.60, 5.02, 0.94, 0.30, "特征→(增益,偏移)",
             fill=C_BLUE_MID, border=C_BLUE_DARK, size=5.9)
    add_pill(slide, 9.60, 5.44, 0.94, 0.36, "全局对比度感知\n自适应轻/浓雾",
             fill=C_WHITE, border=C_CORAL_DARK, text_color=C_CORAL_DARK, size=5.8)
    add_line(slide, 10.07, 5.44, 10.07, 5.32, color=C_CORAL_DARK, width_pt=0.9, arrow=True)
    add_line(slide, 10.54, 5.17, 10.68, 5.17, color=C_SLATE_DARK, width_pt=0.9, arrow=True)

    # Mini native C^2 zero-curvature tanh curve plot!
    add_mini_c2_curve(slide, 10.68, 4.98, 1.22, 0.84)

    # Right: Affine -> Gain-Gated Dense Refine (015e)
    add_line(slide, 11.90, 5.36, 12.01, 5.36, color=C_SLATE_DARK, width_pt=0.9, arrow=True)
    aff = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 12.01, 5.00, 0.98, 0.38,
                    fill=C_WHITE, line_color=C_CORAL_DARK, line_pt=1.0, adj=0.22)
    set_text(aff, [("初重建=G×I+B", 6.2, True, C_NAVY)])
    add_line(slide, 12.50, 5.38, 12.50, 5.50, color=C_CORAL_DARK, width_pt=0.95, arrow=True)
    ref = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 12.01, 5.50, 0.98, 0.44,
                    fill=C_CORAL, line_color=C_CORAL_DARK, line_pt=1.0, adj=0.22)
    set_text(ref, [("浓雾残差精修", 6.4, True, C_WHITE), ("高增益自动开启", 5.8, False, C_CORAL_SOFT)])

    add_textbox(slide, 9.60, 5.96, 3.40, 0.56, [
        ("① 轻雾区平滑线性起步，杜绝过曝与色彩漂移", 6.3, False, C_NAVY),
        ("② 增益上限放宽至 6.0，高增益浓雾区自动开启精修抑噪", 6.3, True, C_CORAL_DARK),
    ], align=PP_ALIGN.LEFT)

    # ---------------- BOTTOM UNIFIED LEGEND BAR (x = 6.02..13.08, y = 6.72..7.18) ----------------
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 6.02, 6.72, 7.06, 0.46,
              fill=C_SLATE_SOFT, line_color=C_SLATE_MID, line_pt=0.8, dashed=True, adj=0.22)
    legend_items = [
        (6.12, C_BLUE_MID, C_BLUE_DARK, "多方向重参数卷积"),
        (7.52, C_OCEAN_MID, C_OCEAN_DARK, "空频多尺度瓶颈"),
        (8.92, C_GREEN_MID, C_GREEN_DARK, "高低频分离跳连"),
        (10.32, C_CORAL_MID, C_CORAL_DARK, "平滑增益重建+精修"),
    ]
    for lx, lf, lb, ltxt in legend_items:
        add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, lx, 6.84, 0.20, 0.20,
                  fill=lf, line_color=lb, line_pt=0.9, adj=0.25)
        add_textbox(slide, lx + 0.23, 6.82, 1.15, 0.24, [(ltxt, 6.3, True, C_NAVY)], align=PP_ALIGN.LEFT)
    add_lora_dot(slide, 11.86, 6.94, "L", r=0.085)
    add_textbox(slide, 11.98, 6.82, 1.04, 0.24, [("低频微调挂载位", 6.3, True, C_CORAL_DARK)], align=PP_ALIGN.LEFT)


# ---------------------------------------------------------------------------
# SLIDE 2: ASF-Net (015e) Horizontal Ribbon + 2x2 Detailed Cards (Upgraded arch_v5)
# ---------------------------------------------------------------------------
def build_slide2_ribbon(prs, blank_layout):
    slide = prs.slides.add_slide(blank_layout)
    add_slide_header(
        slide,
        "空频双域去雾网络 ASF-Net（015e）端到端流程与核心模块设计",
        "三尺度无归一化编解码主干 · 兼顾全尺度特征流与模块直观机制 · 推理合并参数 4.65M（−41.9%）",
        tag_text="015e 主干 · 横向视图",
    )

    hazy_img = os.path.join(ASSETS_DIR, "02585.jpg")
    clear_img = os.path.join(ASSETS_DIR, "02585_015e_MaritimeSFNetV2_OWHscreened_100k_B16G2_official.png")

    # ---------------- TOP HALF: Horizontal End-to-End Ribbon (y = 0.78..3.48) ----------------
    # Input & Output real maritime images (sub_inside=True avoids bottom MIMO line collision!)
    add_photo_card(
        slide, hazy_img, 0.30, 1.54, 1.62, 1.18,
        title="浓雾输入 I", subtitle="Dense_02585 (10.21 dB)",
        border_color=C_SLATE, badge_fill=C_SLATE, sub_inside=True
    )
    add_photo_card(
        slide, clear_img, 11.40, 1.54, 1.62, 1.18,
        title="去雾输出 Ĵ", subtitle="015e: 31.73 dB / 0.966",
        border_color=C_BLUE_DARK, badge_fill=C_NAVY, sub_inside=True
    )

    # Overhead Raw Radiance Skip I
    add_poly_arrow(
        slide, [(1.11, 1.30), (1.11, 0.85), (10.74, 0.85), (10.74, 1.56)],
        color=C_CORAL_DARK, width_pt=1.3, dashed=True, arrow=True
    )
    add_pill(slide, 5.05, 0.75, 2.95, 0.21, "原图直连通道 I → 参与对比度重建",
             fill=C_CORAL_SOFT, border=C_CORAL, text_color=C_CORAL_DARK, size=7.1)

    # Skip F1 (1x HP only) and Skip F2 (1/2 convex) arcs with clean white pill labels (zero line overlap!)
    add_poly_arrow(
        slide, [(2.76, 1.56), (2.76, 1.09), (9.46, 1.09), (9.46, 1.56)],
        color=C_GREEN_DARK, width_pt=1.1, dashed=True, arrow=True
    )
    add_pill(slide, 4.92, 0.99, 3.20, 0.19, "浅层跳连 F₁（1× 全分辨率仅传高频细节 · 阻断浅层原雾）",
             fill=C_WHITE, border=C_GREEN_MID, text_color=C_GREEN_DARK, size=6.5, bold=True, line_pt=0.6)

    add_poly_arrow(
        slide, [(3.78, 1.56), (3.78, 1.31), (7.94, 1.31), (7.94, 1.56)],
        color=C_GREEN, width_pt=1.05, dashed=True, arrow=True
    )
    add_pill(slide, 5.26, 1.22, 2.52, 0.18, "中层跳连 F₂（1/2 尺度高低频自适应融合）",
             fill=C_WHITE, border=C_GREEN_MID, text_color=C_GREEN_DARK, size=6.4, bold=False, line_pt=0.6)

    # Three nested stage group containers
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 2.36, 1.46, 1.76, 1.38,
              fill=C_BLUE_PALE, line_color=C_BLUE_DARK, line_pt=0.95, dashed=True, adj=0.08)
    add_textbox(slide, 2.36, 2.86, 1.38, 0.22,
                [("编码器 (1×→1/2)", 7.2, True, C_NAVY)], align=PP_ALIGN.LEFT)

    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 4.58, 1.46, 2.74, 1.38,
              fill=C_OCEAN_SOFT, line_color=C_OCEAN_DARK, line_pt=1.05, dashed=True, adj=0.06)
    add_textbox(slide, 4.58, 2.86, 2.74, 0.22,
                [("1/4 空频多尺度瓶颈层 (H/4×W/4×144)", 7.1, True, C_OCEAN_DARK)], align=PP_ALIGN.CENTER)

    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 7.72, 1.46, 2.66, 1.38,
              fill=C_GREEN_SOFT, line_color=C_GREEN_DARK, line_pt=0.95, dashed=True, adj=0.06)
    add_textbox(slide, 7.72, 2.86, 2.66, 0.22,
                [("解码器 (1/2 → 1×)", 7.3, True, C_GREEN_DARK)], align=PP_ALIGN.CENTER)

    # Ribbon vertical pillars + tapered Down/Up trapezoids
    add_line(slide, 1.95, 2.12, 2.07, 2.12, color=C_SLATE_DARK, width_pt=1.2, arrow=True)
    # Stem
    st = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 2.08, 1.66, 0.24, 0.92,
                   fill=C_NAVY, line_color=None, adj=0.35)
    set_text(st, [("3×3", 6.0, True, C_WHITE), ("浅层", 5.8, True, C_WHITE)], margin=(0.0, 0.0, 0.0, 0.0))

    # Enc1
    e1 = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 2.46, 1.58, 0.58, 1.12,
                   fill=C_BLUE_MID, line_color=C_BLUE_DARK, line_pt=1.1, adj=0.18)
    set_text(e1, [("多方向", 5.8, True, C_NAVY), ("重参卷积", 5.8, True, C_NAVY), ("×3", 6.4, True, C_BLUE_DARK), ("C=36", 5.7, False, C_SLATE)], margin=(0.01, 0.01, 0.02, 0.02))
    # Down1 trapezoid
    add_trapezoid_sampler(slide, 3.08, 1.88, 0.34, 0.48, "↓2", is_up=False, size=6.8, horizontal=True)
    # Enc2
    e2 = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 3.48, 1.66, 0.58, 0.96,
                   fill=C_BLUE_MID, line_color=C_BLUE_DARK, line_pt=1.1, adj=0.18)
    set_text(e2, [("多方向", 5.8, True, C_NAVY), ("重参卷积", 5.8, True, C_NAVY), ("×3", 6.4, True, C_BLUE_DARK), ("C=72", 5.7, False, C_SLATE)], margin=(0.01, 0.01, 0.02, 0.02))
    # Down2 trapezoid
    add_trapezoid_sampler(slide, 4.18, 1.92, 0.34, 0.42, "↓2", is_up=False, size=6.8, horizontal=True)

    # Bottleneck pillars (6 compact vertical pills)
    bn_pills = [
        (4.66, 0.34, [("混合", 5.9, True, C_NAVY), ("注意", 5.9, True, C_NAVY), ("×2", 5.9, True, C_BLUE_DARK)], C_BLUE_MID, C_BLUE_DARK, False),
        (5.06, 0.48, [("空频", 6.0, True, C_NAVY), ("瓶颈", 6.0, True, C_NAVY), ("模块", 6.0, True, C_NAVY)], C_OCEAN_MID, C_OCEAN_DARK, True),
        (5.60, 0.34, [("混合", 5.9, True, C_NAVY), ("注意", 5.9, True, C_NAVY), ("×3", 5.9, True, C_BLUE_DARK)], C_BLUE_MID, C_BLUE_DARK, False),
        (6.00, 0.48, [("空频", 6.0, True, C_NAVY), ("瓶颈", 6.0, True, C_NAVY), ("模块", 6.0, True, C_NAVY)], C_OCEAN_MID, C_OCEAN_DARK, True),
        (6.54, 0.34, [("混合", 5.9, True, C_NAVY), ("注意", 5.9, True, C_NAVY), ("×3", 5.9, True, C_BLUE_DARK)], C_BLUE_MID, C_BLUE_DARK, False),
        (6.94, 0.36, [("高低频", 5.6, True, C_GREEN_DARK), ("跳连 3", 5.7, True, C_NAVY)], C_GREEN_MID, C_GREEN_DARK, True),
    ]
    for px, pw, plines, pf, pb, has_l in bn_pills:
        sh = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, px, 1.68, pw, 0.92,
                       fill=pf, line_color=pb, line_pt=1.05, adj=0.22)
        set_text(sh, plines, margin=(0.01, 0.01, 0.01, 0.01))
        if has_l:
            add_lora_dot(slide, px + pw - 0.02, 1.69, "L", r=0.075)

    # Up2 trapezoid
    add_trapezoid_sampler(slide, 7.36, 1.92, 0.32, 0.42, "↑2", is_up=True, size=6.8, horizontal=True)

    # Decoder pillars
    dec_pills = [
        (7.76, 0.40, [("高低频", 5.7, True, C_GREEN_DARK), ("跳连 2", 5.8, True, C_NAVY)], C_GREEN_MID, C_GREEN_DARK, True),
        (8.22, 0.44, [("多方向", 5.7, True, C_NAVY), ("重参 ×3", 5.7, True, C_BLUE_DARK)], C_BLUE_MID, C_BLUE_DARK, False),
        (8.72, 0.36, [("条形", 5.9, True, C_NAVY), ("大核", 5.9, True, C_NAVY), ("卷积", 5.9, True, C_NAVY)], C_OCEAN_MID, C_OCEAN_DARK, False),
    ]
    for px, pw, plines, pf, pb, has_l in dec_pills:
        sh = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, px, 1.66, pw, 0.96,
                       fill=pf, line_color=pb, line_pt=1.05, adj=0.22)
        set_text(sh, plines, margin=(0.01, 0.01, 0.01, 0.01))
        if has_l:
            add_lora_dot(slide, px + pw - 0.02, 1.67, "L", r=0.075)

    add_trapezoid_sampler(slide, 9.14, 1.88, 0.28, 0.48, "↑2", is_up=True, size=6.5, horizontal=True)

    sh_f1 = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 9.46, 1.58, 0.40, 1.12,
                      fill=C_GREEN_MID, line_color=C_GREEN_DARK, line_pt=1.05, adj=0.22)
    set_text(sh_f1, [("高低频", 5.6, True, C_GREEN_DARK), ("跳连 1", 5.7, True, C_NAVY), ("(高频)", 5.4, False, C_GREEN_DARK)], margin=(0.01, 0.01, 0.01, 0.01))
    sh_d1 = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 9.91, 1.58, 0.44, 1.12,
                      fill=C_BLUE_MID, line_color=C_BLUE_DARK, line_pt=1.05, adj=0.20)
    set_text(sh_d1, [("多方向", 5.7, True, C_NAVY), ("重参 ×3", 5.7, True, C_BLUE_DARK)], margin=(0.01, 0.01, 0.01, 0.01))

    # Smooth Gain Recon + Refine capsule
    sh_head = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 10.48, 1.56, 0.74, 1.16,
                        fill=C_CORAL_MID, line_color=C_CORAL_DARK, line_pt=1.25, adj=0.22)
    set_text(sh_head, [("平滑增益", 6.2, True, C_CORAL_DARK), ("重建+精修", 6.1, True, C_NAVY), ("上限 6.0", 5.8, False, C_SLATE_DARK)], margin=(0.01, 0.01, 0.02, 0.02))
    add_line(slide, 10.34, 2.12, 10.48, 2.12, color=C_SLATE_DARK, width_pt=1.2, arrow=True)
    add_line(slide, 11.22, 2.12, 11.37, 2.12, color=C_SLATE_DARK, width_pt=1.25, arrow=True)

    # Bottom MIMO rail
    add_poly_arrow(slide, [(1.11, 2.76), (1.11, 3.24), (4.42, 3.24), (4.42, 2.38)],
                   color=C_SLATE, width_pt=1.05, dashed=True, arrow=True)
    add_line(slide, 3.82, 3.24, 3.82, 2.66, color=C_SLATE, width_pt=1.05, dashed=True, arrow=True)
    add_pill(slide, 1.48, 3.13, 2.20, 0.22, "多尺度原图注入 (1/2、1/4 缩放融合)",
             fill=C_SLATE_SOFT, border=C_SLATE, text_color=C_SLATE_DARK, size=6.6)

    # Key efficiency summary pills on bottom right of top ribbon
    add_pill(slide, 7.72, 3.12, 1.65, 0.24, "合并参数 4.65M (−41.9%)",
             fill=C_NAVY, text_color=C_WHITE, size=6.9)
    add_pill(slide, 9.46, 3.12, 1.72, 0.24, "实时推理 >60 FPS (4090)",
             fill=C_BLUE_DARK, text_color=C_WHITE, size=6.9)

    # ---------------- BOTTOM HALF: 2x2 Detailed Explanatory Module Cards (y = 3.52..7.22) ----------------

    # Card (b) Top-Left: Multi-direction RepConv & Hybrid Attention
    add_module_card(
        slide, 0.28, 3.52, 6.30, 1.76,
        "(b) 多方向重参数卷积 & 混合注意力残差块", "中频轮廓 +60.9% · 推理零额外开销",
        bg=C_BLUE_PALE, border=C_BLUE_DARK, header_bg=C_BLUE_DARK, badge_w=2.15
    )
    # Left half: Rep5-CD visual flow with crisp bracket lines
    b5 = [("3×3 标准卷积", C_NAVY_SOFT), ("1×1 逐点卷积", C_SLATE_SOFT), ("1×3 水平差分", C_BLUE_MID),
          ("3×1 垂直差分", C_OCEAN_MID), ("3×3 中心差分", C_GREEN_MID)]
    add_line(slide, 1.66, 4.02, 1.66, 4.98, color=C_SLATE_DARK, width_pt=0.9)
    for i, (t, f) in enumerate(b5):
        by = 3.92 + i * 0.24
        add_pill(slide, 0.42, by, 1.14, 0.20, t, fill=f, border=C_BLUE_DARK, size=6.4, line_pt=0.7)
        add_line(slide, 1.56, by + 0.10, 1.66, by + 0.10, color=C_SLATE_DARK, width_pt=0.85)
    add_line(slide, 1.66, 4.50, 1.75, 4.50, color=C_SLATE_DARK, width_pt=0.95)
    add_shape(slide, MSO_SHAPE.CHEVRON, 1.76, 4.34, 0.44, 0.32, fill=C_NAVY)
    set_text(slide.shapes[-1], [("合并", 5.8, True, C_WHITE)], margin=(0.0, 0.0, 0.0, 0.0))
    add_stacked_tensor_block(
        slide, 2.26, 4.18, 0.96, 0.72,
        [("单层 3×3", 7.8, True, C_WHITE), ("等价标准卷积", 6.3, False, C_BLUE_SOFT), ("无损合并零开销", 6.0, True, C_CORAL_MID)],
        fill=C_BLUE_DARK, border=C_NAVY, back_fill=C_BLUE_MID, layers=1, offset=0.035
    )
    add_line(slide, 3.36, 3.92, 3.36, 5.16, color=C_BLUE_MID, width_pt=0.85, dashed=True)
    # Right half: Hybrid Attention flow + explanation
    add_pill(slide, 3.46, 4.02, 1.00, 0.28, "通道注意力 (池化)", fill=C_BLUE_MID, border=C_BLUE_DARK, size=6.1)
    add_pill(slide, 3.46, 4.44, 1.00, 0.28, "空间注意力 (7×7)", fill=C_OCEAN_MID, border=C_OCEAN_DARK, size=6.1)
    add_line(slide, 4.46, 4.16, 4.58, 4.36, color=C_SLATE_DARK, width_pt=0.9)
    add_line(slide, 4.46, 4.58, 4.58, 4.36, color=C_SLATE_DARK, width_pt=0.9)
    add_hex_node(slide, 4.58, 4.12, 1.02, 0.48, [("像素注意力", 6.6, True, C_NAVY), ("分组 7×7 深度卷积", 5.8, True, C_OCEAN_DARK)],
                 fill=C_OCEAN_SOFT, border=C_OCEAN_DARK, adj=0.16)
    add_line(slide, 5.60, 4.36, 5.70, 4.36, color=C_SLATE_DARK, width_pt=0.9, arrow=True)
    add_pill(slide, 5.71, 4.18, 0.74, 0.36, "0~2 门控\n× 残差", fill=C_GREEN_MID, border=C_GREEN_DARK,
             text_color=C_GREEN_DARK, size=6.2)
    add_textbox(slide, 3.46, 4.82, 3.00, 0.38, [
        ("全程不做归一化，完整保留画面整体雾浓度；零初始化起步", 6.5, False, C_SLATE_DARK),
        ("多方向差分专攻船体中频轮廓与水岸边界，推理无损合并", 6.5, True, C_BLUE_DARK),
    ], align=PP_ALIGN.LEFT)

    # Card (c) Top-Right: Spatial-Frequency Bottleneck
    add_module_card(
        slide, 6.72, 3.52, 6.34, 1.76,
        "(c) 空频多尺度瓶颈模块：频域滤波 + 十字大核 + 全图行列感知", "015e 核心升级",
        bg=C_OCEAN_SOFT, border=C_OCEAN_DARK, header_bg=C_OCEAN_DARK, badge_w=1.18
    )
    # 3 crisp visual tiles inside (c)
    t_specs = [
        (6.86, 1.92, "① 傅里叶低频滤波", C_WHITE, C_OCEAN_DARK),
        (8.90, 1.96, "② 十字条形大核卷积", C_WHITE, C_BLUE_DARK),
        (10.98, 1.96, "③ 全图行列感知 (015e)", C_CORAL_SOFT, C_CORAL_DARK),
    ]
    for tx, tw, ttitle, tbg, tbdr in t_specs:
        add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, tx, 3.92, tw, 1.24,
                  fill=tbg, line_color=tbdr, line_pt=0.95, adj=0.10)
        add_textbox(slide, tx + 0.05, 3.95, tw - 0.10, 0.22, [(ttitle, 7.1, True, tbdr)], align=PP_ALIGN.CENTER)

    # Inside tile 1 (Fourier Low-pass)
    add_mini_fft_icon(slide, 6.96, 4.24, size=0.40)
    add_mini_grid_icon(slide, 7.42, 4.27, size=0.34, cells=3)
    add_textbox(slide, 7.82, 4.22, 0.90, 0.44, [("傅里叶低通", 6.1, True, C_NAVY), ("8²+16² 调权", 6.1, True, C_NAVY)], align=PP_ALIGN.LEFT)
    add_textbox(slide, 6.88, 4.72, 1.88, 0.38, [("精准覆盖 86% 平滑雾幕", 6.0, False, C_TEXT_MUTED), ("自适应校准雾度与色调", 6.0, False, C_TEXT_MUTED)], align=PP_ALIGN.CENTER)

    # Inside tile 2 (Cross Strip Large Kernel)
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 9.00, 4.25, 0.60, 0.11, fill=C_OCEAN_DARK, adj=0.45)
    add_textbox(slide, 9.66, 4.20, 1.12, 0.20, [("1×31 水平海天线", 6.2, True, C_NAVY)], align=PP_ALIGN.LEFT)
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 9.25, 4.42, 0.10, 0.32, fill=C_BLUE_DARK, adj=0.45)
    add_textbox(slide, 9.66, 4.46, 1.12, 0.20, [("31×1 纵向雾梯度", 6.2, True, C_NAVY)], align=PP_ALIGN.LEFT)
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 9.18, 4.80, 0.22, 0.22, fill=C_OCEAN, adj=0.15)
    add_textbox(slide, 9.66, 4.79, 1.12, 0.26, [("15×15 团雾 + 3×3 边", 6.0, False, C_TEXT_MUTED)], align=PP_ALIGN.LEFT)

    # Inside tile 3 (Row-Col Global Perception 015e)
    add_pill(slide, 11.06, 4.22, 1.80, 0.26, "按行全局聚合 (天空→海面渐变)", fill=C_WHITE, border=C_CORAL, text_color=C_NAVY, size=6.1)
    add_pill(slide, 11.06, 4.53, 1.80, 0.26, "按列全局聚合 (横向雾团分布)", fill=C_WHITE, border=C_CORAL, text_color=C_NAVY, size=6.1)
    add_textbox(slide, 11.02, 4.83, 1.88, 0.28, [("100% 全图视野 · 避免自注意暗斑", 6.2, True, C_CORAL_DARK)], align=PP_ALIGN.CENTER)

    # Card (d) Bottom-Left: High-Low Frequency Split Skip
    add_module_card(
        slide, 0.28, 5.42, 6.30, 1.76,
        "(d) 高低频分离跳连模块：分频门控与浅层雾隔离", "浓雾阻低频 · 轻雾保色调",
        bg=C_GREEN_SOFT, border=C_GREEN_DARK, header_bg=C_GREEN_DARK
    )
    add_pill(slide, 0.42, 5.88, 0.78, 0.30, "编码特征", fill=C_BLUE_MID, border=C_BLUE_DARK, size=7.1)
    add_pill(slide, 0.42, 6.50, 0.78, 0.30, "解码特征", fill=C_GREEN_MID, border=C_GREEN_DARK, size=7.1)
    add_line(slide, 1.20, 6.03, 1.38, 6.03, color=C_SLATE_DARK, width_pt=1.0, arrow=True)
    add_hex_node(slide, 1.38, 5.84, 0.90, 0.38, [("高低频分离", 6.5, True, C_NAVY)],
                 fill=C_WHITE, border=C_GREEN_DARK, adj=0.20)
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 2.46, 5.86, 1.56, 0.56,
              fill=C_WHITE, line_color=C_GREEN_DARK, line_pt=1.05, adj=0.18)
    set_text(slide.shapes[-1], [("局部卷积 + 全局场景", 6.5, True, C_GREEN_DARK), ("自适应门控 → 权重 (α, β)", 6.4, True, C_NAVY)])
    add_lora_dot(slide, 3.99, 5.88, "L", r=0.08)
    add_line(slide, 2.28, 6.03, 2.46, 6.03, color=C_SLATE_DARK, width_pt=1.0, arrow=True)
    add_poly_arrow(slide, [(1.20, 6.65), (3.24, 6.65), (3.24, 6.42)], color=C_SLATE_DARK, width_pt=0.95, arrow=True)

    # Formula + physical rationale box on right
    fbox = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 4.18, 5.82, 2.28, 1.20,
                     fill=C_WHITE, line_color=C_GREEN_DARK, line_pt=1.0, adj=0.10)
    set_text(fbox, [
        ("低频互补融合 + 高频细节注入", 7.0, True, C_GREEN_DARK),
        ("输出 = 1×1卷积(解码 + α·低频差 + β·高频)", 6.1, True, C_NAVY),
        ("• 浓雾区 α→0：阻断浅层未去雾低频污染", 6.2, False, C_SLATE_DARK),
        ("• 1× 全分辨率仅传高频：只补充船体锐利边缘", 6.2, False, C_SLATE_DARK),
    ], align=PP_ALIGN.LEFT, margin=(0.07, 0.04, 0.04, 0.04))
    add_line(slide, 4.02, 6.14, 4.18, 6.14, color=C_GREEN_DARK, width_pt=1.1, arrow=True)

    # Card (e) Bottom-Right: Smooth Gain Recon + Refine (015e)
    add_module_card(
        slide, 6.72, 5.42, 6.34, 1.76,
        "(e) 平滑增益重建与浓雾精修头", "轻雾零过曝 · 浓雾自动精修",
        bg=C_CORAL_SOFT, border=C_CORAL_DARK, header_bg=C_CORAL_DARK, badge_w=1.88
    )
    add_mini_c2_curve(slide, 6.88, 5.82, 1.66, 1.20)
    # Middle pipeline: Global contrast perception -> J_aff -> Gain-Gated Refine
    sc_m = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 8.70, 5.82, 1.98, 0.54,
                     fill=C_WHITE, line_color=C_CORAL_DARK, line_pt=1.0, adj=0.16)
    set_text(sc_m, [
        ("对比度初重建 = 增益 G × 原图 I + B", 6.5, True, C_NAVY),
        ("全局明暗对比度自适应区分轻/浓雾", 6.1, False, C_TEXT_MUTED),
    ])
    add_line(slide, 8.54, 6.09, 8.70, 6.09, color=C_CORAL_DARK, width_pt=1.0, arrow=True)
    add_line(slide, 9.69, 6.36, 9.69, 6.50, color=C_CORAL_DARK, width_pt=1.1, arrow=True)
    rf_m = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 8.70, 6.50, 1.98, 0.54,
                     fill=C_CORAL, line_color=C_CORAL_DARK, line_pt=1.0, adj=0.16)
    set_text(rf_m, [
        ("015e 浓雾残差精修头", 7.1, True, C_WHITE),
        ("高增益区自动开启，抑制色阶断层与雾噪", 6.0, False, C_CORAL_SOFT),
    ])

    # Right summary callout
    note_e = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 10.82, 5.82, 2.12, 1.22,
                       fill=C_WHITE, line_color=C_CORAL, line_pt=0.95, adj=0.10)
    set_text(note_e, [
        ("三大直观优势", 7.2, True, C_CORAL_DARK),
        ("① 轻雾区平滑线性起步\n    杜绝过曝偏色与色彩漂移", 6.0, False, C_NAVY),
        ("② 增益上限放宽至 6.0\n    覆盖极浓雾并自动精修去噪", 6.0, False, C_NAVY),
        ("③ 零初始化恒等起点\n    清晰天空与海面完全保真", 6.0, False, C_NAVY),
    ], align=PP_ALIGN.LEFT, margin=(0.07, 0.04, 0.03, 0.03))


# ---------------------------------------------------------------------------
# SLIDE 3: PV-LoRA (017n / 017o) Real-Maritime LoRA Adaptation Framework
# ---------------------------------------------------------------------------
def build_slide3_lora(prs, blank_layout):
    slide = prs.slides.add_slide(blank_layout)
    add_slide_header(
        slide,
        "低频残雾微调框架 PV-LoRA（017n / 017o）：面向真实海雾的跨域适配",
        "冻结 4.65M 去雾主干仅训 9.34 万参数（1.97%）· 根治高频颗粒噪点 · 兼顾双域均衡与强去雾双档切换",
        tag_text="017n/o · 微调重点",
    )

    real_hz = os.path.join(ASSETS_DIR, "243.jpeg")
    real_base = os.path.join(ASSETS_DIR, "243_015e.png")
    real_17n = os.path.join(ASSETS_DIR, "243_017n.png")
    real_17o = os.path.join(ASSETS_DIR, "243_017o.png")

    # ---------------- LEFT: Real Sea-Fog Input ----------------
    add_photo_card(
        slide, real_hz, 0.30, 1.30, 1.98, 1.48,
        title="真实海雾输入 I_real", subtitle="OWH real-test #243\n通道离散大 · 偏蓝大气光",
        border_color=C_SLATE, badge_fill=C_SLATE
    )
    pain = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 0.30, 3.26, 1.98, 1.08,
                     fill=C_SLATE_SOFT, line_color=C_SLATE_MID, line_pt=0.95, adj=0.10)
    set_text(pain, [
        ("真实海雾适配核心痛点", 7.2, True, C_NAVY),
        ("• 合成主干直接迁移仍留远景残雾", 6.3, False, C_SLATE_DARK),
        ("• 传统无监督微调诱发满屏颗粒噪点", 6.3, False, C_CORAL_DARK),
        ("• 需冻结高频细节，仅对低频雾校准", 6.3, True, C_BLUE_DARK),
    ], align=PP_ALIGN.LEFT, margin=(0.07, 0.05, 0.05, 0.04))

    # ---------------- MIDDLE-LEFT: Frozen Folded Backbone + Selective Low-Freq LoRA ----------------
    bb = add_module_card(
        slide, 2.52, 0.84, 4.54, 3.54,
        "冻结主干 ASF-Net（015e · 4.65M 全冻结）", "一键开关 · 零额外显存",
        bg=C_SLATE_SOFT, border=C_SLATE, header_bg=C_NAVY, dashed=False
    )
    add_line(slide, 2.31, 2.12, 2.52, 2.12, color=C_SLATE_DARK, width_pt=1.3, arrow=True)

    # Upper sub-panel: STRICTLY FROZEN High-Freq / Pixel Paths
    frz = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 2.66, 1.24, 4.26, 1.26,
                    fill=C_WHITE, line_color=C_SLATE_MID, line_pt=1.0, dashed=True, adj=0.08)
    add_lock_icon(slide, 2.86, 1.44, s=0.18, color=C_SLATE)
    add_textbox(slide, 3.00, 1.31, 3.84, 0.24,
                [("严格冻结高频与像素重建路径（零梯度更新 · 阻断颗粒噪点放大）", 7.1, True, C_SLATE_DARK)],
                align=PP_ALIGN.LEFT)
    frz_mods = [
        [("浅层编码", 6.1, True, C_SLATE_DARK), ("局部纹理", 6.0, False, C_SLATE_DARK)],
        [("高频跳连 1", 6.1, True, C_SLATE_DARK), ("(1× 细节)", 5.9, False, C_SLATE_DARK)],
        [("浅层解码", 6.1, True, C_SLATE_DARK), ("边缘重建", 6.0, False, C_SLATE_DARK)],
        [("平滑增益", 6.1, True, C_SLATE_DARK), ("重建头", 6.0, False, C_SLATE_DARK)],
        [("浓雾残差", 6.1, True, C_SLATE_DARK), ("精修头", 6.0, False, C_SLATE_DARK)],
    ]
    for i, m in enumerate(frz_mods):
        sh = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 2.74 + i * 0.82, 1.62, 0.76, 0.56,
                       fill=C_SLATE_LIGHT, line_color=C_SLATE_MID, line_pt=0.9, adj=0.16)
        set_text(sh, m, margin=(0.01, 0.01, 0.01, 0.01))
    add_textbox(slide, 2.74, 2.22, 4.10, 0.22,
                [("根因修复：冻结 6 通道输出头与 1× 高频跳连，杜绝早期微调引发的高频噪点放大", 6.2, False, C_TEXT_MUTED)],
                align=PP_ALIGN.CENTER)

    # Lower sub-panel: ACTIVE Low-Frequency Physics LoRA Interfaces
    act = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 2.66, 2.62, 4.26, 1.62,
                    fill=C_OCEAN_SOFT, line_color=C_OCEAN_DARK, line_pt=1.15, adj=0.08)
    add_textbox(slide, 2.76, 2.68, 4.06, 0.24,
                [("低频模块注入零初始化卷积低秩微调层（推理期可无损合并，零额外耗时）", 7.0, True, C_OCEAN_DARK)],
                align=PP_ALIGN.LEFT)

    lora_groups = [
        ("傅里叶低频滤波", [("校准偏蓝大气光", 5.9, False, C_SLATE_DARK), ("与全局低频雾幕", 5.9, False, C_SLATE_DARK)], C_OCEAN_MID, C_OCEAN_DARK),
        ("十字条形大核", [("适配真实非均匀", 5.9, False, C_SLATE_DARK), ("雾团与纵深梯度", 5.9, False, C_SLATE_DARK)], C_BLUE_MID, C_BLUE_DARK),
        ("中深层跳连 2 / 3", [("调节真实多通道", 5.9, False, C_SLATE_DARK), ("色差与低频融合", 5.9, False, C_SLATE_DARK)], C_GREEN_MID, C_GREEN_DARK),
    ]
    for i, (gt, gd_lines, gf, gb) in enumerate(lora_groups):
        gx = 2.76 + i * 1.38
        sh = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, gx, 2.98, 1.28, 0.74,
                       fill=gf, line_color=gb, line_pt=1.05, adj=0.14)
        set_text(sh, [(gt, 6.7, True, C_NAVY)] + gd_lines)
        # Attach mini Coral LoRA A/B chip at bottom
        chip = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, gx + 0.08, 3.76, 1.12, 0.34,
                         fill=C_CORAL_SOFT, line_color=C_CORAL_DARK, line_pt=1.0, adj=0.32)
        set_text(chip, [("低秩微调: 降维→升维 (零起)", 5.8, True, C_CORAL_DARK)])

    # ---------------- MIDDLE-RIGHT: Low-Freq Residual Veil Calibrator ----------------
    add_line(slide, 7.06, 2.58, 7.28, 2.58, color=C_CORAL_DARK, width_pt=1.35, arrow=True)
    add_textbox(slide, 7.04, 2.34, 0.26, 0.20, [("z", 8.0, True, C_NAVY)], align=PP_ALIGN.CENTER)

    rvc = add_module_card(
        slide, 7.30, 0.84, 3.04, 3.54,
        "低频残雾校准头 (轻量平滑消除)", "9.34万 (1.97%)",
        bg=C_CORAL_SOFT, border=C_CORAL_DARK, header_bg=C_CORAL_DARK, dashed=False,
        hdr_w=1.88, badge_w=0.90
    )
    # Coarse grid icon + inputs
    add_mini_grid_icon(slide, 7.46, 1.30, size=0.42, cells=3, fill=C_WHITE, stroke=C_CORAL_DARK)
    add_textbox(slide, 7.94, 1.26, 2.30, 0.50, [
        ("双尺度粗网格平滑校准场 (8×8 + 16×16)", 7.0, True, C_NAVY),
        ("输出单通道平滑强度 α(x) ∈ [−0.08, 0.75]", 6.2, False, C_SLATE_DARK),
    ], align=PP_ALIGN.LEFT)

    # Physical Koschmieder residual equation banner
    eq = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 7.44, 1.88, 2.76, 0.68,
                   fill=C_WHITE, line_color=C_CORAL_DARK, line_pt=1.2, adj=0.14)
    set_text(eq, [
        ("暗部保护 · 无偏色残余白雾消除公式", 6.8, True, C_CORAL_DARK),
        ("y(x) = z(x) + α(x) · [z/(z+0.08)] · (z(x) − A(x))", 7.2, True, C_NAVY),
        ("背景亮雾 A(x)：8×8 平滑亮通道上包络（消色差混合）", 5.9, False, C_TEXT_MUTED),
    ])

    # Three structural guarantee pills
    guarantees = [
        ("① 零颗粒噪点：≤16×16 粗网格平滑插值，物理隔绝高频噪点", C_GREEN_SOFT, C_GREEN_DARK),
        ("② 天空零压暗：亮天空 z≈A 自动趋近零扰动，保持自然透亮", C_OCEAN_SOFT, C_OCEAN_DARK),
        ("③ 零蓝青偏色：RGB 共享单标量强度，第 0 步精确恒等", C_BLUE_SOFT, C_BLUE_DARK),
    ]
    for i, (gt, gf, gb) in enumerate(guarantees):
        gsh = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 7.44, 2.68 + i * 0.44, 2.76, 0.36,
                        fill=gf, line_color=gb, line_pt=0.9, adj=0.28)
        set_text(gsh, [(gt, 6.2, True, C_NAVY)], align=PP_ALIGN.LEFT, margin=(0.08, 0.04, 0.0, 0.0))

    add_pill(slide, 7.58, 4.02, 2.48, 0.28, "即插即用轻量化：单权重 < 0.4 MB · 93,409 参数",
             fill=C_NAVY, text_color=C_WHITE, size=6.6)

    # ---------------- RIGHT: Dual-Mode Pareto Output Showcase ----------------
    add_line(slide, 10.34, 2.58, 10.58, 2.58, color=C_NAVY, width_pt=1.35, arrow=True)
    out_card = add_module_card(
        slide, 10.60, 0.84, 2.48, 3.54,
        "双档效果实测", "500图终评",
        bg=C_BLUE_PALE, border=C_BLUE_DARK, header_bg=C_BLUE_DARK, dashed=False,
        hdr_w=1.38, badge_w=0.80
    )
    tri_specs = [
        (real_base, "015e 冻结基座（未微调）", "FADE 2.52 | 合成 29.70 dB", C_SLATE),
        (real_17n, "017n 双域均衡档", "FADE 2.40 | 合成仅 −0.29 dB", C_GREEN_DARK),
        (real_17o, "017o 强去雾展示档", "FADE 1.78 (−29.2%) | 视觉通透", C_CORAL_DARK),
    ]
    for i, (ip, t1, t2, bcol) in enumerate(tri_specs):
        iy = 1.24 + i * 1.02
        add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 10.72, iy, 1.06, 0.84,
                  fill=C_WHITE, line_color=bcol, line_pt=1.15, adj=0.06)
        slide.shapes.add_picture(ip, Inches(10.74), Inches(iy + 0.02), width=Inches(1.02), height=Inches(0.80))
        add_textbox(slide, 11.82, iy + 0.04, 1.20, 0.78, [
            (t1, 6.7, True, bcol),
            (t2, 6.2, False, C_NAVY),
        ], align=PP_ALIGN.LEFT)

    # ---------------- BOTTOM SECTION: 4-Pillar Supervision & Guardrail Strip ----------------
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 0.28, 4.58, 12.80, 2.60,
              fill=C_WHITE, line_color=C_NAVY, line_pt=1.1, dashed=True, adj=0.03)
    add_pill(slide, 0.42, 4.46, 4.50, 0.26, "真实海雾无监督/弱监督四项协同训练约束（废弃易造噪的统计风格损失）",
             fill=C_NAVY, text_color=C_WHITE, size=7.1)

    pillars = [
        ("① 语义去雾引导（防蓝天捷径）", "同场景配对 + 雾/清/伪影三类识别", "3类识别 95.83% · 7/7 真雾正向去雾", C_CORAL_SOFT, C_CORAL_DARK, [
            "• 同场景配对训练：消除跨场景相机与蓝天误导",
            "• 纯伪影负样本监督：精准拒识沙砾噪点与色斑",
            "• 清晰图自动止步：避免无雾或轻雾场景过增强",
        ]),
        ("② 多尺度结构保持约束", "017o 核心突破（特征通道余弦对齐）", "FADE −29.2% · CLIP-IQA +10.6%", C_BLUE_SOFT, C_BLUE_DARK, [
            "• 5 尺度特征通道余弦对齐：锁结构方向不锁亮度",
            "• 解决均值方差归一化在纯白天空处的数值锁死",
            "• 放行去雾对比度增强，同时严格锁住船体岸线",
        ]),
        ("③ 平滑区防颗粒与防偏色约束", "天空海面平滑与中性色护栏", "平滑区高频噪点：4.6× → 1.03×", C_GREEN_SOFT, C_GREEN_DARK, [
            "• 平滑区高频抑制：仅压天海背景噪点，放行船体",
            "• RGB 中性偏移约束：允许灰度去雾，严惩异常偏色",
            "• 多视角裁剪（全图 + 局部）杜绝分块拼缝伪影",
        ]),
        ("④ 合成数据回放与负对照边界", "双域平衡与机制边界验证", "017n 合成仅 −0.29 dB · 8/8 全优", C_SLATE_SOFT, C_SLATE, [
            "• 混入合成数据回放，显式平衡真实去雾与合成保真",
            "• 负对照验证：单向亮度随机化会导致双向画质恶化",
            "• 明确双档分工：017n 双域均衡，017o 强力去雾",
        ]),
    ]
    pw = 3.04
    for i, (ptitle, psub, pmetric, pbg, pbdr, bullets) in enumerate(pillars):
        px = 0.42 + i * (pw + 0.12)
        add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, px, 4.82, pw, 2.24,
                  fill=pbg, line_color=pbdr, line_pt=1.05, adj=0.06)
        hdr = add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, px + 0.08, 4.90, pw - 0.16, 0.30,
                        fill=pbdr, line_color=None, adj=0.25)
        set_text(hdr, [(ptitle, 7.6, True, C_WHITE)], align=PP_ALIGN.LEFT, margin=(0.06, 0.04, 0.0, 0.0))
        add_textbox(slide, px + 0.08, 5.23, pw - 0.16, 0.22, [(psub, 6.9, True, pbdr)], align=PP_ALIGN.LEFT)
        add_textbox(slide, px + 0.08, 5.46, pw - 0.16, 1.18,
                    [(b, 7.0, False, C_NAVY) for b in bullets],
                    align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.22)
        add_pill(slide, px + 0.10, 6.72, pw - 0.20, 0.26, pmetric,
                 fill=C_WHITE, border=pbdr, text_color=pbdr, size=6.9, bold=True, line_pt=0.85)

    # Dashed gradient feedback arrow from bottom supervision strip up to LoRA & RVC
    add_line(slide, 4.80, 4.58, 4.80, 4.38, color=C_CORAL_DARK, width_pt=1.3, dashed=True, arrow=True)
    add_line(slide, 8.82, 4.58, 8.82, 4.38, color=C_CORAL_DARK, width_pt=1.3, dashed=True, arrow=True)


def create_clean_from_template(template_path):
    """Clone user's WPS midterm PPTX theme & slide masters while clearing slides."""
    prs = Presentation(template_path)
    sldIdLst = prs.slides._sldIdLst
    for sid in list(sldIdLst):
        rId = sid.rId
        prs.part.drop_rel(rId)
        sldIdLst.remove(sid)
    # Find '空白' layout (index 5 in 中期报告- 谢宇航.pptx)
    blank = None
    for ly in prs.slide_layouts:
        if "空白" in ly.name or "Blank" in ly.name:
            blank = ly
            break
    if blank is None:
        blank = prs.slide_layouts[-1]
    return prs, blank


def render_each_slide_preview(pptx_path, out_dir):
    """Render each slide individually via macOS QuickLook for crisp visual inspection."""
    os.makedirs(out_dir, exist_ok=True)
    prs = Presentation(pptx_path)
    n = len(prs.slides)
    rendered = []
    for idx in range(n):
        p = Presentation(pptx_path)
        sldIdLst = p.slides._sldIdLst
        for i, sid in enumerate(list(sldIdLst)):
            if i != idx:
                p.part.drop_rel(sid.rId)
                sldIdLst.remove(sid)
        tmp = os.path.join(out_dir, f"_tmp_slide_{idx+1}.pptx")
        p.save(tmp)
        subprocess.run(
            ["qlmanage", "-t", "-s", "2200", "-o", out_dir, tmp],
            check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        src_png = tmp + ".png"
        dst_png = os.path.join(out_dir, f"arch_slide_{idx+1}.png")
        if os.path.exists(src_png):
            os.replace(src_png, dst_png)
            rendered.append(dst_png)
        if os.path.exists(tmp):
            os.remove(tmp)
    return rendered


def main():
    prs, blank = create_clean_from_template(BASE_PPTX)
    build_slide1_ushape(prs, blank)
    build_slide2_ribbon(prs, blank)
    build_slide3_lora(prs, blank)
    prs.save(OUT_PPTX)
    print(f"Saved editable PPTX: {OUT_PPTX} ({len(prs.slides)} slides)")
    pngs = render_each_slide_preview(OUT_PPTX, PREVIEW_DIR)
    print("Rendered previews:", pngs)


if __name__ == "__main__":
    main()
