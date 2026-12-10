#!/usr/bin/env python3
"""Print clean comparative scoreboard across all 024 AutoResearch eval JSONs."""
import json
import sys
from pathlib import Path

EVAL_DIR = Path('/home/yxy/xyy/Learn/BasicSR/research/024_overnight_autoresearch/eval')


def fmt_split(split_id: str):
    files = sorted(EVAL_DIR.glob(f'*__{split_id}.json'))
    if not files:
        return
    print(f'\n==================== {split_id} ({len(files)} arms) ====================')
    is_syn = split_id.startswith('syn_')
    if is_syn:
        hdr = f'{"Arm":28s} | {"PSNR":>6s} {"SSIM":>6s} {"LPIPS":>6s} | {"idPSNR":>6s} {"ncPSNR":>6s} {"hazyP":>6s}'
    else:
        hdr = (f'{"Arm":28s} | {"FADE":>5s} {"NIQE":>5s} {"BRISQ":>5s} {"@640B":>5s} '
               f'{"MUSIQ":>5s} {"MANIQ":>6s} {"CLIPQ":>6s} | {"dL1":>6s} {"dY":>6s} {"skyBR":>6s} {"sHF":>5s} {"dk%":>4s}')
    print(hdr)
    print('-' * len(hdr))
    for fp in files:
        d = json.loads(fp.read_text())
        arm = d.get('arm', fp.stem.split('__')[0])
        m = d.get('means', d)
        if is_syn:
            id_p = d.get('identity_psnr', float('nan'))
            nc_p = d.get('near_clear_psnr', float('nan'))
            hz_p = d.get('hazy_psnr', float('nan'))
            print(f'{arm:28s} | {d.get("psnr",0):6.2f} {d.get("ssim",0):6.4f} {d.get("lpips",0):6.4f} | '
                  f'{id_p:6.2f} {nc_p:6.2f} {hz_p:6.2f}')
        else:
            print(f'{arm:28s} | {m.get("fade",0):5.3f} {m.get("niqe",0):5.3f} {m.get("brisque",0):5.2f} '
                  f'{m.get("brisque_640w",0):5.2f} {m.get("musiq",0):5.2f} {m.get("maniqa",0):6.4f} '
                  f'{m.get("clipiqa",0):6.4f} | {m.get("dL1_vs_hazy",0):6.4f} {m.get("dY_mean",0):+6.4f} '
                  f'{m.get("sky_b_minus_r_delta",0):+6.4f} {m.get("smooth_hf",0):5.2f} {m.get("dark_clip_pct",0):4.2f}')


if __name__ == '__main__':
    splits = sys.argv[1:] if len(sys.argv) > 1 else ['real_val', 'syn_val200_m61', 'owh_real_test', 'real_test', 'syn_test_m61']
    gt_f = EVAL_DIR / 'clear_gt_floor_mhv2_val200.json'
    if gt_f.is_file():
        g = json.loads(gt_f.read_text())
        print(f'[CLEAR MARITIME GT FLOOR (MHv2 val200)] '
              f'FADE={g["fade"]["mean"]:.3f} NIQE={g["niqe"]["mean"]:.3f} '
              f'BRISQ={g["brisq"]["mean"]:.2f} (@640={g["brisq640"]["mean"]:.2f}) '
              f'MUSIQ={g["musiq"]["mean"]:.2f} MANIQ={g["maniqa"]["mean"]:.4f} CLIPQ={g["clipiqa"]["mean"]:.4f}')
    for s in splits:
        fmt_split(s)
