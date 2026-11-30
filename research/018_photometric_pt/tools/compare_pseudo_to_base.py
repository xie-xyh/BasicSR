"""Compare hazy inputs, frozen 015e outputs, and screened teacher pseudo-GT."""
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from audit_pseudo_bila import audit_panel, read_rgb
from visual_compare import infer
from basicsr.archs import build_network

REPO_ROOT = Path(__file__).resolve().parents[3]
WORK = REPO_ROOT / 'research/018_photometric_pt'


def main():
    with (WORK / 'pseudo_bila_audit.csv').open(newline='') as f:
        rows = [row for row in csv.DictReader(f) if row['accepted'] == '1']
    rows.sort(key=lambda row: float(row['delta_l1']), reverse=True)
    selected = rows[:4] + rows[-2:]
    opt = yaml.safe_load((WORK / 'probe_018a_control.yml').read_text())
    net = build_network(opt['network_g']).cuda().eval()
    ckpt = torch.load(REPO_ROOT / 'experiments/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth',
                      map_location='cpu')
    net.load_state_dict(ckpt['params_ema'], strict=True)
    panels = []
    for row in selected:
        stem = Path(row['lq_name']).stem
        hazy = read_rgb(REPO_ROOT / 'datasets/OWI/train' / row['lq_name'])
        pseudo = read_rgb(REPO_ROOT / 'datasets/OWI/pseudo_bila_base' / row['pseudo_name'])
        base_bgr = infer(net, cv2.cvtColor(hazy, cv2.COLOR_RGB2BGR), torch.device('cuda'))
        base = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)
        subtitle = f'dL1 {float(row["delta_l1"]):.3f} | dY {float(row["luma_change"]):+.3f} | dB-R {float(row["b_r_shift"]):+.3f}'
        panels.extend([
            audit_panel(hazy, f'{row["lq_name"]} | Hazy', subtitle),
            audit_panel(base, '015e frozen base', subtitle),
            audit_panel(pseudo, 'Screened teacher pseudo-GT', subtitle),
        ])
    sheet = np.concatenate([np.concatenate(panels[i:i + 3], axis=1) for i in range(0, len(panels), 3)], axis=0)
    output = REPO_ROOT / 'results/018_photometric_pt/pseudo_vs_015e_sheet.png'
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet)
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
