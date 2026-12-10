#!/usr/bin/env python3
"""Diagnostic: exact gradient L2-norm and pairwise cosine similarity of Stage-1 sub-losses
on MaritimeSFNet (random init, 020a_10k, and 020a_100k) across real 512x512 online M6 batches.
Breaks down gradients into: ALL, low_freq (ms_lfm/aniso_lk), high_freq (fcsf1/dec1), basr.
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/home/xieyuhang/Learn/BasicSR')
from basicsr.archs.maritime_sfnet_arch import MaritimeSFNet
from basicsr.losses.basic_loss import L1Loss, CharbonnierLoss
from basicsr.losses.band_balanced_fft_loss import BandBalancedFFTLoss
from basicsr.losses.contrastive_loss import ContrastiveLoss
from basicsr.losses.gradient_loss import GradientLoss
from basicsr.data.online_maritime_haze_dataset import OnlineMaritimeHazeDataset


def build_net(ckpt_path=None):
    net = MaritimeSFNet(
        widths=[36, 72, 144], depths=[3, 3, 8],
        use_reparam=True, use_cd=True, channel_spatial_attn=True,
        use_aniso_lk=True, lfm_cutoff_img=0.025, lfm_edge_img=0.01,
        lfm_mod_grids=[8, 16], lk_strip=31, lk_square=15,
        use_axial_global=True, axial_kernel=7, fcsf_scene_context=True,
        fcsf_alpha_bias=-1.2, basr_symmetric=True, basr_scene_gate=True,
        basr_g_max=6.0, basr_refine=True, use_l2_aniso_lk=True,
        l2_lk_strip=15, l2_lk_square=7, use_mimo_input=True,
        use_deep_supervision=False, activation_checkpointing='l1_l2',
    ).cuda().train()
    if ckpt_path:
        sd = torch.load(ckpt_path, map_location='cpu')
        key = 'params_ema' if 'params_ema' in sd else ('params' if 'params' in sd else None)
        net.load_state_dict(sd[key] if key else sd, strict=True)
    return net


def group_of(name):
    if 'basr' in name:
        return 'basr'
    if 'fcsf1' in name or 'dec1' in name:
        return 'hf_dec1'
    if 'ms_lfm' in name or 'aniso_lk' in name or 'axial' in name:
        return 'lf_global'
    return 'other'


def main():
    os.chdir('/home/xieyuhang/Learn/BasicSR')
    torch.manual_seed(42)
    np.random.seed(42)

    ds = OnlineMaritimeHazeDataset({
        'name': 'probe', 'phase': 'train', 'scale': 1,
        'dataroot_gt': 'datasets/MaritimeHazeV2/synthetic/train/gt',
        'dataroot_depth': 'datasets/MaritimeHazeV2/synthetic/train/depth',
        'meta_info_file': 'datasets/MaritimeHazeV2/synthetic/meta_info_train.txt',
        'priors_json': 'research/data_maritime_haze_synthesis/real_haze_priors.json',
        'synth_method': 'M6_maritime_wide_online',
        'synth_kwargs': {
            'regime_probs': [0.05, 0.20, 0.32, 0.25, 0.18],
            'identity_prob': 0.45, 'dark_airlight_prob': 0.15,
            'neutral_airlight_prob': 0.20, 'pre_gamma_prob': 0.35,
            'mtf_twoscale_prob': 0.45, 'mtf_onescale_prob': 0.20,
            'max_noise_sigma': 0.022, 'min_jpeg_q': 38,
        },
        'resize_short_side_range': [512, 640], 'max_synth_long_side': 1600,
        'gt_size': 512, 'use_hflip': True, 'use_rot': False,
    })

    # Fixed 4 batches of bs=2 (8 real 512x512 patches)
    batches = []
    for bi in range(4):
        lqs, gts = [], []
        for j in range(2):
            it = ds[(bi * 37 + j * 13) % len(ds)]
            lqs.append(it['lq']); gts.append(it['gt'])
        batches.append((torch.stack(lqs).cuda(), torch.stack(gts).cuda()))

    c_l1 = L1Loss(loss_weight=1.0).cuda()
    c_fft_full = BandBalancedFFTLoss(loss_weight=1.0, low_weight=0.0, cutoff=0.02).cuda()
    c_fft_band = BandBalancedFFTLoss(loss_weight=1.0, low_weight=0.00607, cutoff=0.02).cuda()
    c_grad = GradientLoss(loss_weight=0.2).cuda()
    c_cr256 = ContrastiveLoss(loss_weight=0.05, use_input_norm=True, use_amp=True, downsample_size=256, denom_floor=0.05, max_layer_ratio=4.0).cuda()
    c_cr512 = ContrastiveLoss(loss_weight=0.12, use_input_norm=True, use_amp=True, downsample_size=0, denom_floor=0.05, detach_denom=False, max_layer_ratio=4.0).cuda()
    c_cr512_det = ContrastiveLoss(loss_weight=0.12, use_input_norm=True, use_amp=True, downsample_size=0, denom_floor=0.05, detach_denom=True, max_layer_ratio=4.0).cuda()

    loss_fns = [
        ('L1(1.0)', lambda o, g, l: c_l1(o, g)),
        ('FFT_band(1.0)', lambda o, g, l: c_fft_band(o, g)),
        ('FFT_low_only', lambda o, g, l: c_fft_band(o, g) - c_fft_full(o, g)),
        ('Grad(0.2)', lambda o, g, l: c_grad(o, g)),
        ('CR256(0.05)', lambda o, g, l: c_cr256(o, g, l)),
        ('CR512(0.12)', lambda o, g, l: c_cr512(o, g, l)),
        ('CR512_det(0.12)', lambda o, g, l: c_cr512_det(o, g, l)),
    ]
    names = [x[0] for x in loss_fns]

    report = {}
    for label, ckpt in [
        ('020a_10k', 'experiments/020a_MaritimeSFNetV2_M6online_CR_MHv2_100k_B8G2 copy/models/net_g_10000.pth'),
        ('020a_100k', 'experiments/020a_MaritimeSFNetV2_M6online_CR_MHv2_100k_B8G2/models/net_g_latest.pth'),
    ]:
        net = build_net(ckpt)
        params = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
        g_idx = {'all': list(range(len(params))), 'lf_global': [], 'hf_dec1': [], 'basr': []}
        for i, (n, _) in enumerate(params):
            gg = group_of(n)
            if gg in g_idx:
                g_idx[gg].append(i)

        norms = {grp: {ln: [] for ln in names} for grp in g_idx}
        vals = {ln: [] for ln in names}
        cos_sum = {grp: np.zeros((len(names), len(names)), dtype=np.float64) for grp in g_idx}

        for lq, gt in batches:
            vecs = {grp: [] for grp in g_idx}
            for ln, fn in loss_fns:
                net.zero_grad(set_to_none=True)
                out = net(lq)
                lv = fn(out, gt, lq)
                vals[ln].append(float(lv.item()))
                grads = torch.autograd.grad(lv, [p for _, p in params], allow_unused=True)
                flat_list = [
                    (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=p.device))
                    for g, (_, p) in zip(grads, params)
                ]
                for grp, idxs in g_idx.items():
                    v = torch.cat([flat_list[k] for k in idxs])
                    nm = float(v.norm().item())
                    norms[grp][ln].append(nm)
                    vecs[grp].append(v / max(nm, 1e-12))
            for grp in g_idx:
                M = torch.stack(vecs[grp])
                C = (M @ M.T).cpu().numpy()
                cos_sum[grp] += C

        cos_avg = {grp: np.round(cos_sum[grp] / len(batches), 3).tolist() for grp in g_idx}
        norm_avg = {grp: {ln: round(float(np.mean(norms[grp][ln])), 4) for ln in names} for grp in g_idx}
        val_avg = {ln: round(float(np.mean(vals[ln])), 5) for ln in names}
        report[label] = {'loss_val': val_avg, 'grad_norm': norm_avg, 'grad_cos': cos_avg}
        print('\n=== GRADIENT AUDIT: %s ===' % label)
        print('Loss scalar means:', val_avg)
        print('Grad L2-norm (all):', norm_avg['all'])
        print('Grad L2-norm (lf_global):', norm_avg['lf_global'])
        print('Grad L2-norm (hf_dec1):  ', norm_avg['hf_dec1'])
        print('Grad L2-norm (basr):     ', norm_avg['basr'])
        print('Cosine matrix (ALL params):')
        hdr = '%15s ' % '' + ' '.join('%11s' % n[:11] for n in names)
        print(hdr)
        for i, n in enumerate(names):
            print('%15s ' % n[:15] + ' '.join('%+11.3f' % cos_avg['all'][i][j] for j in range(len(names))))
        print('Cosine matrix (hf_dec1):')
        for i, n in enumerate(names):
            print('%15s ' % n[:15] + ' '.join('%+11.3f' % cos_avg['hf_dec1'][i][j] for j in range(len(names))))
        del net
        torch.cuda.empty_cache()

    outp = 'research/022_synth_loss_v4_probe/eval/stage1_gradient_audit.json'
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(outp, 'w') as f:
        json.dump(report, f, indent=2)
    print('\nSaved ->', outp)


if __name__ == '__main__':
    main()
