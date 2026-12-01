# 真实海雾 500 图统一评估对照

除特别说明外，所有指标均来自同一 `eval_017_realtest.py` 协议。FADE/NIQE/BRISQUE 越低越好，MUSIQ/MANIQA/CLIP-IQA 越高越好。Dense 为 94 对 internal-v2，括号统一表示相对 015e 的 ΔPSNR；普通主干评估器给出的自对照零值不直接采用。

| 模型 | FADE↓ | NIQE↓ | BRISQUE↓ | MUSIQ↑ | MANIQA↑ | CLIP-IQA↑ | sHF | Dark% | Dense PSNR (Δ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 015e frozen base | 2.5166 | 5.2624 | 41.070 | 54.405 | 0.3701 | 0.4328 | 1.000 | 0.363 | 26.9537 (+0.0000) |
| 017n CLIP conservative | 2.4014 | 5.2315 | 40.815 | 54.567 | 0.3703 | 0.4343 | 1.027 | 0.429 | 26.8491 (-0.1046) |
| 017o CLIP strong | 1.7814 | 5.0291 | 40.111 | 54.937 | 0.3649 | 0.4788 | 1.214 | 0.558 | 24.2005 (-2.7532) |
| 017q zero-shot calibrated | 2.3253 | 5.2329 | 41.471 | 54.450 | 0.3721 | 0.4387 | 0.995 | 0.309 | 26.5786 (-0.3751) |
| 018a control @8k | 2.5437 | 5.2821 | 41.160 | 54.380 | 0.3705 | 0.4328 | 0.992 | 0.360 | 27.0199 (+0.0662) |
| 018a control @6k | 2.5213 | 5.2769 | 41.134 | 54.375 | 0.3705 | 0.4328 | 0.994 | 0.369 | 27.0184 (+0.0647) |
| 018e pseudo conservative @2k | 2.6011 | 5.2671 | 41.114 | 54.481 | 0.3701 | 0.4329 | 0.994 | 0.234 | 26.9068 (-0.0469) |

## 产物路径

- 015e frozen base: `results/015e_MaritimeSFNetV2_100k_base_realtest`
- 017n CLIP conservative: `results/017n_MaritimeLoRA_PairedCoOp3_Veil_015e_2400_B4G1_realtest`
- 017o CLIP strong: `results/017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_2400_B4G1_realtest`
- 017q zero-shot calibrated: `results/017q_MaritimeLoRA_ZSQA_VeilCosCal_015e_2400_B4G1_realtest`
- 018a control @8k: `results/018a_015e_control_8k_realtest`
- 018a control @6k: `results/018a_015e_control_6k_realtest`
- 018e pseudo conservative @2k: `results/018e_015e_PseudoBase_LoRAConservative_2k_realtest`
