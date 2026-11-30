# 018 光度域续训与真实海雾跨域适配研究报告（进行中）

> 状态：实验进行中。本报告只记录已经验证的事实，不将早期趋势写成最终结论。

## 1. 研究问题

1. 015e 在原有 OWH 配对数据上继续训练，是否能够仅凭额外交互提高真实海雾表现？
2. hazy-only Gamma 光度域随机化能否缓解 OWH 合成雾图与真实雾图的亮度分布差异？
3. 如果光度增强无效，经过颜色/曝光筛选的官方 BiLaLoRA Base 教师伪配对 + 监督 LoRA，能否获得更稳定的真实域改善？

## 2. 固定协议

- 基座：`015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth`，`params_ema`，SHA256 `75358975bdb67c3420496c510c715cec993892863b89c44a4ad147a68e327241`。
- 续训：weight-only 初始化，不继承旧优化器或 scheduler；Adam `lr=5e-5`，8k，`use_hflip=true, use_rot=false`。
- 对照：018a 原数据与 018b hazy-only Gamma（`p=0.5`，log-uniform `[0.75,2.0]`）严格同协议。
- 合成验证：OWH Dense/Mist/Moderate internal-v2，PSNR/SSIM。
- 真实验证：OWI-val100，FADE/NIQE/BRISQUE；real-test 仅用于最终评估，不用于中途选模。
- 视觉协议：固定 OWI 场景的全图与同坐标 1:1 局部，不能只看无参考指标。
- 探针隔离：`experiments/probes`、`tb_logger/probes`、SwanLab `dehaze-probes`；断点每 1000 iter。

## 3. 已验证的实验记录

### 3.1 工程与数据验证

- 018a/b 均通过双 GPU 4-iter 全链路冒烟，015e 严格加载、混合验证指标、保存与 EMA 重载通过，见 `verification.json`。
- SwanLab 首批标量上传已确认：
  - 018a：[`ql9ximu8`](https://swanlab.cn/@xieyh/dehaze-probes/runs/ql9ximu8)
  - 018b：[`j6ui20ue`](https://swanlab.cn/@xieyh/dehaze-probes/runs/j6ui20ue)
- 普通 MaritimeSFNet checkpoint 的统一终评分支已验证，见 `plain_eval_verification.json`。

### 3.2 2k 早期对照

| 模型 | Dense PSNR | Mist PSNR | Moderate PSNR | OWI FADE↓ | OWI NIQE↓ | OWI BRISQUE↓ |
|---|---:|---:|---:|---:|---:|---:|
| 018a @2k | 26.9529 | 32.6251 | 30.3406 | 2.3079 | 4.9135 | 37.2907 |
| 018b Gamma @2k | 26.4454 | 31.2607 | 29.6279 | 2.6626 | 4.9662 | 37.0311 |
| 018a 控制 @4k | 27.0095 | 32.6356 | 30.3469 | 2.3159 | 4.9198 | 37.3235 |
| 018b Gamma @4k | 26.3325 | 31.3321 | 29.6181 | 2.7985 | 4.9932 | 36.8900 |

首点 Gamma 真实 FADE 相对控制组恶化约 15.4%，合成三子集同时下降，未满足晋级条件。该结果仅为早期趋势；连续负结果才会触发止损，018c 不启动。4k 复核进一步确认：Gamma 真实 FADE 比控制组高 **20.8%**，Dense PSNR 低 **0.677 dB**，两项止损阈值均满足，018b 已在保存 4k checkpoint 后停止。

控制组到 4k 的三个合成子集均保持或略升，真实 FADE 仅变化 `+0.008`，说明额外续训本身稳定，但没有带来显著真实收益。`validation_history.csv`、`validation_latest.json` 与 `results/018_photometric_pt/validation_curves.png` 已同步记录该基准。

控制组到 6k：Dense/Mist/Moderate PSNR `27.0184 / 32.6871 / 30.3428`，OWI `FADE=2.3253, NIQE=4.9107, BRISQUE=37.3090`，仍保持整体稳定。已启动 A@6k 的统一 500 图终评，输出为 `results/018a_015e_control_6k_realtest/`，与 018e 同协议对照。

首次 A@6k 评估在 GPU 0 与控制训练并发时因全尺寸推理显存不足失败；未中断控制训练，已改到 GPU 1 与 018e 共享评估卡重试（任务 `bash-93zo4xo5`）。018e 已完成首批 100/500 图，无权重或指标错误。

视觉证据：

- `results/018_photometric_pt/owi_2k_visual.png`
- `results/018_photometric_pt/owi_2k_visual_native1to1.png`

目前未见新增颗粒，但也未见稳定真实收益。

### 3.3 018d 替代路线与伪标签审计

- 教师：官方 BiLaLoRA Base，不使用 Base+LoRA，避免把更强色彩风格直接作为监督目标。
- 教师输入仅限 `datasets/OWI/train`，real-test 不参与生成、筛选或训练。
- 共 1858 对，按训练池亮度、饱和度、B−R 和暗部截断筛选后保留 1609 对、拒绝 249 对。
- 审计文件：`pseudo_bila_audit.csv`、`pseudo_bila_rejected.txt`、`pseudo_bila_audit_summary.json`。
- 多模态审计：`results/018_photometric_pt/pseudo_audit_sheet.png`。
- 基座—教师差距审计：`results/018_photometric_pt/pseudo_vs_015e_sheet.png`。高变化样本中教师的桥梁、树林与近岸远景显著优于 015e，近清晰样本又基本保持原貌，证明伪配对存在可学习差距；同时需用内容锁限制教师曝光风格迁移。
- 数据与训练冒烟：`pseudo_verification.json`，1609 对读取、像素损失反传和 EMA 保存/重载通过。

018d 使用筛选后伪配对 L1、RN101 余弦内容锁、抗颗粒/颜色/范围约束及合成回放，不使用 CLIP 方向损失。它用于检验监督伪配对是否比纯无配对语义引导更稳定，不将教师输出视为真实 GT。

### 3.4 018d 首个 500-iter 验证与视觉复核

| 模型 | Dense PSNR / SSIM | OWI FADE↓ | OWI NIQE↓ | OWI BRISQUE↓ |
|---|---|---:|---:|---:|
| 018d @500 | 26.8288 / 0.9135 | 2.4412 | 4.9129 | 37.3375 |

相对原 015e，Dense PSNR 仅下降约 0.125 dB，说明当前遗忘较小；OWI FADE 尚未超过 018a 控制组。8 个 OWI 场景的全图与 1:1 局部（`results/018_photometric_pt/owi_018d_500_visual.png`、`owi_018d_500_visual_native1to1.png`）未见明显蓝色复制或新增颗粒，因此继续观察至 1k/2k，而不在首点判负。

**1k 预警**：`FADE=2.5365`、`NIQE=4.9433`、`BRISQUE=37.4191`，Dense PSNR/SSIM `26.6620 / 0.9133`，真实与合成指标均较 500 回退。对应 `owi_018d_1000_visual*.png` 仍无明显蓝色复制或颗粒，暂按“教师风格过拟合与合成遗忘风险”处理，而非视觉灾难。若 2k 不恢复，将降低学习率或加强合成回放/内容约束，而不是继续单纯延长训练。

**2k 决策**：`FADE=2.5909`、`NIQE=4.9590`、`BRISQUE=37.4805`，Dense PSNR/SSIM `26.6261 / 0.9134`，未恢复。018d 已在保留各阶段 checkpoint 后停止，018e 从 018d@500 重启，采用 `lr=5e-5`、`pixel_opt=0.5`、`syn_replay=2.0`，目标是降低教师风格过拟合与合成遗忘。018e SwanLab：[`dehaze-probes/mr8s6cbh`](https://swanlab.cn/@xieyh/dehaze-probes/runs/mr8s6cbh)。

**018e @500**：`FADE=2.4328`、`NIQE=4.9253`、`BRISQUE=37.2800`，Dense PSNR/SSIM `26.8863 / 0.9136`。相对 018d@500，真实 FADE 小幅改善 `0.0084`，Dense PSNR 回升 `0.0575 dB`，说明保守配方暂时遏制遗忘，但尚未超过 018a 控制组，继续观察至 1k/2k。

**018e @1k**：`FADE=2.4343`、`NIQE=4.9282`、`BRISQUE=37.2595`，Dense PSNR/SSIM `26.8996 / 0.9137`。FADE 与 500 基本持平，Dense PSNR 再升 `0.0133 dB`，未出现 018d 的连续遗忘趋势。

**018e @2k（完训）**：`FADE=2.4364`、`NIQE=4.9343`、`BRISQUE=37.2822`，Dense PSNR/SSIM `26.9066 / 0.9138`。真实指标总体稳定，Dense PSNR 为历次最高，未出现 018d 的持续遗忘。最终 LoRA 为 `experiments/probes/probe_018e_015e_PseudoBase_LoRAConservative_2k_B4G1/models/net_g_latest.pth`。已启动统一 500 图六指标与 1:1 审计，输出目录为 `results/018e_015e_PseudoBase_LoRAConservative_2k_realtest/`。

## 4. 自动决策规则

`tools/monitor_gamma.py` 仅在连续两个验证点同时满足以下条件时停止 018b：

- Gamma 的真实 FADE > 控制组 1.10 倍；
- Gamma 的 Dense PSNR 比控制组低 0.3 dB 以上。

止损后保留 checkpoint，写入 `gamma_monitor_decision.json`，再自动启动 018d；未满足条件则继续训练。验证历史由 `tools/summarize_validation.py` 汇总为 `validation_history.csv` 与 `validation_latest.json`。

实际执行中，监控先修复了“验证尚未写全时误判继续”的时序问题，并在停止后等待 GPU 显存实际释放。018b 最终于 4k 止损，018d 已正常启动：[`dehaze-probes/sxuq3s0i`](https://swanlab.cn/@xieyh/dehaze-probes/runs/sxuq3s0i)。

## 5. 待完成工作

- 018a/b 第二及后续验证点、最终评估与停止/完训结论；
- 018d 的 SwanLab 链接、4k 训练结果、真实视觉复核及与 017n/o 的对照；
- 最佳主干与 LoRA 的 500 图六指标、1:1 视觉图、权重路径和最终论文候选分析。

## 6. Git 与产物

代码、配置、验证脚本和本报告均通过 Git 管理。运行日志、源码/清单/权重 SHA256、SwanLab 链接和最终结果在对应小节持续补充。图像、权重和看板产物按仓库同步约定保存，不把临时冒烟产物当作正式结果。
