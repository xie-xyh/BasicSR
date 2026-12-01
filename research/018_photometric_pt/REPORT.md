# 018 光度域续训与真实海雾跨域适配研究报告

> 状态：已完成。018a/b、018d/e 与既有 017 候选已按统一协议对照；500 图真实终评、官方 2,711 对合成测试、原尺寸与 1:1 视觉复核、权重与 SwanLab 证据均已落盘。`delivery_verification.json` 的实际完整性检查结果为 `passed`。

## 1. 研究问题

1. 015e 在原有 OWH 配对数据上继续训练，是否能够仅凭额外续训提高真实海雾表现？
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

**018e @2k（完训）**：`FADE=2.4364`、`NIQE=4.9343`、`BRISQUE=37.2822`，Dense PSNR/SSIM `26.9066 / 0.9138`。真实指标总体稳定，Dense PSNR 为本伪配对路线内最高，未出现 018d 的持续遗忘。最终 LoRA 为 `experiments/probes/probe_018e_015e_PseudoBase_LoRAConservative_2k_B4G1/models/net_g_latest.pth`。已启动统一 500 图六指标与 1:1 审计，输出目录为 `results/018e_015e_PseudoBase_LoRAConservative_2k_realtest/`。

## 4. 自动决策规则

`tools/monitor_gamma.py` 仅在连续两个验证点同时满足以下条件时停止 018b：

- Gamma 的真实 FADE > 控制组 1.10 倍；
- Gamma 的 Dense PSNR 比控制组低 0.3 dB 以上。

止损后保留 checkpoint，写入 `gamma_monitor_decision.json`，再自动启动 018d；未满足条件则继续训练。验证历史由 `tools/summarize_validation.py` 汇总为 `validation_history.csv` 与 `validation_latest.json`。

实际执行中，监控先修复了“验证尚未写全时误判继续”的时序问题，并在停止后等待 GPU 显存实际释放。018b 最终于 4k 止损，018d 已正常启动：[`dehaze-probes/sxuq3s0i`](https://swanlab.cn/@xieyh/dehaze-probes/runs/sxuq3s0i)。

## 5. 官方 OWH 2,711 对合成终评

四组均使用 BasicSR `test.py`，RGB 原尺寸、`crop_border=0`、无旋转或翻转集成。Dense/Mist/Moderate 分别为 905/892/914 对；括号表示相对 015e 的 PSNR 差值。

| 模型 | Dense PSNR / SSIM | Mist PSNR / SSIM | Moderate PSNR / SSIM | 加权 PSNR (Δ) |
|---|---:|---:|---:|---:|
| 015e | 26.3822 / 0.9109 | 33.0898 / 0.9781 | 29.6744 / 0.9493 | 29.6991 |
| 018a @8k | 26.3933（+0.0111）/ 0.9110 | 33.1015（+0.0117）/ 0.9781 | 29.6913（+0.0169）/ 0.9494 | 29.7124（+0.0133） |
| **017n** | 26.2987（-0.0835）/ 0.9101 | 32.4845（-0.6053）/ 0.9762 | 29.4868（-0.1876）/ 0.9484 | **29.4089（-0.2903）** |
| **017o** | 24.0065（-2.3757）/ 0.8947 | 25.6881（-7.4017）/ 0.9587 | 25.0598（-4.6146）/ 0.9299 | **24.9149（-4.7842）** |

- 018a 的官方加权 PSNR 只增加 `0.0133 dB`，真实 FADE 却回退 `0.0271`，不支持替换共享主干。
- **017n 是低遗忘均衡档，而非零代价方案**：加权 PSNR 损失 `0.2903 dB`，其中 Mist 损失 `0.6053 dB`；换取真实 500 图 FADE 改善 `0.1152`、其余主要无参考指标的小幅改善和温和视觉变化。
- **017o 是强真实适配专用档**：真实 FADE 改善 `0.7352`，但官方 Mist 损失高达 `7.4017 dB`，加权损失 `4.7842 dB`。它适合真实海雾增强展示，不适合宣称通用双域最优。
- 仅看 Dense-internal-v2 会低估跨浓度遗忘，最终模型选择必须同时报告官方三子集。完整表、逐模型日志路径和配置/权重 SHA256 见 `official_synthetic_comparison.md` 与 `official_synthetic_comparison.json`。

## 6. 500 图真实终评与模型选择

| 模型 | FADE↓ | NIQE↓ | BRISQUE↓ | MUSIQ↑ | CLIP-IQA↑ | sHF | Dense PSNR（相对 015e） |
|---|---:|---:|---:|---:|---:|---:|---:|
| 015e | 2.5166 | 5.2624 | 41.0701 | 54.4053 | 0.4328 | 1.000 | 26.9537 |
| 017n | 2.4014 | 5.2315 | 40.8147 | 54.5670 | 0.4343 | 1.027 | 26.8491（-0.1046） |
| 017o | **1.7814** | **5.0291** | **40.1107** | **54.9373** | **0.4788** | 1.214 | 24.2005（-2.7532） |
| 017q | 2.3253 | 5.2329 | 41.4714 | 54.4495 | 0.4387 | 0.995 | 26.5786（-0.3751） |
| 018a @8k | 2.5437 | 5.2821 | 41.1598 | 54.3796 | 0.4328 | 0.992 | 27.0199（+0.0662） |
| 018a @6k | 2.5213 | 5.2769 | 41.1340 | 54.3746 | 0.4328 | 0.994 | 27.0184（+0.0647） |
| 018e @2k | 2.6011 | 5.2671 | 41.1140 | 54.4814 | 0.4329 | 0.994 | 26.9068（-0.0469） |

### 6.1 对 018 路线的定论

- **Gamma 续训负结果**：018b 连续两点同时恶化真实 FADE 与合成 PSNR，4k 止损，不叠加噪声或 JPEG，018c 不启动。说明“已有多种雾浓度 + 单向 Gamma”不能自动解决真实域差距。
- **额外原域训练没有实质跨域收益**：018a@6k 的 Dense PSNR 仅提高约 0.065 dB，真实 FADE 反而平均回退 0.0047；018a@8k 的 500 图 FADE 为 `2.5437`，回退 `0.0271`，配对 bootstrap 95% 区间 `[-0.0315, -0.0230]`。8k 全图和 1:1 局部同样无新增颗粒，但无稳定远景收益。
- **筛选教师伪配对稳定但不晋级**：018e 真实 FADE `2.6011`，比 015e 差 0.0845（3.36%）；Dense 仅下降约 0.047 dB、无颗粒并不代表去雾更有效。018d 的遗忘被 018e 遏制，但真实收益仍不成立。
- 因而不以 018a/e 替换既有基座和 LoRA。最终保留 **015e 共享主干 + 017n 低遗忘均衡 LoRA + 017o 强真实适配专用 LoRA** 的 Pareto 交付；官方合成全量代价见 §5，不再用 real-test 继续调参。

### 6.2 原尺寸与 1:1 视觉证据

最终八场景对照为 `results/018_photometric_pt/final_real_8scenes.png`，未缩放局部为 `final_real_8scenes_native1to1.png`。六张论文候选 `126 / 385 / 100 / 454 / 396 / 243` 与两个风险样本 `430 / 137` 已逐张查看原图、015e、017n、017o 的 1:1 局部，018a/e 另有固定天空、桅杆、桥梁和晚霞局部审计。

六主图未见彩色沙砾或橙色对抗斑，017o 的船体、桥梁和港机边缘更突出，但存在亮度下压；`430` 树冠明显压暗，`137` 蓝紫色温增强且 `sHF=1.545×`。因此 017o 只作为强适配档，不宣称无条件自然或无偏色；017n 变化更温和。所有源图路径、SHA256 和坐标见 `visual_audit_manifest.json`，论文三列 Top20 与人工精选仍见 `research/017_maritime_lora/paper_top20/SELECTION.md`。

逐图配对统计见 `paired_realtest_statistics.md`；其正负方向已与六组汇总值交叉验证。统一表为 `evaluation_comparison.md`，生成脚本与数据分别位于 `tools/compare_eval_summaries.py`、`tools/paired_realtest_stats.py`、`tools/build_final_visual_audit.py`。

## 7. 结论适用范围与后续验证

1. `OWH/real-test` 没有成对清晰 GT。FADE/NIQE/BRISQUE 等无参考指标反映的是雾感、自然统计和纹理等多个因素，不能单独证明真实能见度或颜色保真；本报告因此同时保留全图、1:1、暗部截断与 RGB 偏移证据。
2. Top20 是按三项无参考指标共同改善筛选的**代表性案例**，不是随机样本。论文图必须注明筛选方式，整体性能只能引用完整 500 图均值，不能用 Top20 均值替代。
3. 017o 的强真实适配伴随明显合成遗忘，不能默认同时适用于 Dense/Mist/Moderate 或所有天气。017n 是更保守的双域候选，但官方加权 PSNR 仍下降 `0.2903 dB`、Mist 下降 `0.6053 dB`，应称为低遗忘均衡档而不是零遗忘方案。
4. Gamma 和本轮 BiLaLoRA Base 伪配对未晋级，只否定当前数据、权重、筛选与训练配置，不证明所有光度增强或教师监督都无效。教师输出不是实测 GT，被拒绝的 249 张伪标签也未重新混入训练。
5. 这些结果可支撑海上真实场景的论文候选展示与消融分析，不等同于 CCF A 类论文已经成立或完成跨海域部署验证。后续若要补强，应使用**独立、未参与任何选模**的真实海事配对数据或人工盲评，补充能见度/目标可辨识性评价；不能继续在同一个 real-test 上反复调参。

## 8. Git 与产物

代码、配置、验证脚本和本报告均通过 Git 管理。运行日志、源码/清单/权重 SHA256、SwanLab 链接和最终结果在对应小节持续补充。图像、权重和看板产物按仓库同步约定保存，不把临时冒烟产物当作正式结果。

| 角色 | 权重 | SwanLab |
|---|---|---|
| 共享主干 015e | `experiments/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth` | [`jlagf5yp`](https://swanlab.cn/@xieyh/dehaze/runs/jlagf5yp) |
| 均衡 LoRA 017n | `experiments/017n_MaritimeLoRA_PairedCoOp3_Veil_015e_2400_B4G1/models/net_g_latest.pth` | [`rs4jvhol`](https://swanlab.cn/@xieyh/dehaze/runs/rs4jvhol) |
| 强真实适配 LoRA 017o | `experiments/017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_2400_B4G1/models/net_g_latest.pth` | [`41of8pmf`](https://swanlab.cn/@xieyh/dehaze/runs/41of8pmf) |
| Zero-Shot 参考 017q | `experiments/017q_MaritimeLoRA_ZSQA_VeilCosCal_015e_2400_B4G1/models/net_g_latest.pth` | [`9koua31j`](https://swanlab.cn/@xieyh/dehaze/runs/9koua31j) |
| 原域续训对照 018a | `experiments/probes/probe_018a_015e_control_8k_B16G1/models/net_g_latest.pth` | [`ql9ximu8`](https://swanlab.cn/@xieyh/dehaze-probes/runs/ql9ximu8) |
| 教师伪配对对照 018e | `experiments/probes/probe_018e_015e_PseudoBase_LoRAConservative_2k_B4G1/models/net_g_latest.pth` | [`mr8s6cbh`](https://swanlab.cn/@xieyh/dehaze-probes/runs/mr8s6cbh) |

完整哈希、参数量和配置索引见 `weights_manifest.json`；LoRA 均为 `params_ema`、42 个张量、93,409 个存储参数，必须与 015e 配合使用。最终复现与校验命令见 `README.md` §11。

**最终验证已实际通过**：`tools/verify_delivery.py` 输出的 `delivery_verification.json` 为 `status=passed`，覆盖双卡训练冒烟、普通主干真实＋合成回归、1609/249 伪配对审计、6 个权重哈希与有限值、017n/o 训练测试网络一致性、7 组真实评估、配对统计、48 张视觉源图与两张审计图、四模型官方 2,711 对结果和 018a/e SwanLab 上传完成记录。官方测试原始日志位于各 `results/*_official/` 目录；临时冒烟目录已清理，正式权重与评估图保留。
