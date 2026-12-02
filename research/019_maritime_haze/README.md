# 019 — `MaritimeHaze` 全量数据集构建（16,000 对 8:1:1 + 2,000 真实海雾外测）与 `015e` 主干 100k 训练

> **实验占号**：`019a_MaritimeSFNetV2_gt256_MaritimeHaze16k_100k_B8G2`（2026-12-03）
> **前置基础**：
> - `research/data_maritime_source_curation/`（20 源 92,501 图多信号审计、零泄漏去重与分桶体系）；
> - `research/data_maritime_haze_synthesis/`（`Depth-Anything-V2-Large` + `M4_maritime_phys_v2` 物理海雾合成管线及千图多模态 QA，面向 `Real_Holdout` 闭合 **83.1%** 光学域差）；
> - `research/015_dense_upper_bound/`（`015e` `MaritimeSFNet-V2` 终版主干架构：`widths=[36,72,144]`、`depths=[3,3,8]`、`AxialGlobalProfile`、$C^2$ `BASR(g_max=6.0, refine=true)`、`BandBalancedFFTLoss`、`use_rot=false`）。

---

## 1. `MaritimeHaze` 数据集构建方案、扩充审计与防泄漏边界

### 1.1 严守红线（零网图水印、零 `OverwaterHaze-ACCV`、零跨划分泄漏）
1. **严格隔离非配对真实微调池**：**全量剔除** `OverwaterHaze-ACCV2020` 相关全部子集（`owh_accv2020_clean`、`owh_accv2020_natural_test` 及 `OWI/{train,val}`、`OWH/Unpaired`），不在 `MaritimeHaze` 任何划分（包括 `train/val/test` 与 `real_test`）中出现，100% 留作后续真实场景 LoRA 微调与独立域适配训练数据。
2. **严格剔除低质/水印/非海面源**：排除 4 个带网图水印源（`marine_obj_insseg`、`marishipinsseg`、`mcships_lite`、`small_shipinsseg`）及极小/非海面源（`multiaqua_sample`、`ots_sea_clean`、`ots_sea_real`）。
3. **沿用全库零泄漏与去重基线**：基于 `manifests/all_images_audit.csv` 的均值中心化 CLIP-RN101 + dHash 全局去重，保证与 `OWH/real-test`、`OWH` 官方测试集、`OWI/train`、`OWI/val` 及 `lars_v1` 下游评测隔离集零重叠。

### 1.2 清晰底图池扩充审计（从 9,103 扩充至 **16,000 对**）
通过复查 `all_images_audit.csv` 数值分布与抽样视觉审计，我们在不降低画质（`MUSIQ >= 50.0`、`top20_sharpness >= 0.001`、`min_side >= 448`、严格无雾 `fade_384 <= 2.05` & `p_hazy_zs <= 0.44`）的前提下，将清洁非 ACCV 清晰底图池合理扩充至 **16,000 张**：

| 清晰底图层级 | 纳入标准（经视觉拼图核验） | 数量 | 占比 | 排除项说明 |
| --- | --- | ---: | ---: | --- |
| `tierA_overcast_neutral` | 9 个清洁相机非 ACCV 源全部阴天/中性光主力图 | 9,103 | 56.9% | 无 |
| `tierB_mild_daylight` | 通过全部质量/无雾/去大船门，且 `sky_sat_mean <= 0.42`、`overexp_frac <= 0.20`（柔和晴朗光，无刺眼水面眩光） | 5,228 | 32.7% | 剔除强眩光/高饱和死蓝天 `tierB_harsh`（1,119 张） |
| `tierC_medship_32_38` | 通过全部质量/无雾门且 `sky_sat_mean <= 0.38`、`overexp_frac <= 0.20`、中景适度船舶 `ship_max_ratio ∈ (0.32, 0.38]`、`ship_union_ratio <= 0.46`（按船占比低优先、MUSIQ 高优先取前 1,669 张） | 1,669 | 10.4% | 剔除大船贴脸特写 `ship_max_ratio > 0.38`（维持中景占比仅 ~10%，彻底避免旧 OWH 61.8% 大船主导偏置） |
| **合计（配对合成池）** | **9 个清洁非 ACCV 海事相机源** | **16,000** | **100.0%** | — |

### 1.3 按场景/视频序列分组的 `8 : 1 : 1` 零泄漏划分与 `2,000` 真实海雾测试集
- **配对划分（16,000 对）**：按序列/摄像头分组（`lars_v1` 按序列号、`modd2_keyframes` 与 `mvtd_keyframes` 按视频段、`shore_livecams` 按机位、`seaships7000/waterscenes_mini/wsodd/wutdet_partA` 按排序连续 25 帧分块）后再源内按 8:1:1 分配，保证全部视频/机位源在 `train / val / test` 之间 **0% 序列重叠**：
  - `datasets/MaritimeHaze/train/{gt,lq}`：**12,800 对**（80%）
  - `datasets/MaritimeHaze/val/{gt,lq}`：**1,600 对**（10%，同时生成分层 320 图快速训练验证清单 `meta_info_val_fast320.txt`）
  - `datasets/MaritimeHaze/test/{gt,lq}`：**1,600 对**（10%）
- **真实海雾测试集（`datasets/MaritimeHaze/real_test/`，2,000 张，无 GT）**：
  - 全部采自 10 个清洁相机非 ACCV 源的 `curated_real_hazy/high_conf_real_hazy`（总计 2,790 张）：保留其余 9 源全部 1,474 张（`foggy_shipinsseg_realfog 205`、`lars_v1 196`、`modd2_keyframes 15`、`mvtd_keyframes 45`、`owh_mixed_clear 218`、`seaships7000 1`、`shore_livecams 19`、`waterscenes_mini 299`、`wsodd 476`），再从 `wutdet_partA`（1,316 张）按排序均匀抽取 526 张（单源上限 26.3%），合计精确 **2,000 张**，与 `OverwaterHaze-ACCV` / `OWI` / `MaritimeHaze` 配对池均完全隔离。
- **合成引擎**：全量 16,000 张均通过 `Depth-Anything-V2-Large`（FP16 autocast 实测与 FP32 MAE = `0.000121`，无损 16-bit 视差缓存）+ `M4_maritime_phys_v2`（`defer_jpeg=True` 单次写入杜绝二次压缩）离线合成。

---

## 2. `019a` 训练设计、10 小时算力预算测算与超参说明

### 2.1 `d533` 双 RTX 3090 实测吞吐与 10 小时预算定型
在 `d533` 上实测 `015e` 完全体主干（`MaritimeSFNet-V2`，7.931M 训练 / 4.648M 折叠参数）不同裁切尺寸下的显存与迭代耗时：

| 候选方案（2× RTX 3090 DDP，有效 batch = 16） | 单卡峰值显存 | 单卡 / 预估 DDP 单步耗时 | 100k 预估总耗时 | `min_side>=448` 数据保留率 | 结论 |
| --- | ---: | :---: | ---: | ---: | --- |
| `gt_size=512`, `bs=8/gpu`, `ckpt=l1_l2`（`015e` 原配置） | 14.55 GiB | 1.113 / 1.280 s/it | ~35.6 h | 94.5% | 远超 10h 预算 |
| `gt_size=384`, `bs=8/gpu`, `ckpt=false` | 12.89 GiB | 0.560 / 0.644 s/it | ~17.9 h | 100.0% | 超出 10h 预算 |
| **`gt_size=256`, `bs=8/gpu`, `ckpt=false`（选定 `019a`）** | **5.81 GiB** | **0.252 / 0.290 s/it** | **~8.5–9.2 h** | **100.0%** | **完整跑满 100k 且稳控 10h 内，零丢图** |

### 2.2 `019a` 核心超参配置
- **训练配置**：`options/train/MaritimeSFNet/train_MaritimeSFNet_019a_maritimehaze16k_100k_ddp.yml`
- **网络主干**：与 `015e` 100% 一致（`MaritimeSFNet`，`widths=[36,72,144]`、`depths=[3,3,8]`、`use_axial_global=true`、`basr_g_max=6.0`、`basr_refine=true`、`use_mimo_input=true`）
- **优化与调度**：`Adam(lr=2e-4, betas=[0.9, 0.99])` + `warmup_iter=500` + `CosineAnnealingRestartLR(periods=[100000], eta_min=1e-6)` + `EMA 0.999`
- **损失组合**：`L1Loss(1.0) + BandBalancedFFTLoss(1.0, low_weight=0.00607, cutoff=0.02) + GradientLoss(0.2)`
- **数据增强**：`gt_size=256`、`use_hflip=true`、`use_rot=false`（保留海事垂直梯度先验）
- **验证与日志**：每 `10,000` iter 在 `MaritimeHaze-val-fast320` 验证（实测单次全分辨率 320 图验证耗时 `3m11s`，10 次约 `0.53 h`），每 `5,000` iter 存盘（`save_checkpoint_freq: 5000`），实测双卡 DDP 训练速度 **`0.305 s/it`**（100k 约 `8.47 h` + 验证 `0.53 h` ≈ **`9.0 h`**，稳控 10 小时预算内），同步开启 TensorBoard 与 SwanLab 云端项目 `dehaze`。

---

## 3. 数据集落盘 QA 与训练 / 测试进度记录

### 3.1 `MaritimeHaze` 全量落盘 QA 汇总（已完成，详见 [`dataset_summary.json`](dataset_summary.json)）
- **磁盘占用**：`datasets/MaritimeHaze/` 总占 **`2.6 GB`**（`gt/` 与 `real_test/` 全为相对软链接零拷贝，`lq/` 单次写入杜绝二次 JPEG 压缩）；
- **精确规模与零泄漏**：配对 **`16,000`** 对（`train 12,800 / val 1,600 / test 1,600`，8:1:1 按序列分组零重叠）+ 真实海雾测试 **`2,000`** 张（`accv2020_owi_included: false`），BasicSR 四套 Dataset 全量加载校验通过；
- **全量光学 QA**：平均透射率中位数 `t_mean_p50 = 0.4750`、大气光蓝红偏 `A_b_minus_r_mean = +0.0337`、成对 PSNR 中位数 `15.838 dB`（分档严格单调：`near_clear_guard 29.10 dB` [484] → `light_mist 19.26 dB` [4,210] → `moderate_seafog 15.27 dB` [7,689] → `dense_seafog 12.90 dB` [3,617]）、像素截断率 p99（`0 / 255`）仅 `0.00% / 0.017%`、最小短边 `448 px`（`gt_size=256` 100% 零丢图）。

### 3.2 `019a` 训练进度与完训终评结果（待自动回填）
> 待 `019a` 100k DDP 完训及自动终评完成后，本节将回填：
> 1. `019a` 训练过程验证曲线（10k–100k `val-fast320` PSNR / SSIM）与实际完训耗时；
> 2. `MaritimeHaze/test`（1,600 对）官方全量 **PSNR / SSIM**（总表 + 分雾度档位 + 分来源明细）；
> 3. `MaritimeHaze/real_test`（2,000 张）与 `OWH/real-test`（500 张）6 项无参考零样本迁移指标及对比视觉拼图。
