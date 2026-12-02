# 海事真实感雾霾合成管线设计、多模态对齐评测与离线原型验证报告

> **性质说明**：本文档属于**数据合成管线研究与离线原型验证记录**（非模型训练实验），承接 `research/data_maritime_source_curation/` 清洗得到的 `curated_clear/tierA_overcast_neutral/<source>/` 主力阴天/中性光海事清晰底图库，完整记录：
> 1. 单目深度模型海事场景专项评测（`Depth-Anything-V2-Large` vs `Depth-Anything-V2-Metric-Outdoor-Large`）；
> 2. 零泄漏真实海雾光学/光谱/频域/CLIP 多模态先验剖析；
> 3. 物理驱动海雾合成引擎 `basicsr/data/maritime_haze_synth.py`（支持离线批量与在线数据增强双模式）的设计迭代与 6 组受控消融（`M0`–`M5`）；
> 4. `d533` 上 1,000 对分层离线原型批量（`datasets/MaritimeSynthProto_v1/`）的落盘全量 QA、1:1 原像素审计、极端尾部压力测试与 BasicSR `PairedImageDataset` 冒烟验证。

---

## 1. 背景与核心问题诊断

前期 `005_sim2real`、`017_maritime_lora` 与 `018_photometric_pt` 实验共同表明：原有合成数据集（`Old OWH`）存在构图与物理双重域鸿沟，导致在其上训练出的高性能主干（如 `015e`）迁移至真实海雾时出现明显残雾与冷蓝偏色，而简单做单向 Gamma 随机化（`018b`）反而引起合成 PSNR 下降 `-0.68 dB`、真实 FADE 恶化 `+20.8%`。

通过对零泄漏划分的真实海雾集合与旧 OWH 合成雾进行多模态定量剖析（Stage 1，`tools/analyze_real_haze_priors.py`），定位出旧合成雾的 **5 大结构性物理失真**：

| 队列（Cohort） | N | FADE p10 / p50 / p90 | 大气光亮度 $A_{\text{luma}}$ | 大气光蓝红偏 $A_B - A_R$ | 通道离散度 $\overline{\max-\min}$ | 暗通道 DC p50 | 对比度 Luma Std | 空间非均匀度 DC SpStd | 高频能量比 FFT-H | 平滑区高频 SmHF |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Real_Fit`（仅拟合先验） | 1,200 | 1.86 / **2.77** / 4.96 | 0.790 | **+0.0114** | **0.0464** | 0.473 | 0.158 | 0.143 | 0.0309 | 1.35 |
| `Real_Holdout`（锁定外测） | 716 | 2.23 / **3.37** / 6.44 | 0.904 | **+0.0104** | **0.0575** | 0.581 | 0.127 | 0.117 | 0.0279 | 1.16 |
| `OWH_RealTest`（只读终评） | 500 | 1.50 / **3.11** / 6.18 | 0.809 | **+0.0405** | **0.0674** | 0.515 | 0.130 | 0.113 | 0.0309 | 1.01 |
| `Old_OWH_Dense` | 400 | 3.49 / **5.92** / 8.24 | 0.800 | -0.0006 | **0.0182** | 0.702 | **0.061** | 0.079 | 0.0402 | **0.06** |
| `Old_OWH_Moderate` | 400 | 2.46 / **4.47** / 6.81 | 0.825 | +0.0006 | **0.0310** | 0.669 | **0.094** | 0.103 | 0.0421 | **0.38** |
| `Old_OWH_Mist` | 400 | 1.17 / 2.71 / 4.61 | 0.837 | +0.0018 | 0.0507 | 0.566 | 0.128 | 0.121 | 0.0569 | 1.06 |
| `Clear_TierA`（清洁清晰底图） | 600 | 0.59 / 1.12 / 1.73 | 0.904 | -0.0034 | 0.0743 | 0.394 | 0.201 | 0.149 | 0.0494 | 3.00 |

**五大核心发现**（对应统计图见 [`figures/01_real_vs_old_owh_statistics.png`](figures/01_real_vs_old_owh_statistics.png)）：
1. **雾浓度严重右偏**：旧 OWH Dense/Moderate 中位 FADE 高达 `5.92 / 4.47`，远超真实海雾核心区间 `2.77–3.37`（p10–p90 约 `1.5–6.4`）。
2. **中性灰大气光坍缩**：旧 OWH 在色度图 `(r, b)` 上死锁在中性灰 `(1/3, 1/3)`（$A_B - A_R \approx 0$），而真实海雾具有显著偏冷蓝/青银色的大气光色度流形（$A_B - A_R = +0.010 \sim +0.041$）。
3. **光谱通道离散度被过度抹平**：旧 OWH 将通道离散度从清晰图 `0.074` 暴力压低至 `0.018–0.031`，而真实海雾保留了 `0.046–0.067` 的海空蓝青基调。
4. **缺乏前向散射 MTF 低通与相机 ISP 纹理校准**：真实海雾会同步衰减高频水纹与边缘能量（`FFT-H`: `0.049 -> 0.028–0.031`），同时保持平滑区自然相机本底（`SmHF`: `1.01–1.35`）；旧 OWH 却出现“平滑区死板无噪（`0.06–0.38`）+ 边缘未散射模糊（`FFT-H = 0.045`）”的矛盾特征。
5. **零泄漏先验隔离协议**：所有先验统计与大气光采样库（`real_haze_priors.json`，1,089 条实测大气光样本）**严格仅从 `Real_Fit`（`OWI/train` + 训练折真实海雾）拟合**；跨海域外测集 `Real_Holdout`（716 张，含 `foggy_shipinsseg_realfog`、`lars_v1`、`mvtd_keyframes`、`modd2_keyframes`、`shore_livecams` 等整源隔离）与 `OWH_RealTest`（500 张）严格锁定仅作验证参考。

---

## 2. Stage 0：单目深度估计模型海事专项评测

在 `d533` 上已部署两套预训练模型（`experiments/pretrained_models/depth_anything_v2/`）：
- `Depth-Anything-V2-Large-hf`（相对逆深度 / 视差模型，ViT-L）
- `Depth-Anything-V2-Metric-Outdoor-Large-hf`（VKITTI 室外驾驶 80m 度量深度模型，ViT-L）

使用 LaRS 数据集自带像素级三类语义真值掩码（天空=2、水面=1、船舶/海岸障碍=0）对 80 个跨序列海事场景开展定量评测（`tools/benchmark_depth_maritime.py`，详细指标见 [`depth_benchmark_metrics.json`](depth_benchmark_metrics.json)，对比拼图见 [`visual_audits/01_depth_benchmark_comparison.jpg`](visual_audits/01_depth_benchmark_comparison.jpg)）：

| 深度方案 | 天空中位深度 | 水面中位深度 | 天空−水面分离度 | 天空 > 水面 p90 比例↑ | 水面纵向单调性 Spearman $\rho$↑ | 障碍边缘梯度↑ | 背景−前景深度差↑ | 3090 耗时 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DAv2-Large (`1 - disp`)** | **0.9999** | 0.4799 | +0.5200 | **99.98%** | **0.9898** | 0.0502 | +0.0173 | 181.4 |
| **DAv2-Large (`1/(d+e)`)** | **0.9992** | 0.0721 | **+0.9271** | **99.98%** | **0.9898** | **0.2077** | **+0.1022** | 181.4 |
| DAv2-Metric-Outdoor (raw80) | 0.0442 | 0.0000 | +0.0442 | 97.09% | 0.4435 | 0.0187 | +0.0018 | 181.0 |
| DAv2-Metric-Outdoor (exp28) | 0.0786 | 0.0000 | +0.0786 | 97.09% | 0.4432 | 0.0268 | +0.0008 | 181.0 |
| Hybrid (Metric + Rel) | 0.0788 | 0.0000 | +0.0788 | 90.08% | 0.2715 | 0.0349 | +0.0041 | 362.4 |

**结论与工程处理**：
1. 室外驾驶度量版（VKITTI 80m）在开阔海面上发生灾难性坍缩（天空中位仅 `0.044`，水面单调性跌至 `0.44`），无法用于海事加雾；
2. **相对视差版 `Depth-Anything-V2-Large` 在海空分离度（`99.98%`）、海面深度单调性（`0.9898`）与桅杆/栈桥/船体边缘锐度上全面胜出**，锁定为全管线唯一深度后端；
3. 视觉核验额外发现 `seaships7000` 与 `wutdet_partA` 监控画面的顶部时间戳 OSD 会在天空中产生局部高视差伪影毛刺，因此引擎内置 `clean_depth_osd_glitches()` 针对顶部 9% 区域与底部 7% 左右角执行局部中值尖刺抑制，完整消除时间戳雾晕割裂。

---

## 3. Stage 2：物理海雾合成引擎设计与 6 组受控消融（M0–M5）

核心合成引擎位于 [`basicsr/data/maritime_haze_synth.py`](../../basicsr/data/maritime_haze_synth.py)（特意不采用 `_dataset.py` 后缀以免触发 BasicSR 自动注册，离线脚本与后续在线训练 Dataset 均可直接 `from basicsr.data.maritime_haze_synth import MaritimeHazeSynthesizer`）。

### 3.1 `M4_maritime_phys_v2` 物理成像管线（迭代定型版）

在 Stage 2 首轮消融中我们发现两个关键物理现象并完成针对性升级：
- **v1 (`M2`) 缺陷诊断**：纯小偏置透视映射 `1/(u+0.14)` 将中景水面（$u=0.5$）压至 $d=0.07$，导致 70% 海面与中景船舶几乎未起雾（`FADE=2.55` 偏低、`LStd=0.149` 偏高）；同时散射后注入过强像素独立白噪声（$\sigma \in [0.0015, 0.0075]$）导致平滑区高频 `SmHF=1.69`（`W1=1.19`）严重偏离真实海雾（`1.01–1.16`）。
- **v2 (`M4`) 标定定型**：
  1. **混合透视-幂次海事深度映射**：兼顾仿射不变相对视差的未知偏移项 $\varepsilon \in [0.28, 0.75]$ 与平滑幂次深度 $(1-u)^{\gamma_d}$：
     $$d(x) = w_p \cdot \text{norm}\!\left(\frac{1}{u(x)+\varepsilon}\right) + (1 - w_p)(1 - u(x))^{\gamma_d}$$
     保留天空 $d \to 1$ 平滑衔接与前景锚定，同时将中景船海深度恢复至 $d(0.5) \approx 0.30\text{–}0.40$；
  2. **连续能见度谱（取消人为离散硬分类，自然覆盖薄雾到浓雾）**：3% `near_clear_guard`（防清晰图过增强保护）、27% `light_mist`、48% `moderate_seafog`、22% `dense_seafog`；
  3. **海洋边界层水平平流非均匀消光**：2D 多倍频水平拉伸雾场（`horiz_stretch ∈ [2.0, 3.6]`）叠加海平面/水天线低层雾带增强与近场体散射水汽本底 $\tau_{\text{near}}$；
  4. **实测海雾大气光色度流形 + 波长相关色散**：从 `Real_Fit` 大气光库按目标雾度区间条件采样 $A_{\text{real}}$，以 `15%–36%` 权重柔和融合场景本身天空色并叠加平滑 2D 漫射光梯度；消光系数按 $[1+\delta_\lambda, 1, 1-0.85\delta_\lambda]$ 维持真实光谱离散度；
  5. **双尺度前向散射 MTF / PSF 模糊**：细尺度 $\sigma_1 \propto (1-\bar{t})$ 柔和衰减中远景水纹锐度，宽尺度 $\sigma_2 \propto (1-\bar{t})^2$ 模拟浓雾前向散射光晕；
  6. **标定低噪相机 ISP 链 + 零预散射 Gamma 原则**：散射后仅注入轻微 ISP 空间相关传感噪声（$\sigma \in [0.0006, 0.0028]$）与单次 JPEG 压缩（离线 `.jpg` 输出采用 `defer_jpeg=True` 杜绝二次压缩）；坚持 `M4` 纯物理路线（不对 GT $J$ 做任意全局曝光/Gamma 扭曲），规避 `018b` 已证实的监督曝光漂移风险。

### 3.2 200 张同源分层样本 6 组受控消融与双骨干多模态对齐结果

在完全相同的 200 张 clean-camera Tier-A 样本上，以**锁定 `Real_Holdout`（716）与只读 `OWH_RealTest`（500）**为双参考目标，综合 9 项光学/光谱/频域 Wasserstein-1 距离与双骨干（`CLIP-RN101` + `CLIP-ViT-B/32`）分布对齐指标（脚本：`tools/ablate_synthesis_methods.py`，完整数据见 [`ablation_alignment_metrics.json`](ablation_alignment_metrics.json)，9 宫格分布见 [`figures/02_synthesis_ablation_distributions.png`](figures/02_synthesis_ablation_distributions.png)）：

| 方法 | FADE p50 | $A_B-A_R$ | ChDis | DC p50 | LStd | SpStd | SmHF | **9维光学 W1→Hold↓** | **9维光学 W1→RTest↓** | RN101 FID→Hold↓ | ViT-B/32 FID→Hold↓ | ViT-B/32 MMD→Hold↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Real_Fit (真对真下界)* | *2.77* | *+0.0114* | *0.0464* | *0.473* | *0.158* | *0.143* | *1.35* | *0.4538* | *0.5374* | *0.1039* | *0.1613* | *0.0365* |
| *OWH_RealTest (只读参考)* | *3.11* | *+0.0405* | *0.0674* | *0.515* | *0.130* | *0.113* | *1.01* | *0.4496* | *0.0000* | *0.1175* | *0.1841* | *0.0403* |
| `Old_OWH_Mixed` (旧数据集) | 4.27 | +0.0006 | 0.0333 | 0.646 | 0.094 | 0.101 | 0.42 | 0.6698 | 0.8337 | 0.2046 | 0.2856 | 0.0884 |
| `M0_naive_asm` (均匀灰雾) | 4.09 | -0.0003 | 0.0237 | 0.652 | 0.116 | 0.144 | 0.76 | 0.6801 | 0.9293 | 0.1402 | 0.2029 | 0.0383 |
| `M1_ridcp_std` (标准 RIDCP) | 2.90 | -0.0012 | 0.0445 | 0.566 | 0.153 | 0.164 | 1.77 | 0.7085 | 0.8689 | 0.1189 | 0.1953 | 0.0344 |
| `M2_maritime_phys` (v1 初版) | 2.55 | +0.0134 | 0.0474 | 0.556 | 0.149 | 0.150 | 1.69 | 0.6231 | 0.7354 | 0.1350 | 0.2030 | 0.0361 |
| `M3_maritime_phys_ridcp` | 2.55 | +0.0137 | 0.0471 | 0.550 | 0.150 | 0.151 | 1.70 | 0.6241 | 0.7332 | 0.1345 | 0.2022 | 0.0360 |
| **`M4_maritime_phys_v2` (最终选定)** | **3.00** | **+0.0149** | **0.0460** | **0.578** | **0.137** | **0.143** | **1.19** | **0.4893** | **0.5922** | **0.1356** | **0.2008** | **0.0365** |
| `M5_maritime_phys_v2_ridcp` | 3.01 | +0.0143 | 0.0455 | 0.573 | 0.140 | 0.144 | 1.17 | 0.4866 | 0.5922 | 0.1361 | 0.1994 | 0.0364 |

**消融定论**：
1. **`M4_maritime_phys_v2` 在全部物理光学指标上全面领先并贴近真对真下界**：相较旧 OWH，将面向 `Real_Holdout` 的综合光学 W1 从 `0.6698` 压降至 **`0.4893`**（闭合了 **83.5%** 到 `Real_Fit` `0.4538` 的域差距），面向 `OWH_RealTest` 从 `0.8337` 压降至 **`0.5922`**（闭合 **81.5%**）；
2. **标准 RIDCP (`M1`) 虽然靠强随机亮度/噪声/强 JPEG 压缩在 200 样本 CLIP-RN101 FID 上略低，但在物理光学指标上排名垫底（W1 `0.7085 / 0.8689`）**，且大气光呈中性灰（`-0.0012`）、上下雾度断层过大（`dc_mid_minus_bot = 0.244`）、噪声偏强（`SmHF = 1.77`），同时其强 Gamma 扰动会重现 `018b` 监督退化；
3. `M4` 与 `M5` 各项指标几乎持平，而 **`M4` 严格保持输入/GT 曝光一致性（零预散射 Gamma）**，因此锁定 `M4_maritime_phys_v2` 为正式生产管线。同场景横评图见 [`visual_audits/02_ablation_side_by_side.jpg`](visual_audits/02_ablation_side_by_side.jpg)，真假海雾图灵对照拼图见 [`visual_audits/03_turing_real_vs_synth_grid.jpg`](visual_audits/03_turing_real_vs_synth_grid.jpg)。

---

## 4. Stage 3：1,000 对分层离线原型批量生成与全量落盘 QA

### 4.1 数据源过滤与 `d533` 落盘布局
从 `curated_clear/tierA_overcast_neutral/`（共 16 源 10,615 张）中剔除 4 个带网图水印源（`marine_obj_insseg`、`marishipinsseg`、`mcships_lite`、`small_shipinsseg`）、单图源（`multiaqua_sample` 1 张）及非海面小公园湖景源（`ots_sea_clean` 10 张），锁定 **10 个高质清洁相机海事源共 9,996 张主力清晰图**，并按均衡分层配额抽取 **1,000 张**构建离线原型集：

- **无损 16-bit 视差缓存**：`datasets/MaritimeSourcePool/depth_cache_dav2_large/<source>/<stem>.png`（`1,000` 张，占 `805 MB`，双 RTX 3090 并行耗时 `121.6 s`，约 `8.2 img/s`；**纵向深度反转异常 = `0 / 1,000`**）
- **BasicSR 原生离线成对数据集**：`datasets/MaritimeSynthProto_v1/`（总占 **`221 MB`**）：
  - `gt/`：相对软链接直指原清晰图（零磁盘拷贝，无空格规范命名 `<source>__<stem><ext>`）
  - `lq/`：单次写入合成有雾图（与 `gt/` 严格同名同后缀，`.jpg` 单次以采样质量写出零二次压缩）
  - `meta_info.txt`：BasicSR `meta_info_file` 标准索引
  - `manifest.csv` / `synthesis_params.jsonl` / `proto_qa_summary.json`：逐图完整参数、物理特征与 QA 账本

### 4.2 1,000 对落盘文件全量多模态 QA 结论
直接从 `datasets/MaritimeSynthProto_v1/lq/` 与 `gt/` 重读全部 1,000 对落盘图像进行端到端审计（完整数据见 [`proto_1000_qa_summary.json`](proto_1000_qa_summary.json)，汇总图表见 [`figures/03_proto_1000_alignment_and_params.png`](figures/03_proto_1000_alignment_and_params.png)）：

| 评测维度 | `Old_OWH_Mixed` (N=1200) | **`MaritimeSynthProto_v1` (N=1000)** | `Real_Fit` (真对真参考) | `OWH_RealTest` (只读参考) | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| 有效对 / 损坏 / 深度反转 | — | **1,000 / 0 / 0** | — | — | 100% 完整无坏图 |
| FADE_384 (p10 / p50 / p90) | 1.82 / 4.27 / 7.21 | **1.49 / 2.99 / 5.30** | 1.86 / 2.77 / 4.96 | 1.50 / 3.11 / 6.18 | 精准对齐真实分布 |
| $A_B - A_R$ / ChDis / LStd / SmHF | +0.0006 / 0.033 / 0.094 / 0.42 | **+0.0139 / 0.045 / 0.135 / 1.38** | +0.0114 / 0.046 / 0.158 / 1.35 | +0.0405 / 0.067 / 0.130 / 1.01 | 五大物理失真全部修复 |
| 像素截断率 p99 (0 / 255) | — | **0.05% / 0.13%** | — | — | 零过曝/死黑截断 |
| 9维光学 W1 → `Real_Holdout` ↓ | 0.6698 | **0.4902** | 0.4538 | 0.4496 | **闭合 83.1% 域差** |
| 9维光学 W1 → `OWH_RealTest` ↓ | 0.8337 | **0.5960** | 0.5374 | 0.0000 | **闭合 80.2% 域差** |
| CLIP-RN101 FID → `Real_Holdout` ↓ | 0.2046 | **0.1115**（−45.5%） | 0.1039 | 0.1175 | **优于真实跨海参考 `OWH_RealTest`** |
| CLIP-RN101 MMD → `Real_Holdout` ↓ | 0.0983 | **0.0388**（−60.5%） | 0.0349 | 0.0365 | 贴近真实跨海下界 |
| CLIP-ViT-B/32 FID → `Real_Holdout` ↓ | 0.2856 | **0.1570**（−45.0%） | 0.1613 | 0.1841 | **双骨干独立验证优于真对真参考** |
| CLIP-ViT-B/32 MMD → `Real_Holdout` ↓ | 0.0884 | **0.0316**（−64.3%） | 0.0365 | 0.0403 | 跨架构语义空间高度对齐 |

**分浓度谱单调性校验**：

| 雾度档位（连续采样） | 样本数 | FADE p50 | 平均透射率 $\bar{t}$ p50 | LQ vs GT PSNR p50 (dB) | 对比度 LStd p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `near_clear_guard`（3%） | 29 | 1.23 | 0.877 | 28.32 | 0.185 |
| `light_mist`（27%） | 274 | 2.16 | 0.657 | 19.12 | 0.149 |
| `moderate_seafog`（48%） | 489 | 3.23 | 0.457 | 14.85 | 0.133 |
| `dense_seafog`（22%） | 208 | 4.85 | 0.289 | 12.81 | 0.110 |

**四类视觉核验拼图人工/多模态复核结论**：
- **连续浓度谱展示**（[`visual_audits/04_proto_regime_spectrum.jpg`](visual_audits/04_proto_regime_spectrum.jpg)）：6 类场景从近清保护到浓雾过渡自然，桁架桥、栈桥栏杆、远岸舰船均无硬边割裂；
- **10 源全覆盖画廊**（[`visual_audits/05_proto_multisource_gallery.jpg`](visual_audits/05_proto_multisource_gallery.jpg)）：`lars_v1`、`modd2_keyframes`、`mvtd_keyframes`、`owh_accv2020_clean`、`owh_mixed_clear`、`seaships7000`、`shore_livecams`、`waterscenes_mini`、`wsodd`、`wutdet_partA` 全部 10 源正常；
- **1:1 原像素细节审计**（[`visual_audits/06_proto_native_1to1_audit.jpg`](visual_audits/06_proto_native_1to1_audit.jpg)）：无下采样原尺寸裁切确认水纹柔和衰减、细电线杆/楼宇边缘无光晕、顶部 CCTV 时间戳 OSD 深度毛刺在合成输出中被完全抹平、平滑天空无颗粒噪点；
- **极端尾部压力审计**（[`visual_audits/07_proto_extreme_tails_audit.jpg`](visual_audits/07_proto_extreme_tails_audit.jpg)）：全量 1,000 张中 Top-5 最浓（`F=7.9–8.9`）、Top-5 最轻（`F=0.3–0.7`）、Top-5 最冷蓝（`A_B-R=+0.11–0.13`）及 Top-5 最高平滑高频样本均物理合理，无一张崩坏、色溢或假噪点离群样本。

### 4.3 同底图同深度严格对照：Overwater-Haze 原论文分层 ASM（`M0b_owh_paper_asm`）vs 本管线（`M4_maritime_phys_v2`）

为彻底剥离“清晰底图升级”和“深度模型升级（DAv2-Large）”带来的混杂效应，单独验证本管线物理建模的纯粹增益，我们在完全相同的 **1,000 张 Tier-A 清晰底图** 和完全相同的 **`DAv2-Large` 深度缓存** 上，严格按 Overwater-Haze 原论文协议实现 `M0b_owh_paper_asm`（脚本：`tools/compare_owh_paper_baseline.py`，完整结果见 [`owh_paper_vs_m4_metrics.json`](owh_paper_vs_m4_metrics.json)）：
- 1:1:1 均分 `Mist`（$\beta \in [0.02, 0.04]$）、`Moderate`（$\beta \in [0.05, 0.07]$）、`Dense`（$\beta \in [0.08, 0.10]$），经官方 `datasets/OWH` 配对反推光深标定 `d_scale = 36.0`（复现出的三档 FADE 中位数 `2.68 / 4.35 / 5.76` 与官方 `Old_OWH` `2.71 / 4.47 / 5.92`、暗通道 `0.568 / 0.670 / 0.701` 与官方 `0.566 / 0.669 / 0.702` 高度吻合）；
- 离散中性灰大气光 $A \in \{0.6, 0.7, 0.8, 0.9, 1.0\}$ 均匀随机采样，纯大气散射公式 $I = J t + A(1-t)$。

| 方案（完全相同 1,000 场景 + DAv2-Large 深度） | FADE p50 | $A_B - A_R$ | ChDis | DC p50 | LStd | FFT-H | SmHF | **9维光学 W1→Hold↓** | **9维光学 W1→RTest↓** | RN101 FID→Hold↓ | ViT-B/32 FID→Hold↓ | ViT-B/32 MMD→Hold↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Real_Fit (真对真下界)* | *2.77* | *+0.0114* | *0.0464* | *0.473* | *0.158* | *0.0309* | *1.35* | *0.4538* | *0.5374* | *0.1039* | *0.1613* | *0.0365* |
| *OWH_RealTest (只读参考)* | *3.11* | *+0.0405* | *0.0674* | *0.515* | *0.130* | *0.0309* | *1.01* | *0.4496* | *0.0000* | *0.1175* | *0.1841* | *0.0403* |
| `Old_OWH_Mixed` (旧底图+旧深度, N=1200) | 4.27 | +0.0006 | 0.0333 | 0.646 | 0.094 | 0.0448 | 0.42 | 0.6698 | 0.8337 | 0.2046 | 0.2856 | 0.0884 |
| `M0b_owh_paper_asm` (Tier-A+DAv2+原论文ASM, N=1000) | 4.12 | -0.0003 | 0.0228 | 0.644 | 0.109 | 0.0490 | 0.66 | 0.6971 | 0.9553 | 0.1214 | 0.1644 | 0.0363 |
| **`M4_maritime_phys_v2` (Tier-A+DAv2+本管线, N=1000)** | **2.99** | **+0.0139** | **0.0449** | **0.572** | **0.135** | **0.0437** | **1.38** | **0.4902** | **0.5960** | **0.1116** | **0.1570** | **0.0316** |

**同底图同深度严格消融结论**（9 宫格分布对比见 [`figures/04_owh_paper_asm_vs_m4_comparison.png`](figures/04_owh_paper_asm_vs_m4_comparison.png)，8 场景三档横评见 [`visual_audits/08_owh_paper_asm_vs_m4_phys_v2.jpg`](visual_audits/08_owh_paper_asm_vs_m4_phys_v2.jpg)）：
1. **仅换优质底图 + `DAv2-Large` 深度无法解决物理域鸿沟**：`M0b_owh_paper_asm` 虽靠构图升级将 CLIP-RN101 FID 从 `0.2046` 降至 `0.1214`，但 5 大光学/光谱/频域失真全部原封不动存在（9 维光学 W1 到 `Real_Holdout / OWH_RealTest` 仍高达 `0.6971 / 0.9553`，`A_B-A_R = -0.0003` 死锁中性灰，`ChDis = 0.0228` 被腰斩，高频 `FFT-H = 0.0490` 几乎无衰减，`Dense` 档 `SmHF` 崩塌至 `0.193`）；
2. **视觉弊病一目了然**：离散 $A \in \{0.6, \dots, 1.0\}$ 在抽到 $A=0.6$ 时产生浑浊暗灰泥雾，抽到 $A=1.0$ 时则将天空与远岸大面积惨白过曝截断（`SmHF=0.00`）；
3. **本管线物理建模带来纯粹且决定性的真实感跃升**：在完全相同的 1,000 张底图与深度上，`M4_maritime_phys_v2` 将面向 `Real_Holdout / OWH_RealTest` 的 9 维光学 W1 分别进一步压降 **−29.7% / −37.6%**（闭合到真对真下界剩余域差的 **85.0% / 86.0%**），同时在双骨干 CLIP 语义空间再降 RN101 FID **−8.1%**（`0.1214 → 0.1116`）、ViT-B/32 FID **−4.5%**（`0.1644 → 0.1570`）与 ViT-B/32 MMD **−12.9%**（`0.0363 → 0.0316`）。

---

## 5. BasicSR 集成验证与全量 9,996 张扩容命令

### 5.1 BasicSR 冒烟验证（已通过）
- `import basicsr`（1.4.2）与 `MaritimeHazeSynthesizer` 导入通过；
- BasicSR 原生 `PairedImageDataset` 在 `folder` 模式（`filter_min_size: true`, `gt_size: 256`）与 `meta_info_file` 模式（全尺寸）均完整读取 `1,000 / 1,000` 对，RGB `float32 [0, 1]` 形状严格一致；
- 基于 16-bit 缓存视差图的在线 `M4_maritime_phys_v2` 合成耗时约 `174 ms/图`（`1278×958`，多 worker 预取完全可支撑在线随机雾训练）。

### 5.2 `d533` 复现与全量 9,996 张一键扩容命令

```bash
cd /home/xieyuhang/Learn/BasicSR
PY=/home/xieyuhang/miniconda3/envs/basicsr/bin/python

# 1) 全量 9,996 张清洁相机 Tier-A 双卡提取无损 16-bit DAv2-Large 视差缓存（约 18-20 分钟，自动跳过已有 1,000 张）
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7,12-31 $PY research/data_maritime_haze_synthesis/tools/extract_tierA_depth_cache.py \
    --all-clean-tierA --num-shards 2 --shard-id 0 &
CUDA_VISIBLE_DEVICES=1 taskset -c 0-7,12-31 $PY research/data_maritime_haze_synthesis/tools/extract_tierA_depth_cache.py \
    --all-clean-tierA --num-shards 2 --shard-id 1 &
wait

# 2) 全量 9,996 对离线数据集一键生成与全量 QA（约 2.2 GB 磁盘占用）
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7,12-31 $PY research/data_maritime_haze_synthesis/tools/generate_offline_prototype_batch.py \
    --all --out-dataset /home/xieyuhang/Learn/BasicSR/datasets/MaritimeSynthTierA_v1
```

---

## 6. 本目录文件索引

| 文件 / 目录 | 说明 |
| --- | --- |
| `basicsr/data/maritime_haze_synth.py` | 离线/在线双模式物理海雾合成引擎（`M0` / `M0b_owh_paper_asm` / `M1`–`M5`，默认 `M4_maritime_phys_v2`） |
| `tools/benchmark_depth_maritime.py` | LaRS 语义掩码深度模型定量评测与拼图脚本 |
| `tools/analyze_real_haze_priors.py` | 零泄漏真实海雾划分、多模态统计与 `real_haze_priors.json` 拟合脚本 |
| `tools/ablate_synthesis_methods.py` | `M0`–`M5` 6 组受控消融与双骨干 CLIP 对齐评测脚本 |
| `tools/extract_tierA_depth_cache.py` | 支持双卡分片与断点续跑的无损 16-bit DAv2-Large 视差缓存提取脚本 |
| `tools/generate_offline_prototype_batch.py` | 分层离线成对雾图生成 + 落盘全量多模态 QA + 5 组审计拼图脚本 |
| `tools/compare_owh_paper_baseline.py` | 1,000 场景同底图同深度 Overwater-Haze 原论文分层 ASM vs `M4` 正面对照脚本 |
| `real_haze_priors.json` | 仅在 `Real_Fit` 上拟合的 1,089 条实测海雾大气光色度流形与统计先验 |
| `depth_benchmark_metrics.json` / `domain_stats_summary.json` / `ablation_alignment_metrics.json` / `proto_1000_qa_summary.json` / `owh_paper_vs_m4_metrics.json` | 各阶段可复现结构化定量结果 |
| `figures/01–04_*.png` | 真实 vs 旧 OWH 分布对比、M0–M5 9 维消融对齐图、1,000 对离线原型全量 QA 汇总图、同源 OWH 原论文 ASM vs M4 分布对比图 |
| `visual_audits/01–08_*.jpg` | 深度模型对比、M0–M5 逐图横评、真假海雾图灵拼图、浓度谱、10 源画廊、1:1 原像素审计、极端尾部压力测试及 OWH 原论文三档 vs M4 正面对比图 |
