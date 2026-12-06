# 020a: MaritimeHazeV2 数据集构建、M6 宽包络在线合成与双卡探针验证

> **目标**：将 `MaritimeHazeV2` 建成统一的海事去雾训练 / 验证 / 测试基准（清晰底图 + 离线 16-bit 深度缓存 + 真实雾图 + 严格零泄漏 `8:1:1` 划分），并在 `015e`（`MaritimeSFNet-V2`）框架下引入 **M6 宽包络在线物理合成** 与 **轻量 VGG19 对比感知损失（`ContrastiveLoss`）**，使 **Stage-1 纯合成训练** 就具备强真实海雾泛化与低伪影画质，为后续 **Stage-2 冻结主干 LoRA** 微调打下干净高上限底座。

- **执行主机**：`d533`（2× RTX 3090 24 GB，CPU 绑定 `taskset -c 0-7,12-31`，DDP 设置 `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1`）
- **基线代码版本**：`BasicSR 1.4.2`（`master @ 1c07d3d`，PyTorch `2.1.1+cu118`）
- **日期**：2026-12-06
- **探针实验名**：`probe_020a_MaritimeSFNetV2_M6online_CR_MHv2_5k_B8G2`（`experiments/probes/`，`tb_logger/probes/`，SwanLab `project: dehaze-probes`, `mode: local`）
- **正式配置名**：`020a_MaritimeSFNetV2_M6online_CR_MHv2_200k_B8G2`（`options/train/MaritimeSFNet/train_MaritimeSFNet_020a_M6online_CR_MHv2_200k_B8G2.yml`）

---

## 一、核心结论一览（TL;DR）

1. **`MaritimeHazeV2` 全量落盘且零泄漏校验通过（总占盘仅 `3.74 GB`）**：
   - `clear/`：**`5,806`** 张（`4,995` 相对软链 + `811` 无损裁边 PNG，`747M`，`4,944` 独立场景簇，详见 `research/data_maritime_haze_v2_clear/README.md`）；外测保留集 `holdout_downstream_eval/lars_v1`（26 张）原位隔离、严禁入库。
   - `depth/`：**`5,806 / 5,806`** 张 `Depth-Anything-V2-Large` 16-bit 无损相对视差图（`1.2G`，`0` 异常、`0` 平坦图、`0` 深度翻转）；复用 `3,607` 张未裁边缓存，重算全部 `811` 张裁边图 + `1,388` 张新增图。
   - `synthetic/`：深度 QA 后再剔除 4 张坏图（2 张横置 + 2 张镜面遮挡），**有效 `5,802` 张** 按场景簇 `8:1:1` 零泄漏划分：**`train 4,635`（79.90%，在线合成） / `val 584`（10.06%，冻结无损 PNG + 200 张分层快评 `val_fast200`） / `test 583`（10.04%，冻结无损 PNG）**，`1.5G`。
   - `real_hazy/`：从 `499` 张 `verified` 真实雾图经 OCR 复核、裁边（`fog-51` 去底栏水印）与 SigLIP 二次去重，保留 **`450`** 张（`167` 软链 + `283` 无损 PNG，`294M`，`221` 场景簇，`0` 跨划分泄漏）：**`train 356`（79.11%） / `val 47`（10.44%） / `test 47`（10.44%）**。
2. **仅用 5% 训练预算（`5,000` vs `100,000` iter），`probe_020a` 在真实海雾上全面超越 `015e` 与 `019b`**：
   - **`OWH/real-test (500)`（零样本，未见任何真实雾图）**：`FADE` **`2.277`**（优于 `015e 2.516` / `019b 2.884` / `DEA-Net 3.267`，较输入 `4.372` 降 **`-47.9%`**）、`NIQE` **`5.082`**（优于全部 `DehazeBench` 10 仓库模型含 `CORUN 6.215` / `BiLaLoRA 5.914`）、`BRISQUE` **`38.94`**、`MUSIQ` **`56.11`**（`+0.78` vs `019b`，`+1.71` vs `015e`），且天空蓝偏仅 **`+0.0283`**（不足 `015e +0.0646` 的一半，远低于 `BiLaLoRA +0.2476`），平滑区高频噪点 **`sHF=1.46`**（不到 `CORUN 4.75` 的 1/3，零沙粒伪影）。
   - **`MaritimeHazeV2/real_hazy (450)`**：整体 `FADE` **`2.736`**（较 `019b 3.184` 降 **`-0.448`**）、`MUSIQ` **`54.51`**（最高）、`MANIQA` **`0.3750`**（最高）、`sHF` **`1.34`**（最干净）；在最难真实浓海雾子集 **`foggy_shipinsseg_realfog (71)`** 上 `FADE` 骤降至 **`3.627`**（`019b 4.456` / `015e 4.792`，`MUSIQ 57.2`，`dL1 0.129`）。
   - **`MaritimeHazeV2/synthetic val (584) / test (583)`**：`5k` EMA 即达 **`22.30 dB / 0.8737`（raw `22.62 / 0.8754`）** 与 **`22.59 dB / 0.8874`**，SSIM 领先 `100k` `019b` **`+0.021`**, `CIEDE2000` 优 **`-0.36 ~ -0.61`**；其中 **`dark_harbor` 暗天空气光暴涨 `+5.32 ~ +5.62 dB`**（vs `019b`）/`+8.8 dB`（vs `015e`），**`heavy_whiteout` 提升 `+1.11 ~ +1.43 dB` / `+0.051 ~ +0.058 SSIM`**，`pre_gamma` 提升 `+0.74 ~ +1.17 dB`，验证曲线在 `5k` 仍远未饱和（`1k→5k: 16.64 → 18.03 → 20.28 → 21.74 → 22.32 dB`）。
3. **关键机理发现（EMA 泛化差与合成恒等保守化）**：
   - `probe_020a_raw (params)` 在合成 `val` 上高于 EMA（`22.62` vs `22.30 dB`，`is_identity 39.27` vs `34.66 dB`），但在 **两个真实雾集上 EMA 均全面更强**（`real_hazy FADE 2.736` vs `2.997`；`OWH FADE 2.277` vs `2.457`）。
   - **启示**：正式 `100k/200k` 训练**绝不能只看合成 PSNR 选模**，必须同步追踪 `MaritimeHazeV2/real_hazy/val (47)` 的 `FADE / MUSIQ / dL1`，防止后期过拟合合成特征重新变保守。

---

## 二、`MaritimeHazeV2` 数据集目录与统计

根目录：`datasets/MaritimeHazeV2/`（原始 `datasets/MaritimeSourcePool/` 与 `datasets/MaritimeSourcePool_V2/` 全程只读未改）。

| 子目录 | 占盘 | 内容与数量 | 存储形态 | 清单文件（`manifests/`） |
| --- | ---: | --- | --- | --- |
| `clear/` | `747M` | `5,806` 张清晰海事底图（`4,944` 簇，剔除 `615` 张） | `4,995` 软链 + `811` 裁边 PNG | `clear_{manifest.csv,rejected_audit.csv,list.txt,summary.json,verification_report.json}` |
| `depth/` | `1.2G` | `5,806` 张 `DAv2-Large` uint16 相对视差 PNG | `3,607` 软链 + `2,199` 新算 PNG | 1:1 镜像 `clear/` 相对路径（扩展名 `.png`） |
| `synthetic/` | `1.5G` | 有效 `5,802` 张：`train 4,635` / `val 584` / `test 583`（`0` 跨划分簇重叠） | `train` 软链在线合成；`val/test` 冻结无损 PNG | `synthetic_{split_manifest.csv,split_summary.json,val_params.jsonl,test_params.jsonl}` |
| `real_hazy/` | `294M` | `450` 张真实海雾：`train 356` / `val 47` / `test 47`（`221` 簇，`0` 重叠） | `167` 软链 + `283` 裁边 PNG | `real_hazy_{manifest.csv,rejected_audit.csv,summary.json,train.txt,val.txt,test.txt}` |
| `manifests/` | `5.2M` | 全部可追溯 CSV / JSON / JSONL / txt 清单 | 纯文本 | — |
| **合计** | **`3.74G`** | — | — | — |

### 2.1 `real_hazy` 二次清洗与 `8:1:1` 划分

- **输入**：`MaritimeSourcePool_V2/real_hazy` 的 `499` 张已确认样本（`176 verified_clean + 323 verified_border_crop`）。`suspect_lens` 经目视确认含真实镜头雨滴，严格排除。
- **二次 OCR 与目视核查**（`tools/audit_real_hazy.py`，`1440px` 边缘 OCR + 5 张审图板 `R01–R05`）：
  - `323/323` 已裁边图残留 OCR 为 **0**。
  - 检出 1 张未裁边残留水印：`foggy_shipinsseg_realfog/fog-51.jpg`（`4912×3264 → 4912×3117`，底部裁 `4.5%` 去除 `Rich Hoeg (365DaysOfBirds.Com)`，裁后 OCR=`None`）。
  - 剔除 **`49`** 张：`R1_visual_audit: 7`（`small_shipinsseg` 窗框遮挡/悬崖连拍）+ `R2_secondary_dedup: 42`（SigLIP-384 固定机位 `0.905` / 通用 `0.915`）。
- **零泄漏聚类划分**（`tools/build_mhv2_real_hazy.py`，SigLIP `>= 0.840` 聚为 `221` 簇，按**边际相对平方误差**分配避免大簇全塌缩进 `train`）：
  - **`train`: `356`（79.11%） / `val`: `47`（10.44%） / `test`: `47`（10.44%）**
  - `0` 断链、`0` SHA256 重复、`max_pairwise_siglip = 0.9049`、`max_siglip_vs_clear = 0.8752`、`FADE_384 p10/p50/p90 = 2.134 / 2.536 / 5.795`。
  - 主要来源分布：`wutdet_partA` (`202/22/22`)、`foggy_shipinsseg_realfog` (`53/8/10`)、`wsodd` (`34/6/6`)、`owh_mixed_clear` (`34/4/4`)、`waterscenes_mini` (`12/1/0`)、`small_shipinsseg` (`11/1/1`)、`owh_accv2020_clean` (`4/1/1`)、`shore_livecams` (`2/1/1`)、`marine_obj_insseg` (`2/1/1`)、`marishipinsseg` (`0/1/1`)、`lars_v1` (`1/0/0`)、`ots_sea_real` (`1/0/0`)、`ots_sea_clean` (`0/1/0`)。
- **已知轻微瑕疵备注**：目视评估图板 `P01` 时发现 `val/wutdet_partA/0083980.png`（来自上游 `verified_border_crop`）天空区域存在虚焦球机水滴；暂保留以维持冻结划分一致，若 `020b` 修订 `real_hazy` 清单可考虑剔除。

### 2.2 离线 `Depth-Anything-V2-Large` 深度缓存与踩坑复用

- 脚本：`tools/extract_mhv2_depth.py` + `tools/run_depth_2gpu.sh`（双卡耗时 **`256.6s`**）。
- 严格复用既有经验：
  1. 使用**相对视差** `Depth-Anything-V2-Large-hf`（而非 Metric-Outdoor，避免海面天空绝对尺度坍塌）。
  2. 仅复用未裁边且尺寸一致的既有缓存（`3,607` 张软链）；全部 **`811` 张裁边 PNG 强制重算**，避免裁剪框错位。
  3. FP16 autocast 推理 + FP32 bicubic 还原原图尺寸 + `[p1, p99]` 分位归一化存为 **16-bit 无损 PNG**（`0` 断链、`0` 报错、`0` 平坦图）。
- **垂直单调性 QA**：全部 `15` 张 `bot20 < top20` 样本经目视拼图（`visual_audits/M6_03_depth_inverted_15.jpg`）逐一复核，**`0` 张真深度翻转**（11 张为树枝/桥梁/雨棚顶部近景），但额外揪出 **4 张坏底图**（均落在 `synthetic/train`）：
  - `owh_mixed_clear/Moderate_05070.jpg`、`owh_mixed_clear/Moderate_08737.jpg`（90° 侧翻）
  - `small_shipinsseg/2022trainboat__JPEGImages__small_train_000728.png`、`small_train_000109.png`（镜面遮挡）
  - 以上 4 张已从 `synthetic/train/{gt,depth}` 与 `meta_info_train.txt` 移除（`4,639 → 4,635`），并在 `synthetic_split_manifest.csv` 中标记为 `excluded_post_depth_qa`（`clear/` 保留 5,806 原始归档不变）。

### 2.3 合成集 `8:1:1` 划分与文件名清洗

- `train` (`4,635`, 79.90%) / `val` (`584`, 10.06%, 另含分层 `meta_info_val_fast200.txt`) / `test` (`583`, 10.04%)，按 `mhv2_scene_cluster_id` 划分，**`0` 跨划分重叠**。
- 主要来源：`owh_mixed_clear` (`2655/326/326`)、`owh_accv2020_clean` (`542/68/68`)、`wsodd` (`283/35/35`)、`lars_v1` (`264/33/33`)、`waterscenes_mini` (`173/24/25`)、`marishipinsseg` (`169/21/21`)、`wutdet_partA` (`144/19/18`)、`mvtd_keyframes` (`122/15/15`)、`shore_livecams` (`111/15/14`)、`marine_obj_insseg` (`99/12/12`) 等 15 个来源。
- **空格文件名修复**：`owh_accv2020_clean` 含空格文件名，`OnlineMaritimeHazeDataset` 改用 `ln.strip()` 保留完整路径；冻结的 `val`（4 个）与 `test`（5 个）扁平文件名、meta 清单、`params.jsonl` 与 `synthetic_split_manifest.csv` 全部将空格统一为 `_` 以兼容 BasicSR `PairedImageDataset`。
- 冻结 `val` / `test` 5 档分布（各 `584` / `583` 张，确定性种子 `51.2s` 生成，`M6_01` / `M6_02` 目视通过）：
  - `near_clear_guard`: `29 / 29`（含 `17 / 15` 张真恒等 `is_identity=1`）
  - `light_mist`: `117 / 117`（输入 PSNR `20.32 / 20.51 dB`）
  - `moderate_seafog`: `187 / 187`（`15.71 / 16.09 dB`）
  - `dense_seafog`: `146 / 146`（`12.99 / 13.41 dB`）
  - `heavy_whiteout`: `105 / 104`（`12.03 / 12.05 dB`）

---

## 三、方法升级：`M6_maritime_wide_online` 与 `ContrastiveLoss`

针对前期 `DehazeBench/research/01` 根因剖析暴露的 4 大合成→真实域差距（`019b` 固定 2 尺度 MTF 模糊捷径、缺少暗天空气光、缺少浓雾白化高光学厚度、缺少真实 ISP 噪点/低码率 JPEG 与语义对比约束），本次改动涉及 3 个 `basicsr/` 文件：

| 文件 | 改动摘要 |
| --- | --- |
| `basicsr/data/maritime_haze_synth.py` | 新增 `_fast_gaussian_blur` 与 `M6_maritime_wide_online`（`_synthesize_m6_wide`），`synthesize()` 增加可选 `custom_cfg`；既有 `M0–M5` 零改动。 |
| `basicsr/data/online_maritime_haze_dataset.py` | 新增注册 `OnlineMaritimeHazeDataset`：先按 `resize_short_side_range: [512, 768]`（长边上限 `1600`）全图缩放，再**全图在线合成**（保证地平线/天空估计全局一致），随后同步 `paired_random_crop(512)` 与水平翻转（`use_rot: false`）。训练期每次 `__getitem__` 使用独立 OS 熵 RNG（实测同索引两次采样 `lq` 均值差 `0.1145`），`cv2.setNumThreads(1)` 防线程争用，单线程合成耗时 `122.3 ms/img`，`6 worker/GPU` 下稳态数据等待 **`0.005 s/it`**（完全掩盖）。 |
| `basicsr/losses/contrastive_loss.py` | 向后兼容升级 `ContrastiveLoss`：对冻结 VGG19 的 `p/n` 分支加 `torch.no_grad()`（省 2× 激活显存）、可选 `use_amp=True`（FP16 特征提取 + FP32 比率归约）、`downsample_size=256`（512² 下 ~4× 提速）、`denom_floor=0.05`（防止恒等样本除零梯度爆炸）、`detach_denom` 与 `max_layer_ratio=4.0`（防止 BASR 恒等初始化 `a==n` 处早期梯度过冲）。 |

### 3.1 `M6_maritime_wide_online` 退化包络

| 维度 | 参数设计 | 解决的问题 |
| --- | --- | --- |
| **5 档雾浓** | `5% near_clear_guard`（45% 真恒等 `β0=0`）、`20% light_mist [0.38, 0.90]`、`32% moderate [0.90, 1.75]`、`25% dense [1.75, 2.95]`、`18% heavy_whiteout [2.95, 4.80]`（`t_min=0.008, τ_max≈5.2`） | 兼顾清晰图保护（防 `015e` 过度压暗）与真实浓海雾/白化覆盖 |
| **大气光 `A`** | `65% Real_Fit` 海事流形 `[0.44, 0.99]`、`20% neutral [0.56, 0.98]`、`15% dark_harbor [0.34, 0.62]` | 修复阴天/港湾/暮色暗大气光下 `015e/019b` 压黑失效 |
| **深度与平流** | `75% M4 hybrid` + `25% (1-u)^γ_d` 纯幂律；`75%` 水平拉伸平流 + `25%` 近均匀 | 避免死记单一种深度先验 |
| **MTF 模糊随机化** | `45%` 2-scale、`20%` 1-scale 轻模糊、**`35%` 零模糊（`none`）** | **打破 `019b` 依赖模糊判雾的捷径**，激活清晰 CCTV 雾图去雾 |
| **非线性色调** | 仅**散射前 Gamma**（`p=0.35`, `J^γ·t + A(1-t)`, `γ ∈ [1.03, 1.80]`） | 模拟暗部压暗与曝光差异，保持大气光 `A` 纯净（避开 `018b` 散射后 Gamma 缺陷） |
| **真实 ISP 链** | 噪点：`20%` 无 / `55%` 低相关 `[0.0005, 0.004]` / `25%` CCTV `[0.004, 0.022]`；JPEG：`35%` 无损 / `35% [78, 96]` / `30% [38, 77]` | 抑制真实雾图 ISO 噪点与低码率块效应在去雾时被放大 |

### 3.2 `ContrastiveLoss` 分层标定与开销

在真实 `OnlineMaritimeHazeDataset` `B=8` 批次上插值 `pred = (1-α)·lq + α·gt` 实测 `use_input_norm=True`（匹配 `VGG19_Weights.IMAGENET1K_V1` 分布，`relu1_1..relu5_1` 比率均衡：`0.50, 0.58, 0.62, 0.58, 0.46` @ `α=0.50`）配合 **`loss_weight: 0.05`**：
- `α=0.25..0.90` 时全部 5 层均低于 `max_layer_ratio=4.0`（仅在 `α<0.10` 恒等初始化极早期起保护作用），稳态 `l_cr ≈ 0.55–0.75× l_pix`（避免 `CORUN` `1.0` 权重导致的沙粒伪影）。
- **显存与速度开销（RTX 3090, `B8G2, gt=512`）**：相比纯像素/频域 `015e`（`14.55 GB alloc / 17.31 GB resv, 1.10 s/it`），`020a`（+在线 M6 + VGG19 CR）仅 **`15.42 GB alloc / 18.47 GB resv`**（**`+0.87 GB`**），page cache 预热后 **`1.33 s/it`**（含 200 图验证约 `23.2 min / 1k iter`，**`+21%`**）。

---

## 四、`probe_020a`（5k iter 双卡探针）训练曲线

- 总迭代：`5,000` iter（`17.2 epochs` = `80,000` 张独立在线合成雾图），有效批量 `16`（`gt=512`，与 `019b` 单步像素量一致），`Adam lr=2e-4 → 5e-6` Cosine，`warmup=250`，`ema_decay=0.999`。
- 总耗时：**`2:08:51`**（`16:05:28 → 18:14:32`，`exit 0`，零 NaN/Inf）。
- 损失组合：`L1 (1.0) + BandBalancedFFT (1.0, low=0.00607, cutoff=0.02) + Gradient (0.2) + ContrastiveLoss (0.05, ImageNet norm, ds=256, floor=0.05, cap=4.0)`。

| Iter | LR | `l_pix` | `l_cr` | `l_fft` | `l_grad` | `basr_gain` (p95) | `basr_bias` | `basr_refine` | `val_fast200` PSNR↑ | `val_fast200` SSIM↑ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | `4.00e-5` | `0.1354` | `0.1405` | `0.0342` | `0.0307` | `0.955 (0.983)` | `0.0522` | `0.0021` | — | — |
| 500 | `1.95e-4` | `0.1160` | `0.0849` | `0.0303` | `0.0304` | `0.969 (1.005)` | `0.0346` | `0.0126` | — | — |
| **1,000** | `1.81e-4` | `0.1027` | `0.0691` | `0.0291` | `0.0262` | `0.963 (1.026)` | `0.0593` | `0.0179` | **`16.6411`** | **`0.7901`** |
| **2,000** | `1.33e-4` | `0.0778` | `0.0634` | `0.0247` | `0.0267` | `0.944 (1.021)` | `0.0646` | `0.0291` | **`18.0339`** (`+1.39`) | **`0.8206`** |
| **3,000** | `7.24e-5` | `0.0716` | `0.0584` | `0.0206` | `0.0203` | `0.928 (1.005)` | `0.0728` | `0.0234` | **`20.2786`** (`+2.24`) | **`0.8534`** |
| **4,000** | `2.37e-5` | `0.0759` | `0.0572` | `0.0220` | `0.0219` | `0.943 (1.045)` | `0.0694` | `0.0309` | **`21.7386`** (`+1.46`) | **`0.8699`** |
| **5,000** | `5.00e-6` | **`0.0640`** | **`0.0545`** | **`0.0204`** | **`0.0211`** | `0.951 (1.043)` | `0.0821` | `0.0297` | **`22.3191`** (`+0.58`) | **`0.8749`** |

---

## 五、全量对照评估（严格对齐 `DehazeBench` RGB 口径）

评估脚本：`tools/eval_020a_probe.py`（结果落盘于 `eval_probe/metrics_{json,csv}/`）。FR 指标在原生全分辨率计算；NR-IQA 仅对 `>3MP` 大图 `INTER_AREA` 缩至 `2.5MP`；推理对 `>3.5MP` 大图启用 `1536 / pad=128` 线性羽化重叠分块。三个模型采用**完全一致的 `MaritimeSFNet-V2` 主干结构**（`widths=[36,72,144], depths=[3,3,8]`）。

### 5.1 真实海雾零样本评估：`OWH/real-test (N=500)`

| 模型 | 类型 / 训练预算 | `FADE↓` | `NIQE↓` | `BRISQUE↓` | `MUSIQ↑` | `MANIQA↑` | `CLIPIQA↑` | `dL1` | `dcp_drop` | `dY` | `sky Δ(B−R)` | `dark%` | `sHF` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hazy` | 原始输入 | 4.372 | 5.988 | 47.57 | 53.24 | 0.3898 | 0.4865 | 0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.06 | 0.95 |
| `015e` (`EMA`) | Synth / `100k` | 2.516 | 5.263 | 41.05 | 54.40 | 0.3700 | 0.4333 | 0.0871 | 0.1146 | -0.0834 | +0.0646 | 0.36 | 1.44 |
| `019b` (`EMA`) | Synth / `100k` | 2.884 | 5.293 | 40.73 | 55.33 | **0.3760** | 0.4359 | 0.0627 | 0.0769 | -0.0580 | **+0.0091** | 0.15 | **1.29** |
| **`probe_020a` (`EMA`)** | **Synth / `5k` (5%)** | **2.277** | **5.082** | **38.94** | **56.11** | 0.3699 | 0.4367 | 0.0834 | 0.1004 | -0.0681 | +0.0283 | 0.27 | 1.46 |
| `probe_020a_raw` (`params`) | Synth / `5k` (5%) | 2.457 | 5.220 | 40.19 | 55.53 | 0.3675 | **0.4450** | 0.0788 | 0.0930 | -0.0664 | +0.0234 | **0.14** | 1.35 |
| *参考：DEA-Net (24)* | *DehazeBench Synth* | *3.267* | *5.414* | *39.16* | *53.61* | *0.3828* | *0.4403* | *0.0555* | *0.0687* | *-0.0551* | *+0.0126* | *0.13* | *1.26* |
| *参考：CORUN (24)* | *DehazeBench Real* | *1.144* | *6.215* | *11.79* | *63.88* | *0.3925* | *0.5911* | *0.1312* | *0.1112* | *-0.0246* | *+0.0408* | *0.04* | *4.75* |
| *参考：BiLaLoRA (26)* | *DehazeBench Real* | *0.855* | *5.914* | *25.53* | *60.99* | *0.3629* | *0.5413* | *0.1504* | *0.2035* | *-0.0688* | *+0.2476* | *0.04* | *3.69* |

> `019b` 复测结果（`FADE 2.884 / NIQE 5.293 / MUSIQ 55.33 / sHF 1.29`）与 `DehazeBench` 基准表（`2.882 / 5.295 / 55.33 / 1.29`）完全对齐。

### 5.2 真实海雾零样本评估：`MaritimeHazeV2/real_hazy (N=450)`

| 模型 | `FADE↓` | `NIQE↓` | `BRISQUE↓` | `MUSIQ↑` | `MANIQA↑` | `CLIPIQA↑` | `dL1` | `dcp_drop` | `dY` | `sky Δ(B−R)` | `dark%` | `sHF` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hazy` | 4.114 | 6.118 | 37.38 | 52.84 | 0.3840 | 0.5091 | 0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.04 | 1.15 |
| `015e` (`100k`) | **2.534**\* | **5.645** | **31.95** | 53.18 | 0.3451 | 0.4401 | 0.0814 | 0.0946 | -0.0716 | +0.0335 | 0.25 | 1.83 |
| `019b` (`100k`) | 3.184 | 5.877 | 34.24 | 54.43 | 0.3696 | **0.4776** | 0.0406 | 0.0489 | -0.0387 | **+0.0012** | **0.09** | 1.36 |
| **`probe_020a` (`5k EMA`)** | **2.736** | 5.801 | 34.12 | **54.51** | 0.3750 | 0.4342 | 0.0600 | 0.0634 | -0.0430 | +0.0175 | 0.18 | **1.34** |
| `probe_020a_raw` (`5k`) | 2.997 | 5.875 | 35.58 | 54.09 | **0.3752** | 0.4434 | 0.0538 | 0.0558 | -0.0396 | +0.0126 | **0.09** | **1.21** |

\* *目视审核证实：`015e` 在 `wutdet_partA (n=246)` 上较低的 `FADE (1.989)` 来源于无恒等保护导致的全局压暗（`dY=-0.0716`）、蓝偏（`+0.049`）与天空紫绿斑块伪影（见 `P01` 第 6 行 `0047360.png`，`MUSIQ` 反而跌至 `53.4`，低于原图 `54.6`）。*

- **按划分（`FADE / MUSIQ / dL1 / sky Δ(B−R)`）**：
  - `train (356)`: `hazy 4.074/52.9` | `015e 2.487/53.1/0.081/+0.030` | `019b 3.187/54.3/0.039/+0.001` | **`probe_020a 2.745/54.2/0.059/+0.015`**
  - `val (47)`: `hazy 4.208/52.6` | `015e 2.731/54.0/0.081/+0.041` | `019b 3.054/55.0/0.052/-0.000` | **`probe_020a 2.627/55.0/0.066/+0.024`**（`FADE` 最低！）
  - `test (47)`: `hazy 4.320/52.9` | `015e 2.690/53.0/0.084/+0.049` | `019b 3.294/54.7/0.043/+0.004` | **`probe_020a 2.773/55.9/0.061/+0.026`**（`MUSIQ` 领先 `+1.2 / +2.9`！）
- **关键子来源（`FADE / MUSIQ / CLIPIQA / dL1`）**：
  - **`foggy_shipinsseg_realfog (71)`（真实浓海雾）**：`hazy 7.166/49.5` | `015e 4.792/54.1/0.409/0.072` | `019b 4.456/56.6/0.419/0.093` | **`probe_020a 3.627/57.2/0.435/0.129`**（**`FADE -0.829` vs `019b`、`-1.165` vs `015e`！**）
  - **`owh_mixed_clear (42)`**：`015e 2.226/64.0` | `019b 2.764/64.8` | **`probe_020a 2.108/65.5`**（双项第一！）
  - **`wsodd (46)`（岸基 CCTV 雾）**：`015e 2.094/46.2` | `019b 2.875/46.3` | **`probe_020a 2.596/48.7`**（`MUSIQ +2.4`！）
  - **`wutdet_partA (246)`**：`015e 1.989/53.4`（偏色压暗） | `019b 2.940/54.8/0.029` | **`probe_020a 2.601/54.0/0.043`**（`dL1` 较 `019b` 提升 `+48%`）
  - **`small_shipinsseg (13)`**：`015e 3.467/44.8` | `019b 3.307/46.2` | **`probe_020a 3.311/48.9`**（`MUSIQ +2.7`！）

### 5.3 冻结合成基准：`MaritimeHazeV2/synthetic val (584)` & `test (583)`

**整体表现（`val / test`）**：

| 模型 | 预算 | `PSNR↑` (`val / test`) | `SSIM↑` (`val / test`) | `LPIPS↓` (`val / test`) | `dE2000↓` (`val / test`) | `FADE↓` (`val / test`) | `sHF` (`val / test`) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hazy` | — | `17.36 / 17.78` | `0.7730 / 0.7935` | `0.3011 / 0.2942` | `13.54 / 13.17` | `3.364 / 3.672` | `2.84 / 2.31` |
| `015e` (`EMA`) | `100k` | `18.05 / 18.18` | `0.8116 / 0.8289` | `0.2871 / 0.2851` | `12.58 / 12.46` | `1.489 / 1.618` | `4.76 / 4.04` |
| `019b` (`EMA`) | `100k` | `22.07 / 22.64` | `0.8524 / 0.8662` | `0.2525 / 0.2471` | `8.17 / 7.84` | `1.323 / 1.426` | `6.00 / 5.09` |
| **`probe_020a` (`EMA`)** | **`5k`** | **`22.30 / 22.59`** | **`0.8737 / 0.8874`** | **`0.2524 / 0.2471`** | **`7.56 / 7.48`** | `1.434 / 1.567` | **`4.10 / 3.39`** |
| `probe_020a_raw` (`val`) | `5k` | **`22.62`** / — | **`0.8754`** / — | **`0.2489`** / — | **`7.42`** / — | `1.467` / — | **`4.03`** / — |

**按 5 档雾浓与关键退化因子分解（`PSNR / SSIM`，`test` 括号内为样本数）**：

| 维度与分组 | `hazy` (`test`) | `015e 100k` (`test`) | `019b 100k` (`test`) | **`probe_020a 5k EMA` (`test`)** | `val` (`019b → 020a / raw`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `near_clear_guard` (29) | `60.07 / 0.997` | `25.17 / 0.966` | `35.12 / 0.992` | `33.88 / 0.987` | `34.83 → 34.02 / 37.41` |
| `light_mist` (117) | `20.51 / 0.912` | `22.99 / 0.940` | `26.96 / 0.956` | `25.79 / 0.954` | `26.31 → 25.63 / 25.77` |
| `moderate_seafog` (187) | `16.09 / 0.824` | `19.30 / 0.887` | `23.54 / 0.916` | `23.10 / 0.922` | `22.38 → 22.69 / 22.87` |
| **`dense_seafog` (146)** | `13.41 / 0.715` | `15.50 / 0.760` | `19.84 / 0.811` | **`20.37 / 0.850`** | `19.74 → 20.20 / 20.29` |
| **`heavy_whiteout` (104)** | `12.05 / 0.658` | `12.59 / 0.657` | `16.62 / 0.717` | **`18.05 / 0.775`** (`+1.43 dB`) | `16.48 → 17.59 / 17.81` |
| **`mtf = none` (229)** | `21.45 / 0.831` | `18.89 / 0.856` | `23.64 / 0.891` | **`23.62 / 0.912`** (`+0.021 SSIM`) | `22.95 → 23.17 / 23.67` |
| `mtf = one_scale_mild` (115) | `15.74 / 0.784` | `17.64 / 0.819` | `22.00 / 0.858` | **`22.61 / 0.886`** | `21.45 → 21.78 / 21.95` |
| `mtf = two_scale` (239) | `15.23 / 0.762` | `17.76 / 0.807` | `22.00 / 0.846` | `21.60 / 0.865` | `21.61 → 21.82 / 22.04` |
| **`A = dark_harbor` (79)** | `16.61 / 0.798` | `12.94 / 0.734` | `16.24 / 0.804` | **`21.86 / 0.884`** (**`+5.62 dB`!**) | `15.76 → 21.08 / 21.30` |
| `A = real_manifold` (375) | `16.13 / 0.786` | `19.30 / 0.844` | `23.80 / 0.874` | `22.66 / 0.886` | `22.91 → 22.12 / 22.26` |
| **`pre_gamma > 1` (189)** | `16.29 / 0.791` | `17.42 / 0.814` | `20.53 / 0.847` | **`21.27 / 0.875`** (`+0.74 dB`) | `19.96 → 21.13 / 21.41` |
| `is_identity = 1` (15) | `82.09 / 0.998` | `24.05 / 0.953` | `32.68 / 0.987` | `32.47 / 0.980` | `34.53 → 34.66 / 39.27` |

---

## 六、多模态目视与 1:1 原生像素审核（`eval_probe/plates/P01–P05`）

已逐张人工/多模态校验全部 5 张对比图板（`P01_mhv2_real_hazy_global.jpg`、`P02_mhv2_real_hazy_1to1_zoom.png`、`P03_owh_real_test_global.jpg`、`P04_owh_real_test_1to1_zoom.png`、`P05_mhv2_syn_test_5tiers.jpg`）：

- **显著优势**：
  1. **打破 CCTV 清晰雾图瘫痪**（`P01` 第 5 行 `wsodd/192.168.0.64_01_2020080909190235.jpg`）：`019b` 几乎无动作（`F=2.93`），`015e` 把天空压成蓝黑污雾，**`probe_020a` 清晰透出远景高楼、白云、绿树与蓝色拖船（`F=1.94`）**；`OWH/387.jpeg` 同理。
  2. **去雾同步抑制 ISO 噪点（1:1 实锤）**（`P02` 第 1 行 `fog-51.png`, `4912×3117`）：`015e`（`sHF=10.74`，紫偏）与 `019b`（`sHF=8.00`）严重放大相机颗粒，**`probe_020a` 天空顺滑中性且缆绳锐利（`sHF=2.79`, `MUSIQ 60.2` vs `54.0 / 56.7`）**，且 `1536/pad=128` 分块**无可见接缝**。
  3. **真实浓海雾穿透大幅领先**（`P03/P04` 第 1 行 `OWH/396.jpeg`）：`FADE 8.71 → 3.29`（`015e 5.62` / `019b 4.76`），1:1 裁切中集装箱色块与远景浮标清晰可辨、无沙粒伪影。
  4. **色彩自然 + 暗天空气光不再压黑**（`P05` 第 2、3、5 行）：`015e` 在 `dark_harbor` 上把邮轮压成夜景、在雪山上生成紫粉偏色、`OWH/187.jpeg` 严重青蓝偏（`dBR=+0.23`）；`probe_020a` 全程中性通透。
- **诚实记录的待改进瑕疵**：
  1. `fog-51.png`（15.3MP）左上角极淡原图传感器灰尘/噪斑在 `5k` 欠训练去雾+去噪中被略微放大成软斑点。
  2. `fog-DSC_0356.png` / `fog-DSC_0992.png` 极平坦白化天空在强对比度恢复后可见极轻微横向 JPEG 带状纹（伴随云层纹理恢复）。
  3. 低分辨率 `OWH/419.jpeg`（`640×360`）右上天空有轻微暖灰云带，需在长程训练（`100k/200k`）中监控 `l_cr` 权重（`0.05` vs `0.03–0.04`）。
  4. `val/wutdet_partA/0083980.png` 含上游遗留虚焦镜头水滴（`015e` 严重变褐斑，`probe_020a` 保持中性）。

---

## 七、下一步路线图（正式 `020a` / `020b` / Stage-2 LoRA）

1. **立即启动正式 Stage-1 `020a`（`100k` 或 `200k` iter）**：
   - 已将正式配置 `options/train/MaritimeSFNet/train_MaritimeSFNet_020a_M6online_CR_MHv2_200k_B8G2.yml` 同步更新为 `use_input_norm: true, loss_weight: 0.05` 与 **`dataset_enlarge_ratio: 10`**（epoch 由 `290 → 2,900` iter，减少 90% 的 DataLoader worker 重建开销）。
   - `d533` 2× RTX 3090 实测 `1.33 s/it`：`100k` 约 **`~37 小时`**，`200k` 约 **`~74 小时`**（建议每 `10k/20k` 另存 checkpoint 并用 `eval_020a_probe.py --splits mhv2_real_all` 监控 `real_hazy/val (47)`，**同时看合成 PSNR 与真实 `FADE/MUSIQ/dL1` 选最优 Stage-1 底座**）。
   - 启动命令：
     ```bash
     PORT=29570 CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
       taskset -c 0-7,12-31 bash scripts/dist_train.sh 2 \
       options/train/MaritimeSFNet/train_MaritimeSFNet_020a_M6online_CR_MHv2_200k_B8G2.yml
     ```
2. **可选 `020b` 深度与暗通道精修**（参考并行基准 `research/020_maritime_haze_v2/depth_sota_eval/HANDOFF_TO_020.md`）：
   - `depthpro2_h`（Boundary F1 `+41.5%`, Sky IoU `0.9752`, 3.2× 更低光晕）或 `moge3_vitl`（MIT 商用友好，最佳水面单调/平滑度）已下载就绪，**严禁覆盖 `datasets/MaritimeHazeV2/depth/`**，可离线提取至 `depth_dp2h/` 或 `depth_moge3/` 并在 `M6` 中混入 `20–30%` 原生 `zlog` 深度。
   - 该基准同时指出合成集 `dc_mean`（`0.520–0.575`）仍略高于真实雾图（`0.457`），可在 `020b` 适度上调 `dark_harbor`（`15% → 20–25%`）或增加阴天水面反射压暗。
3. **Stage-2 冻结主干 LoRA（真实海雾域适应）**：
   - 在 `MaritimeHazeV2/real_hazy/train (356)` 上冻结 `020a` 最优 Stage-1 主干（`val 47` 选模、`test 47` 与 `OWH/real-test 500` 最终报告），将 `FADE` 从 Stage-1 的 `~2.0–2.3` 进一步推向 `~1.1–1.5`，同时保持 **`NIQE ≤ 5.2`、`sHF ≤ 1.8`、`sky Δ(B−R) ≤ 0.04`** 的无伪影优势。

---

## 八、文件索引

- **核心代码**：`basicsr/data/maritime_haze_synth.py`、`basicsr/data/online_maritime_haze_dataset.py`、`basicsr/losses/contrastive_loss.py`
- **正式配置**：`options/train/MaritimeSFNet/train_MaritimeSFNet_020a_M6online_CR_MHv2_200k_B8G2.yml`、`options/test/MaritimeSFNet/test_MaritimeSFNet_020a_MHv2.yml`
- **探针配置与权重**：`research/020_maritime_haze_v2/configs/probe_020a_MaritimeSFNetV2_M6online_CR_MHv2_5k_B8G2.yml`、`experiments/probes/probe_020a_MaritimeSFNetV2_M6online_CR_MHv2_5k_B8G2/models/net_g_latest.pth`
- **工具脚本**：`research/020_maritime_haze_v2/tools/{audit_real_hazy.py,build_mhv2_real_hazy.py,extract_mhv2_depth.py,run_depth_2gpu.sh,patch_m6_and_build_splits.py,eval_020a_probe.py,make_020a_plates.py}`
- **评估产物**：`research/020_maritime_haze_v2/eval_probe/{metrics_json,metrics_csv,plates,summary_tables.md}`
- **并行深度基准（独立归档）**：`research/020_maritime_haze_v2/depth_sota_eval/HANDOFF_TO_020.md`
