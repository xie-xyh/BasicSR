# MaritimeSourcePool V2 多模态清洗与核验规范（Curation Standard V2）

本规范定义了在主机 `d533` 上对全部 **20 个公开海事数据源、92,501 张原始图像** 重新遍历、全量清洗与分桶落档（`datasets/MaritimeSourcePool_V2/`）的技术标准。所有规则均围绕两大下游目标制定：

1. **待加雾合成清晰底图（`clear_for_synthesis/`）**：严格排除（1）低分辨率/异常画幅；（2）雨滴/镜头水渍污损；（3）图像核心区不可去除水印或 3D CGI/画作（四周可裁水印/OSD 隔离至独立裁剪桶）；（4）本身为雾/薄雾场景；（5）强光、过曝眩光与明显不符合海雾物理常识的浓蓝晴天；（6）叠色滤镜、黑白、异常色偏、模糊与低画质；（7）船舶主体占比过大；（8）重复及近重复帧（仅保留画质最优的唯一代表）。
2. **真实有雾海事图像（`real_hazy/`）**：（1）严禁仅凭文件名或目录名判定真实有雾，必须经过内容级清晰孪生体比对、双视觉语言模型与光学雾度交叉核验，一切存疑图像隔离至 4 个专用人工复查目录；（2）剔除低分辨率、模糊、过暗与低画质；（3）仅允许无水印或四周可裁剪去除水印/OSD 的图像进入可用池，核心区不可去水印一律剔除；（4）严格去重且与官方测试集（`OWH/real-test`、`OWH` 官方测试集、`OWI/val`、`OWI/train`）零重叠。

---

## 1. 全量多模态特征体系（V1 复用 + V2 新增）

V2 在完整复用 V1 已计算的 92,501 条基础特征（`YOLO11m` 船舶检测框与占比、`CLIP-RN101` 6 轴零样本与 512d 嵌入、`MUSIQ`、`FADE_384`、天空饱和度/蓝红差、`top20_sharpness`、`dHash64`、`SHA256`）之上，对全部 **67,811 张满足基础几何条件（可读、RGB、`min_side >= 448`、`aspect_ratio in [0.85, 2.75]`）** 的图像增量提取了 4 套高辨别力信号：

### 1.1 `SigLIP-SO400M-Patch14-384` 十轴语义打分与 1152 维视觉嵌入
脚本：[`tools/score_v2_siglip.py`](tools/score_v2_siglip.py)（权重目录：`experiments/pretrained_models/siglip_so400m_384`）。

采用成对正负文本提示（pairwise sigmoid probability）消除零样本分数漂移，同时导出 L2 归一化 FP16 1152 维图像嵌入：

| 轴列名 | 评估目标 | 正提示语义（摘要） | 负提示语义（摘要） |
|---|---|---|---|
| `v2_p_maritime` | 海事/水面场景真实性 | 真实户外海面、港口、河流、船只摄影 | 室内、陆地道路、特写人像、非水域场景 |
| `v2_p_center_watermark` | 画面中部/平铺水印 | 画面中央半透明水印、股票图库平铺文字、横幅遮挡 | 画面干净无中心文字或半透明水印 |
| `v2_p_lens_dirty_rain` | 雨天与镜头水滴/水雾污损 | 镜头水滴、冷凝水雾抹痕、大雨涟漪、雨伞 | 镜头干爽清晰、无雨滴与玻璃污损 |
| `v2_p_synthetic_cgi_art` | 3D CGI / 油画 / 插画 | 3D 渲染模型、游戏截图、油画、插画、白底抠图 | 真实相机拍摄的自然海事照片 |
| `v2_p_color_filter_cast` | 浓重滤镜 / 复古 / 异常色偏 | 重度橘黄日落滤镜、黑白老照片、复古胶片、严重绿/紫偏色 | 色彩还原自然的现代彩色实拍 |
| `v2_p_harsh_sun_glare` | 强直射阳光与眩光 | 刺眼逆光太阳、强烈水面反光眩光、浓蓝高对比烈日 | 阴天、多云、柔和漫射中性光 |
| `v2_p_night_dark` | 夜间与严重欠曝 | 夜晚、黄昏极暗、夜景灯光 | 白天正常采光 |
| `v2_p_blur_lowq` | 失焦模糊与低压缩画质 | 严重运动模糊、失焦、严重马赛克或涂抹感 | 轮廓清晰、细节扎实的清晰摄影 |
| `v2_p_real_fog` | 真实海雾/江雾感知 | 真实自然海雾、能见度随距离递减、空气透视柔和 | 晴朗通透、无雾无霾 |
| `v2_p_synth_fog_fake` | 疑似伪合成雾 / PS 滤镜雾 | 均匀平铺的灰白蒙版、前景与远景等浓度雾、人工加雾痕迹 | 深度衰减自然的真实气象海雾 |

### 1.2 V2 客观光学与边框物理特征
脚本：[`tools/score_v2_physics.py`](tools/score_v2_physics.py)（全量 67,811 张，输出 `manifests/v2_physics.csv`）。

- **严格纯色/黑条边框检测（`top/bot/left/right_bar_frac`）**：逐行/逐列检测严格均匀纯色条（`std < 2.2` 且 `mean < 14` 或 `mean > 251`）或监控黑底 HUD 条（`dark_frac > 0.72` 且 `median < 20`），彻底替代 V1 中会把纯白阴天天空误计为边框的 `black_border_frac`。
- **四角白楔角检测（`corner_white_frac`）**：专用于捕获双目畸变校正残留的四角白边（仅在 `modd2_keyframes` 触发自动裁剪，避免其他来源的纯白阴天顶角误触发）。
- **真灰度/色偏 CIE Lab 物理量（`rgb_ch_diff_mean`、`rgb_ch_diff_p95`、`green_cast_idx`、`lab_a_mean`、`lab_b_mean`）**：
  - 区分**真实黑白单色图**与**天然低饱和中性灰海雾**；
  - 利用 **CIE Lab 象限物理特性**区分天然青蓝色海水（`lab_a < 0` 且 `lab_b < 0`）与异常荧光黄绿传感器白平衡偏色（如 `MODD2`：`lab_a < -9` 且 `lab_b > +1.0`）。
- **水面强眩光与高频深度物理量（`water_glint_frac`、`smooth_hf`、`airlight_bmr`）**：量化水面高光碎斑比例与雾图平滑区高频/大气光蓝红差特征。

### 1.3 内容级合成雾孪生体取证（零文件名依赖）
脚本：[`tools/detect_synth_twins_and_dedup_v2.py`](tools/detect_synth_twins_and_dedup_v2.py)。

不读取任何文件名中的 `fog` 关键词，仅基于图像视觉内容执行两阶段取证：
1. **双骨干检索**：对所有雾候选图像，使用中心化 `CLIP-RN101`（`cos >= 0.68`）与中心化 `SigLIP-384`（`cos >= 0.66`）在全量 92,501 张原图中检索 `FADE` 显著更低（`fade_twin <= fade_query - 0.45`）的清晰候选。
2. **像素级高通边缘互相关验证（`edge_ncc` + 相位相关平移 `shift`）**：在 256×256 高通去雾/去低频轮廓图上计算归一化互相关 `v2_twin_ncc` 与像素位移 `shift`：
   - **确证跨源合成雾（硬拒绝）**：`twin_ncc >= 0.87`、`shift <= 4.0 px`、`twin_src != src` 且 `twin_src != 'small_shipinsseg'`（排除 `small_shipinsseg` 中将真实雾图人为调成橘红日落滤镜的反向增强样本）→ 归入 `rejected_audit/05_synthetic_haze_confirmed/`。
   - **弱疑似孪生（送人工复查）**：`0.48 <= twin_ncc < 0.87` 的跨源匹配 → 归入 `real_hazy/manual_review_suspicious/suspect_synthetic_or_cgi/`。

实证：该纯内容检测器在零文件名依赖下捕获了 `foggy_shipinsseg_realfog` 中全部通过分辨率门控的 `*.jpg_fog.jpg` 合成雾样本（对应清图位于 `marine_obj_insseg`，`edge_ncc = 0.88–0.98`），且在 `real_hazy/` 与 `clear_for_synthesis/` 中实现了 **0 张漏网（0 / 133）**。

### 1.4 零测试集泄漏与双骨干近重复聚类
脚本：[`tools/detect_synth_twins_and_dedup_v2.py`](tools/detect_synth_twins_and_dedup_v2.py)。

先对全库 `CLIP-RN101`（512d）与 `SigLIP-384`（1152d）分别减去域均值向量并重新 L2 归一化，消除海事域锥形各向异性，再执行两项门控：

1. **零测试集泄漏**：与 5,469 张参考排除集（`OWH/real-test`、`OWH/{Dense,Moderate,Mist}/test/clear`、`OWI/val`、`OWI/train`）比对，命中 `SigLIP >= 0.915`、`RN101 >= 0.935` 或 `(max_cos >= 0.84 且 dHash <= 5)` 即打上 `v2_leak_tag`。
   - 5 个测试/验证集标签在全库硬剔除；`OWI_train` 在真实雾分支硬剔除。
2. **质量优先贪心去重（近似/重复图像只保留一张）**：
   - 先按 `quality_rank_key_v2` 降序排列（优先保留无水印、无 CGI、无脏镜、无黑边、高分辨率、高 MUSIQ、高锐度代表），再做精确 `SHA256` 去重与双骨干近重复聚类：
     - 固定机位/视频抽帧源（`wutdet_partA`、`wsodd`、`seaships7000`、`waterscenes_mini`、`shore_livecams`、`modd2_keyframes`、`mvtd_keyframes`、`lars_v1`、`foggy_shipinsseg_realfog`）同源内：`SigLIP >= 0.915` 或 `RN101 >= 0.915`（或 `-0.035` 且 `dHash <= 8`）；
     - 通用网络/多场景源同源内：`SigLIP >= 0.948` 或 `RN101 >= 0.945`（或 `-0.035` 且 `dHash <= 8`）；
     - **跨数据集来源（Round-2 收紧）**：`SigLIP >= 0.875` 或 `RN101 >= 0.895`（或 `-0.04` 且 `dHash <= 5`），彻底清除跨库搬运/微裁剪重复图（如 `lars_v1` 与 `marishipinsseg` 共享的 SMD 帧、`marine_obj_insseg/03318` 与 `marishipinsseg/IMG_6709` 等）。
3. **场景聚类 ID（`v2_scene_cluster_id`）**：在去重后的唯一代表图上以中心化 `SigLIP >= 0.860` 做并查集聚类。后续划分 `train / val / test` 时**必须按 `v2_scene_cluster_id` 整簇划分**，从源头杜绝跨划分场景泄漏。

### 1.5 船体掩码感知的 `RapidOCR` 水印/OSD 区域定位器
脚本：[`tools/score_v2_ocr.py`](tools/score_v2_ocr.py)（输出 `manifests/v2_ocr.csv`，覆盖全部 23,356 张进入下游候选的唯一图像，在所有最终保留池实现 **100.0% OCR 覆盖**）。

- **船身自然文字保护**：对非水印关键词文本框，若其与 `YOLO11m` 船只边界框的面积重叠比 `IoA >= 0.50`（如船舷上的“中国海运集团”、舷号、船名），自动忽略，避免误杀实拍船体文字；若命中明确图库/监控关键词（`dreamstime`、`shutterstock`、`nipic`、`视觉中国`、`全景`、`红动`、`图虫`、`shipspotting`、时间戳、球机 OSD 等）则不受船体掩码豁免。
- **可裁剪边缘带 vs 不可去核心区**：
  - 可裁边缘带定义：`top <= 14%`、`bottom <= 14%`、`left <= 10%`、`right <= 10%`，且加 `0.8%` 安全留白裁剪后仍满足 `min_side >= 448`、`aspect_ratio in [0.88, 2.65]`、上下合计 `<= 24%`、左右合计 `<= 20%`。
  - 全部文本框与纯色边框均落在可裁边缘带内 → `border_removable`（写入 `manifests/border_crop_plan.csv`，并保留安全坐标 `x1, y1, x2, y2`）。
  - 任意有效文本框侵入画面核心区，或命中平铺图库水印关键词（`STOCK_TILED_RE`）→ `center_unremovable`（在 Gate 4 结合词义与重复字符幻觉过滤后硬拒绝或送复查）。

---

## 2. 十级漏斗决策逻辑（Round-2 最终生效阈值）

决策实现位于 [`tools/build_curated_views_v2.py`](tools/build_curated_views_v2.py)，所有 92,501 张原图按以下严格顺序流经 10 级漏斗（每张图唯一落入 1 个叶子桶）：

| 阶段 | 门控内容 | 核心判定条件（Round-2 校准值） | 输出桶 / 去向 |
|---|---|---|---|
| **Gate 0** | 损坏、非 RGB、低分辨率与超宽黑边 | `readable != 1`；`multiaqua` 灰度/偏振流；`min_side < 448`；`ar not in [0.90, 2.60]`；V2 实心边框超限（`top/bot > 0.14` 或 `left/right > 0.10` 或 `wm_zone == border_too_large`） | `rejected_audit/01_corrupt_or_non_rgb`<br>`rejected_audit/02_low_resolution_or_aspect` |
| **Gate 1** | 测试集防泄漏与双骨干去重 | 命中 5 个官方测试/验证集泄漏标签；或 `v2_dup_type != ''`（精确 SHA256 / 同源或跨源近重复） | `rejected_audit/03_duplicate_or_test_leakage` |
| **Gate 2** | 内容级确证合成雾 | `v2_twin_clear_confirmed == 1` 且 `v2_twin_ncc >= 0.87` 且跨源（非 `small_shipinsseg`） | `rejected_audit/05_synthetic_haze_confirmed` |
| **Gate 3** | 夜间与极暗剔除 | `v2_p_night_dark >= 0.46` 或 `p_night > 0.45` 或 `luma_mean < 0.20` 或 `very_dark_frac > 0.45` | `rejected_audit/06_night_or_dark` |
| **Gate 4** | 核心区不可去水印与确证 CGI/画作 | 平铺图库水印 / 有效核心区 OCR 水印（已过滤无关键词 ASCII 重复字符幻觉）；或 `v2_p_center_watermark >= 0.68`；或 `v2_p_synthetic_cgi_art >= 0.74` | `rejected_audit/04_center_watermark_or_cgi` |
| **Gate 5** | 雨滴与镜头水雾污损 | 浓雾场景（`FADE >= 1.85 & v2_p_real_fog >= 0.65`）仅在极端脏镜（`v2_p_lens_dirty_rain >= 0.72` 或 `>= 0.62 & p_rain >= 0.52`）硬拒（中度脏镜转人工复查）；非浓雾场景 `v2_p_lens_dirty_rain >= 0.58` 或 `(>= 0.50 & p_rain >= 0.50)` 或 `p_rain >= 0.76` | `rejected_audit/07_rain_or_lens_contamination` |
| **Gate 6** | 真黑白、重滤镜与异常传感器色偏 | 真黑白（`ch_diff < 1.8 & p95 < 5.0` 或非雾图 `ch_diff < 3.0 & p95 < 8.0`）；黄绿异常色偏（`green_cast > 0.06 & lab_b > 1.0` 或 `lab_a < -10 & lab_b > 1.5` 或 `lab_a > 12`）；重度滤镜 `v2_p_color_filter_cast >= 0.82` | `rejected_audit/08_filter_bw_or_color_cast` |
| **Gate 7** | 粗粒度海事场景守卫 | `v2_p_maritime < 0.82` 或 `p_maritime < 0.28` 或 `non_maritime_obj_ratio > 0.25` | `rejected_audit/10_non_maritime_or_indoor` |
| **Gate 8** | **分支 A：真实有雾分拣与真伪复查** | 触发条件：满足有雾客观底线（`FADE >= 1.45` 且双模型雾度达标）或来自 3 个纯雾原始源（禁入清晰池）。<br>1. 严禁 `OWI_train` 重叠；<br>2. 质量底线：`MUSIQ >= 42`、`v2_p_blur_lowq < 0.74`、`luma_std >= 0.04`、`ship_max <= 0.42`；<br>3. 凡触发弱孪生/疑似合成雾/疑似 CGI、中度脏镜/模糊、微弱中心水印/近黑白监控/轻微绿偏、或雾度未达高置信核心线（`p_fog >= 0.62 & FADE >= 2.05 & p_hazy_zs >= 0.45 & p_sun < 0.32`），分别路由至 4 个专用人工复查目录；<br>4. 通过全部核验者按边缘水印状态分入 `verified_clean` 或 `verified_border_crop`。 | `real_hazy/verified_clean`<br>`real_hazy/verified_border_crop`<br>`real_hazy/manual_review_suspicious/*` |
| **Gate 9** | **分支 B：待合成清晰底图（8 条严控）** | 1. 强海事：`v2_p_maritime >= 0.87 & p_maritime >= 0.36`；<br>2. 非大船主导：`ship_max <= 0.32 & ship_union <= 0.42`；<br>3. 高画质高锐度：`MUSIQ >= 52 & top20_sharpness >= 0.0012 & v2_p_blur_lowq < 0.59 & p_natural_hq >= 0.12`；<br>4. 严格无雾安全边际：拦截 `FADE > 1.85` 或 `(FADE > 1.45 & p_fog > 0.55)` 或 `(FADE > 1.30 & p_hazy_zs > 0.46)` 或 `(p_fog > 0.72 & p_hazy_zs > 0.55)`（改送 `suspect_overcast_or_low_haze`，保护 `FADE <= 1.30` 的高清阴天图）；<br>5. 排强光眩光：`v2_p_harsh_sun_glare >= 0.44`、`water_glint > 0.018`、`sky_sat > 0.38`、`p_overcast < 0.35`、非强阴天过曝（已豁免 `p_overcast >= 0.72` 的均匀白阴天）；<br>6. 隔离 `lars_v1/val` 至下游评测集；<br>7. 轻度晴天/轻微色偏/弱水印警惕/中等船占比（`0.28–0.32`）转 `manual_review_borderline`；<br>8. 其余按边缘水印状态分入 `clean_ready` 或 `border_crop_needed`。 | `clear_for_synthesis/clean_ready`<br>`clear_for_synthesis/border_crop_needed`<br>`clear_for_synthesis/holdout_downstream_eval`<br>`clear_for_synthesis/manual_review_borderline` |

---

## 3. 边缘水印/OSD 裁剪后处理规范

`datasets/MaritimeSourcePool_V2/` 本身**全程采用相对路径软链接、零复制原始图像**，所有原件在 `datasets/MaritimeSourcePool/raw_sources/` 保持只读不变。

对于需要去除边缘水印或监控时间戳的两个可用桶（`clear_for_synthesis/border_crop_needed` 共 **460 张** + `real_hazy/verified_border_crop` 共 **323 张**，合计 **783 张**），每张图像的精确安全裁剪坐标（`x1, y1, x2, y2`）已落档在 `datasets/MaritimeSourcePool_V2/manifests/border_crop_plan.csv`，且全部 783 条几何坐标均已通过 `verify_curation_v2.py` 校验（`border_crop_invalid == 0`，裁后短边全部 `>= 440 px`）。

人工确认拼图无误后，可一键物化无水印裁剪副本（不覆盖原图）：

```bash
cd /home/xieyuhang/Learn/BasicSR
taskset -c 0-7,12-31 /home/xieyuhang/miniconda3/envs/basicsr/bin/python \
  research/data_maritime_source_curation_v2/tools/apply_border_crops.py \
  --crop-csv datasets/MaritimeSourcePool_V2/manifests/border_crop_plan.csv \
  --out-root datasets/MaritimeSourcePool_V2/cropped_materialized
```

---

## 4. 质量门禁与零泄漏验收标准

任何阈值调整重跑 `build_curated_views_v2.py` 后，必须通过以下双门禁：

1. **程序化完整性门禁（`tools/verify_curation_v2.py`）**：
   - `total_audited == total_symlinks_on_disk == 92,501`，`broken_symlinks == 0`，`count_mismatches == {}`；
   - `leak_violations == 0`、`dup_violations == 0`、`sha_dups_in_kept == 0`、`twin_violations == 0`；
   - `ocr_missing_in_kept == 0`（全部可用桶 100% 经过 OCR 水印检测）；
   - `border_crop_invalid == 0`；
   - 随机 200 张可用软链 `cv2.imread` 解码 100% 通过且分辨率 `>= 448`。
2. **视觉闭环拼图门禁（`tools/make_visual_audits_v2.py`）**：
   - 审阅全部 14 张全局分桶拼图（含 YOLO 船框蓝框、OCR 边缘水印橙框、核心区水印红框、安全裁剪绿框与全量数值标注）及分源抽检拼图，确认清晰底图无水印/无强光/无雾/无大船、真实雾池无合成雾/无 CGI/无不可去水印。
