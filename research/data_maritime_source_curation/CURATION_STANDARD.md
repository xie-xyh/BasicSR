# 海事清晰底座与真实海雾补充数据集筛选标准规范（CURATION_STANDARD）

> **性质说明**：本文档属于**数据准备与清洗规范**（非模型训练实验），定义从多源海事目标检测、语义分割、无人艇（USV）导航与视觉跟踪数据集中构建大规模、高质量、可溯源的**清晰无雾海事底图库（`curated_clear`）**与**真实海雾补充库（`curated_real_hazy`）**的完整筛选标准、目录架构、防泄漏准则与校验流程。所有阈值均已通过三轮实测标定与视觉拼图复核，并与 `tools/dedup_and_leakcheck.py`、`tools/build_curated_views.py` 当前生效默认参数保持 100% 一致。

---

## 1. 目标图像定义与核心设计原则

### 1.1 目标清晰底图（`curated_clear`）定义
用于后续真实感海雾合成的高质量底图必须同时满足：
1. **自然拍摄的水平/近水平海事与水面视角**：涵盖海洋、近岸、港口、锚地、航道、桥梁、内河/湖泊宽水面、海平线与远/中景船舶；**严格排除**室内/船舱/干船坞、纯公路街景、竖屏网图特写、非 RGB 传感流（灰度鱼眼/紫偏振相机）、俯视卫星/航拍图与 3D 合成渲染图。
2. **白天 / 阴天 / 柔和中性光优先（非大晴天刺眼蓝天）**：
   - 将通过全部质量与构图门的清晰图进一步分层为两档，**不不可逆丢弃**，便于人工核验与按需组合：
     - **`tierA_overcast_neutral`（主力推荐档）**：白天阴天、多云或柔和中性自然光，天空不过饱和、无强刺眼直射太阳眩光与死蓝天偏置，与真实海雾发生时的光学光照环境高度一致；
     - **`tierB_bright_sunny`（晴朗备选档）**：同样清晰无雾、画质优良、非大船主导，但天空呈较亮/高饱和晴朗蓝天；独立成目录保留，供人工抽检决定是否部分合入或作为对比消融。
3. **严格无雾、无雨、非夜间**：
   - 严禁将本身已有明显雾霾的图像混入清晰底图（避免后续二次加雾时网络把残雾当作清晰 GT）；
   - 已知纯实拍雾霾源（`foggy_shipinsseg_realfog`、`owh_accv2020_natural_test`、`ots_sea_real`）**硬性禁止进入 `curated_clear`**；
   - 严禁混入夜间/极暗黄昏图、雨丝或镜头沾水滴图。
4. **非大船贴脸主导（消除 OWH 目标检测构图偏置）**：
   - 经对原有 `OWH/Mixed/train/clear`（24,381 张）全量 `YOLO11m` 体检证实，**61.8%（15,076 张）的 OWH 图片中单艘大船占比超过整幅画面 35%（42.2% 超过 45%，中位数 40.8%）**，缺少自然海天景深与远景结构。
   - 因此引入基于 `YOLO11m` 船舶检测框面积占比的硬门控（经 `BOUNDARY_ship_ratio_025_to_042.jpg` 边界视觉审计最终标定为单船 `<= 0.32`、多船并集 `<= 0.42`），拒绝“大船贴脸特写”，保留自然构图（无船纯海景、海岸线/港口/桥梁、远距小船、适度中景船舶）。
5. **综合图像质量（非单一唯分辨率）**：
   - 联合评估分辨率与画幅底线（`min_side >= 448`、`aspect_ratio ∈ [0.90, 2.60]`）、感知无参考质量（`MUSIQ >= 50.0`）、**分区块 Top-20% 锐度**（专门针对海面/天空占 70% 的平滑特征，避免整图方差误杀干净开阔海景）、曝光截断与黑/白信箱边占比。

### 1.2 真实海雾补充集（`curated_real_hazy`）定义
筛选过程中在公开海事检测/跟踪/分割数据集中发现的**天然真实有雾海事图像**不予丢弃，单独归档为真实海雾补充集：
- **`high_conf_real_hazy`**：高置信白天自然真实海雾（与 `OWH/real-test`、`OWI/train`、`OWI/val` 及 `OWH` 官方测试集**零重叠**），可直接作为真实海雾评测补充或独立外测候选；
- **`mild_hazy_review`**：轻雾/薄雾或清晰度边界样本，单独留档供人工快速复核择优保留；
- **严禁混入合成雾**：如 `Foggy ShipInsSeg` 中的合成雾子集（`fog_train`/`fog_test`）明确排除，仅采集其真实雾目录（`realfog`）；`OTS_SEA` 中合成雾子集明确排除，仅提取其清晰 GT（`OTS_SEA/clear`）与真实样例包（`OTS_SEA_real`）。

### 1.3 可溯源、可复原、可人工删改的存储原则
- **原始数据分源只读保存**：所有源数据按数据集名称独立存放于 `datasets/MaritimeSourcePool/raw_sources/<source_name>/`（已有 `OWH` 与 `OWH-ACCV2020` 直接用软链接零复制），绝不混入同一平铺目录；
- **视图目录全部采用按来源分层的相对软链接**：
  - `curated_clear/{tierA_overcast_neutral, tierB_bright_sunny, holdout_downstream_eval}/<source>/`
  - `curated_real_hazy/{high_conf_real_hazy, mild_hazy_review}/<source>/`
  - `rejected_audit/<reason>/<source>/`
- **文件名编码保留原始相对路径**（`/` 替换为 `__`），从任意一张软链接图片都能零歧义反查原始数据集、原始子目录与原始文件名；
- **零重算一键重划分**：全量每图 52 列数值特征与去重/泄漏索引持久化保存于 `manifests/all_images_audit.csv`，后续调整任一阈值仅需运行 `build_curated_views.py` 约 3 秒即可无损重建全部目录视图。

---

## 2. 多信号特征提取体系（`tools/score_source.py`）

每张候选图像在双卡 RTX 3090（严格 `taskset -c 0-7,12-31` 避开 14900K 故障核 8–11）下一次性计算五大类信号并缓存 512 维 `CLIP-RN101` 归一化嵌入：

| 类别 | 关键指标 | 物理 / 工程含义 |
|---|---|---|
| **① 文件与几何** | `readable`, `width`, `height`, `min_side`, `aspect_ratio`, `file_bytes`, `sha256_16`, `dhash64`, `black_border_frac` | 校验可读性、解析力、横屏/方图画幅、黑/白信箱边与精确/感知哈希 |
| **② 光度、天空与锐度** | `luma_mean`, `luma_std`, `dyn_range`, `very_dark_frac`, `overexp_frac`, `sky_luma_mean`, `sky_sat_mean`, `sky_b_minus_r`, `sky_overexp_frac`, `dc_mean`, `top20_sharpness`, `fade_384` | 上 30% 天空区饱和度与 B−R 区分阴天中性光 vs 大晴天蓝天；8×8 网格 Top-20% 锐度适配宽海面；统一 384px 尺度 `FADE` 跨分辨率可比 |
| **③ 目标检测（YOLO11m）** | `ship_count`, `ship_max_ratio`, `ship_union_ratio`, `non_maritime_obj_ratio`, `ship_boxes_json` | COCO `boat` 类单船最大占比与并集占比（过滤大船主导特写），陆地车辆/人物/家具占比（拦截非海事与人像自拍），保留框坐标用于可视化复核 |
| **④ 语义与天气（CLIP-RN101 + 016d）** | `p_maritime`, `p_night`, `p_rain`, `p_hazy_zs`, `p_overcast_vs_sunny`, `p_natural_hq`, `p_hazy_016d`, `p_art_016d`, `emb_rn101` | 6 轴零样本海事语义/天气/画质概率 + `016d` 诊断分（经实测 `016d` 过拟合 OWH 域，仅保留为诊断列，不参与跨源门控）；共享一次前向提取 512 维嵌入用于均值中心化去重与防泄漏 |
| **⑤ 感知质量（MUSIQ）** | `musiq`（0–100，`pyiqa`） | 综合评价模糊、压缩伪影、低质监控糊帧，打破唯分辨率局限 |

---

## 3. 最终生效七级漏斗筛选规则（Round-3 视觉核验终版）

> 以下全部阈值均为 `tools/dedup_and_leakcheck.py` 与 `tools/build_curated_views.py` 的当前生效默认参数，并已持久化至 `curation_summary.json`。

### Gate 0：传感器流隔离、可读性与几何构图
- `readable == 1`；
- 已知合成雾目录（如 `ots_sea` 合成雾）硬性剔除；
- `multiaqua_sample` 仅保留标准彩色 RGB 双目相机流（`zed`，2208×1242），剔除灰度鱼眼流（`stereo_front_left`）与偏紫原始偏振相机流（`polarization_camera`）→ `rejected_audit/non_rgb_sensor_stream/`；
- `min_side >= 448`；`aspect_ratio ∈ [0.90, 2.60]`（强制横屏或方图，消除竖屏船舶/人像网图特写）；
- `black_border_frac <= 0.35`（拦截黑/白信箱边与广告白框）。

### Gate 1：零泄漏与全库去重（均值中心化 CLIP-RN101 + 受控 dHash）
- **去各向异性均值中心化**：对全部有效海事图像 `CLIP-RN101` 嵌入减去全局均值向量 $\mu$ 并重做 $L_2$ 归一化（消除海事域锥形聚集，将随机海事对余弦 p50 从 `0.701` 降至 `-0.026`）；
- **零测试集泄漏**：与 `OWH/real-test`（500）、`OWH/{Dense,Moderate,Mist}/test/clear`（2,711）、`OWI/val`（400）的中心化余弦相似度 `>= 0.945`，或（`cos >= 0.85` 且 `dHash <= 5`）→ 一律隔离至 `rejected_audit/duplicate_or_test_leakage/`（**严禁无 CLIP 保护的裸 dHash 匹配**，防止无关平海平线阴天梯度误撞）；
- **真实海雾额外排重**：进入 `curated_real_hazy/*` 前额外排除与 `OWI/train`（1,858）的重叠，确保 100% 为新增真实海雾；
- **质量优先全库去重**：精确 `SHA256` 去重 + 质量优先（高分辨率 ≥720p、`MUSIQ` 与锐度排序）贪心近重复聚类：
  - 源内近重复（抑制固定机位 CCTV / 视频连续帧）：中心化 `cos >= 0.968` 或（`cos >= 0.940` 且 `dHash <= 8`）；
  - 跨源近重复：中心化 `cos >= 0.945` 或（`cos >= 0.940` 且 `dHash <= 5`）。

### Gate 2：纯白天排除夜间与极暗黄昏
- `p_night <= 0.45` 且 `luma_mean >= 0.20` 且 `very_dark_frac <= 0.45`，否则入 `rejected_audit/night_or_dark/`。

### Gate 3：排除雨天与镜头水滴
- `p_rain <= 0.58`，否则入 `rejected_audit/rain_or_glare/`。

### Gate 4：真实海雾分流收获（跨域不变 2D 边界 `(fade_384, p_hazy_zs)`）
- **高置信真实海雾（`high_conf_real_hazy`）**满足以下任一条件：
  - `fade_384 >= 2.15` 且 `p_hazy_zs >= 0.47`；或
  - `fade_384 >= 1.65` 且 `p_hazy_zs >= 0.55`；或
  - `fade_384 >= 3.00` 且 `p_hazy_zs >= 0.42`；
- **轻雾/边界待复核（`mild_hazy_review`）**：未达高置信但满足（`fade_384 >= 1.45` 且 `p_hazy_zs >= 0.47`）或（`p_hazy_zs >= 0.52` 且 `fade_384 >= 1.20`）或（`fade_384 >= 2.25` 且 `p_hazy_zs >= 0.38`）；
- **真实海雾子集护栏**：需满足 `p_maritime >= 0.30`（浓雾会遮挡水面纹理故略放宽）、`non_maritime_obj_ratio <= 0.25`、不与 `OWI/train` 重叠、`musiq >= 35.0`、`luma_std >= 0.035`、`ship_max_ratio <= 0.45`；
- **纯雾源硬隔离**：`foggy_shipinsseg_realfog`、`owh_accv2020_natural_test`、`ots_sea_real` 绝不流入 `curated_clear/`。

### Gate 5：清晰支线海事场景真实性
- `p_maritime >= 0.36` 且 `non_maritime_obj_ratio <= 0.25`（有效拦截草地拖车船、街头货车、室内、人像举伞自拍等），否则入 `rejected_audit/non_maritime_or_indoor/`。

### Gate 6：清晰底图去大船主导、多因子画质与严格无雾安全边界
- **去大船主导（YOLO11m）**：`ship_max_ratio <= 0.32` 且 `ship_union_ratio <= 0.42`，否则入 `rejected_audit/ship_dominated_closeup/`；
- **曝光与眩光**：`overexp_frac <= 0.25` 且 `luma_mean <= 0.86`，否则入 `rejected_audit/rain_or_glare/`；
- **多因子客观画质**：`musiq >= 50.0`、`top20_sharpness >= 0.0010`、`p_natural_hq >= 0.10`（注：仅作极端伪影兜底，避免 CLIP `p_natural_hq` 误杀清晰的 1080p 岸基/港口/USV 实拍图），否则入 `rejected_audit/low_quality_or_blur/`；
- **严格无雾安全边距（2D 边界）**：必须同时满足 `p_hazy_zs <= 0.44`、`fade_384 <= 2.05`，且在平滑海面高 FADE 区间（`fade_384 > 1.70`）额外要求 `p_hazy_zs <= 0.38`；落入残雾安全边距的样本安全转入 `curated_real_hazy/mild_hazy_review/`。

### Gate 7：下游评测隔离与阴天柔和光（Tier A）vs 晴朗蓝天（Tier B）分层
- **独立下游评测集隔离**：`lars_v1` 官方 `val` 划分（配套像素级天空/水面/障碍物/船舶掩码）中通过全部清晰门的图像，自动隔离入 `curated_clear/holdout_downstream_eval/`（100 张），不混入训练底图池；
- **光照分层**：触发以下任一条件即归入 **`curated_clear/tierB_bright_sunny`**，其余自然阴天/多云/柔和中性光图像全部进入主力池 **`curated_clear/tierA_overcast_neutral`**：
  - 高饱和蓝天：`sky_sat_mean > 0.22` 且 `sky_b_minus_r > 0.14`；或
  - 强高饱和天空：`sky_sat_mean > 0.28`；或
  - CLIP 晴朗判定：`p_overcast_vs_sunny < 0.45`；或
  - 非强阴天下的强天空过曝眩光：（`sky_overexp_frac > 0.30` 且 `p_overcast_vs_sunny < 0.65`）或 `sky_overexp_frac > 0.65`（保护纯阴天高亮度灰白天不被误归入晴天）。

---

## 4. 程序校验与视觉校验双门禁（每步必做）

1. **下载与解包校验**：核验归档完整性、解压后图像计数与目录结构，剔除 `__MACOSX` 垃圾与已知合成雾目录；验证无误后方清理大压缩包以保护磁盘余量（`d533` 始终维持 `>= 494 GB` 可用空间）。
2. **程序完整性校验（`tools/verify_curation.py` → `verification_report.json`）**：
   - 零损坏软链接；
   - `all_images_audit.csv`、`curation_summary.json` 与磁盘各软链接目录文件数 100% 精确一致；
   - 清晰池与真实海雾池零测试集泄漏、零重复 `SHA256`、零近重复标记漏网；
   - 随机抽取 200 张软链接图片实际 `cv2.imread` 解码通过。
3. **视觉校验（`tools/make_visual_audits.py` + 实际逐图人工/Agent 看图复核）**：
   - 自动生成全局 10 大分桶拼图（均匀分层随机采样）、YOLO `ship_max_ratio ∈ [0.25, 0.42]` 边界审计拼图（绿框 `<= 0.32` 保留 / 红框 `> 0.32` 拒绝）及逐数据集 `tierA` / `real_hazy` 拼图；
   - 实际逐张查看拼图核验，完成 3 轮诊断与标定直至全部分桶达到人工验收标准。
