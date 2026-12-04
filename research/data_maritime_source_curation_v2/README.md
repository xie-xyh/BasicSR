# MaritimeSourcePool V2 全量重洗报告与人工复查手册

> **目录性质说明**：本目录记录的是对主机 `d533` 上全部 **20 个海事源、92,501 张原始图像** 的 **V2 多模态重新遍历、清洗分桶、视觉闭环标定与双门禁验收工程**（非模型训练实验，不占用正式实验编号）。数据成果以零复制相对软链接落档于 `d533:/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2/`，与 V1 (`datasets/MaritimeSourcePool/`) 独立并存，不改动任何只读原图。
>
> 完整信号定义、公式与门控参数表见 [CURATION_STANDARD_V2.md](CURATION_STANDARD_V2.md)。

---

## 1. 核心产出总览与 V1 → V2 关键改进

V2 针对 V1 审计暴露的 5 个核心痛点（图库水印漏网、`foggy_shipinsseg` 混入合成雾 `*_fog.jpg`、固定机位近重复率高达 **52.3%**、镜头雨滴/色偏/强光过滤不够精细、缺乏人工复查隔离桶），引入 **`SigLIP-SO400M-384` 十轴语义 + V2 客观光学物理 + 零文件名依赖的内容级孪生体取证 + 船体感知 `RapidOCR` 水印定位 + 双骨干跨源去重**，经两轮视觉闭环标定后结果如下：

### 1.1 全局分桶汇总（总计 92,501 张，100% 账实一致）

| 一级域 | 子目录（`datasets/MaritimeSourcePool_V2/` 下） | 最终数量 | 场景聚类数 | 核心定位与使用建议 |
|---|---|---:|---:|---|
| **待合成清晰底图** | `clear_for_synthesis/clean_ready/<source>/` | **2,688** | 2,365（两桶合计） | **立即可用主力底图**：无水印/无 OSD、无雾、柔和光/阴天、非大船主导、高画质高锐度、已去重，可直接送入加雾合成 |
| **待合成清晰底图** | `clear_for_synthesis/border_crop_needed/<source>/` | **460** | 同上 | **裁边后即可用底图**：仅四周存在可去除图库底条/监控时间戳，按 `manifests/border_crop_plan.csv` 裁边后可与 `clean_ready` 合并（合计 **3,148 张** 高纯底图） |
| **待合成清晰底图** | `clear_for_synthesis/holdout_downstream_eval/lars_v1/` | **26** | — | `LaRS v1 val` 干净海景隔离集（配像素级天空/水面/船掩码），**严禁混入合成训练**，专供下游语义分割/检测外测 |
| **待合成清晰底图** | `clear_for_synthesis/manual_review_borderline/<source>/` | **3,273** | — | **边界待人工确认清晰池**：通过了所有硬性排错，但在光照偏晴（1,554）、中等船占比 0.28–0.32（497）、弱水印/脏镜/CGI 警惕（373）或轻微色偏（185）处落入边界带，供按需扩充底图 |
| **真实有雾图像** | `real_hazy/verified_clean/<source>/` | **176** | 234（两桶合计） | **立即可用高纯真实海雾**：内容级核验非合成、无水印/无 OSD、高雾度高画质、零测试集重叠、已严格去重 |
| **真实有雾图像** | `real_hazy/verified_border_crop/<source>/` | **323** | 同上 | **裁边后即可用真实海雾**：高置信真实海雾，仅四周含监控时间戳或图库底条，按 `border_crop_plan.csv` 裁边后与 `verified_clean` 合并（合计 **499 张** 高置信真实雾） |
| **真实有雾（人工复查）** | `real_hazy/manual_review_suspicious/suspect_synthetic_or_cgi/` | **90** | — | 疑似合成雾 / 弱清晰孪生 / PS 叠加雾 / 疑似 CGI，**不得直接混入真实雾**，需逐图确认 |
| **真实有雾（人工复查）** | `real_hazy/manual_review_suspicious/suspect_lens_smudge_or_blur/` | **148** | — | 疑似镜头冷凝水雾抹痕、轻度雨滴或偏软失焦，需人工甄别真海雾 vs 脏镜 |
| **真实有雾（人工复查）** | `real_hazy/manual_review_suspicious/suspect_watermark_or_color_cast/` | **158** | — | 疑似画面中部淡半透明水印、近黑白监控摄像头或轻微绿偏色，需人工剔除瑕疵后择优 |
| **真实有雾（人工复查）** | `real_hazy/manual_review_suspicious/suspect_overcast_or_low_haze/` | **2,852** | — | 轻雾/薄雾与阴天灰蒙过渡带（含 1,191 张弱雾候选 + 1,601 张为保证清晰底图纯度而拦截的微雾图 + 60 张纯雾源弱雾图），可从中手工挑出轻雾样本 |
| **已审计拒绝池** | `rejected_audit/01_corrupt_or_non_rgb/` ～ `12_ship_dominated_closeup/` | **82,307** | — | 按 12 类拒绝原因独立留档（全部可追溯、3 秒重划分召回），详见第 2 节目录树 |

### 1.2 V1 vs V2 关键质量指标实测对比

| 核验维度 | V1 (`MaritimeSourcePool`) | V2 (`MaritimeSourcePool_V2`) | 改进幅度 / 验证依据 |
|---|---:|---:|---|
| 池内近重复率（中心化 `SigLIP >= 0.92`） | 52.3%（旧 `MaritimeHaze` 实测） | **0.92%**（清晰可用池）/ **0.60%**（真实雾可用池） | **近重复率下降约 57 倍**；`>= 0.95` 为 **0 张（0.00%）** |
| 跨数据源重复/搬运图（`SigLIP >= 0.875`） | 存在多组跨库重复（如 `LaRS`↔`MariShip`、`marine_obj`↔`MariShip`） | **0 张（0.00%）** | 跨源阈值收紧至 `0.875`，全量清除 |
| `*_fog.jpg` 合成雾混入真实雾池 | 存在混入风险（未做内容孪生匹配） | **0 / 133 张（0.00%）** | 纯内容高通边缘 NCC 零文件名依赖全量拦截 |
| 水印处理机制 | 仅按数据集目录口头提醒，无单图检测 | **100.0% 保留图经 `RapidOCR` + `SigLIP` 核验** | 自动拆分无水印池 / 四周可裁池（783 张精确坐标）/ 中部水印硬拒池（579 张） |
| 官方测试集与 `OWI` 零泄漏 | 通过（单骨干 RN101） | **通过（双骨干 SigLIP-384 + RN101 + 守卫 dHash）** | `leak_violations = 0` |
| 场景级防泄漏分簇 ID | 无 | 全量唯一图均配 **`v2_scene_cluster_id`**（`SigLIP >= 0.860`） | 保障后续 `train/val/test` 零场景重叠 |

---

## 2. `datasets/MaritimeSourcePool_V2/` 完整目录结构与文件夹含义

```text
/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2/
├── clear_for_synthesis/                       # 【待加雾合成清晰底图】
│   ├── clean_ready/<source>/                  #   2,688 张：无水印、无雾、柔光、非大船、高画质，直接可用
│   ├── border_crop_needed/<source>/           #     460 张：仅边缘含可裁水印/OSD，裁边后即可用
│   ├── holdout_downstream_eval/lars_v1/       #      26 张：LaRS val 带掩码外测保留集（严禁入训练）
│   └── manual_review_borderline/<source>/     #   3,273 张：边界清晰样本（偏晴/中船/轻微警惕），人工按需择优
│
├── real_hazy/                                 # 【真实有雾海事图像】
│   ├── verified_clean/<source>/               #     176 张：高置信真实海雾，无水印/无OSD，直接可用
│   ├── verified_border_crop/<source>/         #     323 张：高置信真实海雾，裁去四周OSD/水印后即可用
│   └── manual_review_suspicious/              #   【存疑真实雾人工复查区：合计 3,248 张】
│       ├── suspect_synthetic_or_cgi/<source>/ #      90 张：疑似合成雾、PS雾或CGI，重点查真伪
│       ├── suspect_lens_smudge_or_blur/<src>/ #     148 张：疑似镜头水雾污损、轻雨或失焦模糊
│       ├── suspect_watermark_or_color_cast/   #     158 张：疑似淡中心水印、近黑白监控或轻绿偏色
│       └── suspect_overcast_or_low_haze/      #   2,852 张：轻雾/薄雾或浓阴天过渡带，择优挑轻雾
│
├── rejected_audit/                            # 【12 类已审计拒绝池：合计 82,307 张，全量软链可追溯】
│   ├── 01_corrupt_or_non_rgb/<source>/        #      55 张：损坏图或 multiaqua 灰度鱼眼/偏振流
│   ├── 02_low_resolution_or_aspect/<source>/  #  26,110 张：短边 <448px、竖屏/超宽画幅或实心宽边框
│   ├── 03_duplicate_or_test_leakage/<source>/ #  31,058 张：精确重复、同源/跨源近重复、测试集/OWI 重叠
│   ├── 04_center_watermark_or_cgi/<source>/   #     579 张：OCR 确证中部/平铺水印、SigLIP 强水印或 3D CGI/画作
│   ├── 05_synthetic_haze_confirmed/<source>/  #       6 张：内容级跨源清晰孪生体确证的合成雾（其余127张已在前两门被拦截）
│   ├── 06_night_or_dark/<source>/             #     710 张：夜间、极暗或严重欠曝
│   ├── 07_rain_or_lens_contamination/<source>/#     794 张：雨天涟漪、打伞、镜头水滴与明显污损
│   ├── 08_filter_bw_or_color_cast/<source>/   #     847 张：真黑白单色、重度日落/复古滤镜、黄绿传感偏色
│   ├── 09_low_quality_or_blur/<source>/       #   1,905 张：低 MUSIQ、低锐度或明显失焦/涂抹
│   ├── 10_non_maritime_or_indoor/<source>/    #   2,292 张：陆地、室内、近景人像或非水面场景
│   ├── 11_harsh_sunlight_or_glare/<source>/   #   4,007 张：强直射阳光、刺眼水面眩光、浓蓝烈日晴天
│   └── 12_ship_dominated_closeup/<source>/    #  13,944 张：船舶占比过大（清晰池单船 >0.32 / 并集 >0.42；雾池 >0.42）
│
└── manifests/                                 # 【全量特征缓存、裁剪方案与路径清单】
    ├── siglip_shards/                         #   67,811 张 SigLIP-SO400M-384 十轴分数 + 1152d FP16 嵌入
    ├── ref_cache/ref_siglip384.npy            #   5,469 张参考测试排除集 SigLIP 嵌入缓存
    ├── v2_physics.csv                         #   67,811 张 V2 客观光学、色偏、边框与眩光特征
    ├── v2_merged_dedup.csv                    #   92,501 行 V1+V2 合并特征 + 孪生体/泄漏/去重/场景聚类总表
    ├── v2_ocr.csv                             #   23,356 行 YOLO 感知 RapidOCR 水印框与裁剪比例
    ├── all_images_audit_v2.csv                #   92,501 行最终总账（含每张图的最终桶、主原因与复查说明）
    ├── border_crop_plan.csv                   #      783 行精确安全裁剪坐标（x1, y1, x2, y2）
    ├── curation_v2_summary.json               #   阈值与逐源分桶统计（已同步副本至本目录）
    └── {clear_*,real_hazy_*}.txt              #   10 个核心保留/复查桶的相对路径列表
```

---

## 3. 全部 20 个海事数据源分桶明细（Round-2 实测）

数据严格取自 [`curation_v2_summary.json`](curation_v2_summary.json)：

| 数据源（`source`） | 总计 | 清晰直用 | 清晰裁边 | 下游隔离 | 清晰复查 | 真雾直用 | 真雾裁边 | 疑合成/CGI | 疑脏镜/糊 | 疑水印/色偏 | 疑阴天/轻雾 | 已拒绝合计 | 来源特点与使用提醒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `owh_mixed_clear` | 24,381 | **1,424** | 157 | 0 | 1,896 | **39** | 3 | 21 | 6 | 92 | 1,068 | 19,675 | 实拍大池；已剔除 12,859 张大船特写与 1,846 张烈日强光，并从原“清晰集”中揪出 42 张真海雾 |
| `owh_accv2020_clean` | 2,441 | **352** | 1 | 0 | 348 | 6 | 0 | 2 | 9 | 6 | 269 | 1,448 | 实拍干净无图库水印，自然海岸/湖岸风景（640×480） |
| `wsodd` | 7,467 | **234** | 14 | 0 | 183 | **47** | 0 | 19 | 29 | 5 | 331 | 6,605 | 高清 1080p–3K 湖泊/近海；已去重 5,531 帧并拦截与 `OWH/real-test` 重叠 |
| `waterscenes_mini` | 5,412 | **185** | 28 | 0 | 65 | 8 | 6 | 17 | 30 | 0 | 43 | 5,030 | 实拍 USV 1080p 宽河道/桥梁；去重 3,843 帧，已剔除 213 张镜头水渍/雨天帧 |
| `lars_v1` | 4,006 | **151** | 4 | **26** | 204 | 0 | 1 | 1 | 0 | 13 | 141 | 3,465 | ICCV 2023 实拍带掩码；已过滤 371 张 `mastr` 偏绿/滤镜与 523 张强晴天；`val` 26 张已隔离 |
| `shore_livecams` | 525 | **96** | 5 | 0 | 55 | 4 | 0 | 0 | 3 | 0 | 61 | 301 | 欧洲实时高清海岸监控，无图库水印，天气与能见度极自然 |
| `marishipinsseg` | 4,001 | **83** | 12 | 0 | 139 | 2 | 0 | 3 | 1 | 8 | 55 | 3,698 | 网图源；已通过跨源去重清除与 `LaRS`/`SeaShips`/`marine_obj` 的搬运重复，边缘水印自动分离至裁边桶 |
| `mvtd_keyframes` | 3,640 | **81** | 0 | 0 | 121 | 0 | 0 | 0 | 1 | 0 | 85 | 3,352 | 阿联酋/海湾 1080p USV 无水印实拍；3,039 帧视频近重复已去重 |
| `marine_obj_insseg` | 10,689 | **38** | 19 | 0 | 104 | 2 | 2 | 1 | 2 | 4 | 54 | 10,463 | 网图重水印源；8,280 张低分辨率、221 张中心水印被硬拒，仅极少量干净与可裁底条图留存 |
| `small_shipinsseg` | 5,257 | **26** | 2 | 0 | 23 | **17** | 3 | 4 | 15 | 12 | 107 | 5,048 | 含 4,182 重复与人工日落滤镜增强图；滤镜图已拦截至复查/拒绝，保留 20 张高置信实拍海雾 |
| `mcships_lite` | 7,996 | **13** | 5 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 15 | 7,943 | 7,551 张低分辨率剔除，少量高清无水印军舰/民船留存 |
| `ots_sea_clean` | 434 | **4** | 0 | 0 | 6 | 1 | 0 | 0 | 0 | 1 | 6 | 416 | RESIDE 清晰海景高分辨率子集 |
| `modd2_keyframes` | 1,957 | **1** | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 3 | 3 | 1,944 | 175 张严重黄绿传感偏色与 1,386 近重复已被精准过滤，仅极少数正常白平衡帧留存 |
| `wutdet_partA` | 5,025 | 0 | **184** | 0 | 88 | 0 | **284** | 0 | 37 | 0 | 529 | 3,903 | **核心海雾/港口实拍源（1080p–1440p）**：因全量带左上角时间 OSD，全部清晰与真实雾自动进入裁边桶，裁去顶部 4–5% 即完全干净 |
| `seaships7000` | 7,000 | 0 | **29** | 0 | 13 | 0 | 0 | 0 | 0 | 0 | 5 | 6,953 | 固定机位珠江监控，6,580 近重复帧已压缩至唯一代表，上下角 OSD 自动进入裁边桶 |
| `foggy_shipinsseg_realfog` | 671 | 0 | 0 | 0 | 0 | **49** | **24** | **22** | 13 | 14 | 80 | 469 | **纯雾源（硬禁入清晰池）**：全部 133 张 `*_fog.jpg` 合成雾 **0 漏网**，留存 **73 张**高纯真实海雾 |
| `ots_sea_real` | 3 | 0 | 0 | 0 | 0 | **1** | 0 | 0 | 1 | 0 | 0 | 1 | 纯雾源，留存 1 张新增真实海雾 |
| `owh_accv2020_natural_test` | 188 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 187 | 147 张与 `OWI` 重叠被防泄漏精准拦截，其余低质/黑白/脏镜已分流 |
| `multiaqua_sample` | 83 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 81 | 55 张灰度鱼眼/偏振流已彻底隔离 |
| `mastr1325` | 1,325 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1,325 | 全量 512×384（短边 `< 448`），已完整留档于 `02_low_resolution_or_aspect/mastr1325/` |
| **合计（20 源）** | **92,501** | **2,688** | **460** | **26** | **3,273** | **176** | **323** | **90** | **148** | **158** | **2,852** | **82,307** | — |

---

## 4. 各子集人工确认清单（每个文件夹需要人工看什么）

本节明确列出每个可用子集与人工复查目录的**人工抽检/复查重点、已知边缘残留模式与操作建议**，配合 `d533` 上已生成的 45 张高清带框拼图（`/home/xieyuhang/Learn/BasicSR/research/data_maritime_source_curation_v2/visual_audits/`）即可高效完成最终拍板：

### 4.1 待合成清晰底图（`clear_for_synthesis/`）

| 子集目录 | 数量 | 人工工作量定位 | 需要人工确认的具体事项 | 对应视觉审计拼图 |
|---|---:|---|---|---|
| **`clean_ready/`** | **2,688** | **仅需快速抽检（可直接用）** | 1. 抽检 `marine_obj_insseg`（38）、`marishipinsseg`（83）、`small_shipinsseg`（26）、`mcships_lite`（13）等网图源，确认没有极低对比度的微小角标签名；<br>2. 抽检 `waterscenes_mini`（185）中少量桥下/窄运河近景是否符合你的海事构图偏好；<br>3. 若只想要 100% 实拍零网图底图，可直接排除上述 4 个网图子目录（仍余 **2,528 张**纯实拍）。 | `01_clear_clean_ready.jpg`<br>`per_source_clear/*.jpg` |
| **`border_crop_needed/`** | **460** | **先看绿框，再跑裁剪脚本** | 1. 核对绿框是否完整切掉 `nipic`/`quanjing`/`红动中国` 底条及 `wutdet_partA`（184）、`seaships7000`（29）、`wsodd`（14）的角落时间戳；<br>2. 特别抽检 `owh_mixed_clear`（157）中个别底角摄影师签名/拍摄日期（如 `2005 12 27`、`Gerolf Drebes ©`）裁边后构图是否完整；<br>3. 确认后运行 `tools/apply_border_crops.py` 生成裁边物化图。 | `02_clear_border_crop_needed.jpg` |
| **`holdout_downstream_eval/`** | **26** | **无需修改，保持隔离** | 确认不加入任何合成训练清单，仅用于后续下游分割/检测评测对照。 | — |
| **`manual_review_borderline/`** | **3,273** | **按需分原因择优回收** | 该桶全部通过了分辨率、去重、无雾、无大船与高画质检查，仅触碰以下软警戒线（可在 `all_images_audit_v2.csv` 按 `v2_decision_reason` 过滤）：<br>1. `mild_daylight_or_blue_sky`（**1,554 张**）：轻度晴朗或浅蓝天空但无刺眼眩光。若希望扩充清晰底图至 ~5,000 张，这是**最高性价比优先回收区**；<br>2. `medium_ship_028_032`（**497 张**）：单船占画面 28%–32%，确认构图是否还能保留足够海面/天空景深；<br>3. `mild_wm_lens_or_cgi_watch`（**373 张**）：`SigLIP` 给出 0.50–0.68 的中等水印/脏镜/CGI 警戒分（OCR 未检出中心文字），**必须人工肉眼确认无半透明水印再回收**；<br>4. `mild_color_cast_or_filter`（**185 张**）：轻微暖/绿偏色或胶片感，确认色调是否自然。 | `03_clear_manual_review_borderline.jpg` |

### 4.2 真实有雾图像（`real_hazy/`）

| 子集目录 | 数量 | 人工工作量定位 | 需要人工确认的具体事项 | 对应视觉审计拼图 |
|---|---:|---|---|---|
| **`verified_clean/`** | **176** | **高纯可用，建议快速通览一次** | 1. 176 张体量很小（5 分钟可人工速览完毕），确认全部符合真实海雾观感；<br>2. **已知微瑕提示**：在极少数 4K/高像素 DSLR 网图（如 `foggy_shipinsseg_realfog/fog-51.jpg` 4912×3264）的**最底边角落**可能存在低于 10px 高度的极细摄影师版权小字（768px 下采样 OCR 难以触发），速览高分辨率网图底边时若见到可直接小幅裁去底边 3% 或剔除。 | `04_real_hazy_verified_clean.jpg`<br>`per_source_real/*.jpg` |
| **`verified_border_crop/`** | **323** | **核对绿框后跑裁剪脚本** | 1. 主要来自 `wutdet_partA`（284 张 1080p/1440p 实拍港湾大雾）与 `foggy_shipinsseg_realfog`（24 张），确认左上/下角 OSD 与 `nipic` 底条被绿框完整切除；<br>2. 确认 `foggy_shipinsseg_realfog` 中极少数带监控 HUD 的近低饱和海雾帧（如 `0420.jpg`、`0426.jpg`、`0431.jpg`）裁掉上下 HUD 后是否满足你的彩色真实海雾要求。 | `05_real_hazy_verified_border_crop.jpg`<br>`per_source_real/wutdet_partA.jpg` |
| **`manual_review_suspicious/suspect_synthetic_or_cgi/`** | **90** | **强建议逐图复查（体量小）** | 重点核验真伪：包含 `fog-128.jpg`（艺术/CGI）、`fog-DSC_0001`/`0926`（近乎全白空雾无前景结构）、`small_train_000286`（低对比监控）以及 `v2_p_synth_fog_fake >= 0.66` 的高置信雾图。**严禁未经人工确认直接合入真实雾评测集**，但其中可回收约 20–40 张实拍浓雾。 | `06_real_review_suspect_synth_cgi.jpg` |
| **`manual_review_suspicious/suspect_lens_smudge_or_blur/`** | **148** | **建议逐图复查（体量小）** | 重点区分**真实柔和海雾** vs **镜头冷凝水雾抹痕/边缘雨滴**（如 `waterscenes_mini` 30 张、`wutdet_partA` 37 张中的雨后桥面镜头雾气、以及少量因浓雾导致 `v2_p_lens_dirty_rain ∈ [0.54, 0.72)` 的实拍浓雾）。人工甄别后可安全回收部分高质量实拍浓雾。 | `07_real_review_suspect_lens_blur.jpg` |
| **`manual_review_suspicious/suspect_watermark_or_color_cast/`** | **158** | **建议逐图复查（体量小）** | 重点排查四类已捕获风险：① 画面中部极淡半透明图库水印（如 `marine_obj_insseg/00113.jpg` 的淡 `dreamstime`）；② 双重曝光/浓烟伪装雾（如 `fog-228.jpg`、`fog-103.jpg`）；③ `small_shipinsseg` 人工橘红日落滤镜图（如 `small_train_000614`/`000293`）；④ 近黑白监控摄像头（`0421.jpg`/`0451.jpg`）与轻微绿偏。剔除瑕疵后可安全回收干净实拍雾图。 | `08_real_review_suspect_wm_cast.jpg` |
| **`manual_review_suspicious/suspect_overcast_or_low_haze/`** | **2,852** | **按需按雾度排序抽选** | 全部为 `FADE >= 1.35` 的**轻雾/远景薄雾与浓阴天过渡带**（`mild_or_overcast_borderline` 1,191 + `residual_haze_blocked_from_clear` 1,601 + `hazy_raw_source_weak_fog` 60）。若后续需要扩充**轻雾/中雾**真实评测样本，建议按 `v2_p_real_fog` 与 `fade_384` 降序从头部人工挑选，其余平淡阴天保持隔离不混入清晰底图。 | `09_real_review_suspect_overcast.jpg` |

---

## 5. Round-1 → Round-2 视觉闭环标定日志

在完成全部特征提取后，我们对全部 14 张 Round-1 全局拼图（`01`–`14`）进行了逐图目视检查，定位并修复了 **7 项系统性误差**，再完成 Round-2 重建与二次视觉核验：

1. **修复纯白阴天顶角误触发边缘裁剪**：Round-1 中 `corner_white_frac > 0.15` 在非 `modd2_keyframes` 来源上把纯白阴天天空误判为校正白边，导致 `clear_border_crop` 中 94/315 张、`real_border_crop` 中 10/314 张完全干净的无边图被误送裁边；同时 V1 遗留的 `black_border_frac > 0.35` 误杀 1,267 张高亮阴天图。Round-2 彻底移除 V1 `black_border_frac` 并将 `corner_white` 仅限定于 `modd2_keyframes`。
2. **清除跨数据源微裁剪重复图**：Round-1 在 `04_real_hazy_verified_clean.jpg` 中目视抓出 `marine_obj_insseg/03318.jpg` 与 `marishipinsseg/IMG_6709.jpg` 为同一帆船的微裁剪版本（中心化 `SigLIP = 0.8780`），进一步排查发现 42 组 `[0.865, 0.925]` 跨源搬运重复（含 `LaRS` 与 `MariShip` 共享 SMD 帧）。Round-2 将 `--cross-siglip` 从 `0.925` 收紧至 **`0.875`**，跨源重复彻底归零。
3. **修复 `suspect_overcast_or_low_haze` 吞噬高清清晰阴天图**：Round-1 因雾分支未强制 `FADE` 下限，导致大量 `FADE = 0.56–1.10` 的高清阴天清晰图被推入雾复查区。Round-2 强制有雾分支 `FADE >= 1.45` 且在清晰分支保护 `FADE <= 1.30` 高清阴天，使 `clean_ready` 从 1,675 增长至 **2,688（+60%）**，`suspect_overcast` 冗余下降 32%。
4. **修复中心水印/CGI 阈值过激与海平线 OCR 幻觉**：Round-1 `reject_center_wm=0.56`、`reject_cgi=0.56` 误拒了 `fog-214.jpg` 等真实雾图与部分干净海景，且 `mvtd_keyframes` 出现 2 例无关键词海平线重复字符 OCR 幻觉（`JAAAVNX`、`VAAAAANXLPI`）。Round-2 上调硬拒阈至 `0.68 / 0.74`（中等分数转人工复查）并加入重复字符幻觉守卫，`04_center_watermark_or_cgi` 由 1,393 收敛至高纯度 **579 张**。
5. **修复浓雾与炮口烟雾触发雨滴误杀**：Round-1 中 V1 `p_rain > 0.55` 误杀炮口白烟与船尾白浪，且 `v2_p_lens_dirty_rain = 0.55–0.64` 误杀真实浓雾（如 `owh_natural_test/26`、`small_train_000368`）。Round-2 区分浓雾/非浓雾两档策略，浓雾中度脏镜转入 `suspect_lens_smudge_or_blur` 复查，非浓雾消除 V1 单轴误杀。
6. **引入 CIE Lab 青色 vs 黄绿象限物理区分真海色与传感器绿偏**：Round-1 误杀天然青蓝色海水（`lab_a < 0, lab_b < 0`）和低饱和真实灰雾（`ch_diff = 2.2–4.2`）。Round-2 仅在黄绿象限（`lab_a < -10 & lab_b > +1.5` 或 `green_cast > 0.06 & lab_b > +1.0`）硬拒异常偏色（100% 拦截 `MODD2` 荧光绿偏色，0 误杀青蓝海面），并将真黑白收紧至 `ch_diff < 1.8 & p95 < 5.0`。
7. **修复纯白均匀阴天误判强光过曝**：Round-1 `overexp > 0.20` 误杀 `waterscenes_mini/19989.jpg`（`p_overcast = 0.91`）等高亮均匀白阴天。Round-2 为过曝判据增加 `p_overcast < 0.72` 守卫，并对温和蓝天增加 `v2_p_harsh_sun_glare >= 0.32` 双确认，同时对全部 1,090 张新放行候选执行了增量 OCR 补全，保证 **100% OCR 覆盖**。

---

## 6. 程序化双门禁核验结果与复现/微调命令

最终核验结果已落档于 [`verification_v2_report.json`](verification_v2_report.json)：
- `status`: **`passed`**，`errors`: `[]`
- `total_audited`: `92,501`，`total_symlinks_on_disk`: `92,501`，`broken_symlinks`: `0`，`count_mismatches`: `{}`
- `leak_violations`: `0`，`dup_violations`: `0`，`sha_dups_in_kept`: `0`，`twin_violations`: `0`，`ocr_missing_in_kept`: `0`
- `border_crop_rows`: `783`（`border_crop_invalid`: `0`）
- `random_decode_checked`: `200`，`random_decode_passed`: `200`（`100%`）

### 常用维护命令（`d533` 仓库根目录，务必带 `taskset -c 0-7,12-31`）

```bash
PY=/home/xieyuhang/miniconda3/envs/basicsr/bin/python

# 1. 仅微调过滤阈值并 5 秒一键重建全部软链视图与清单（无需重跑 GPU / OCR）
taskset -c 0-7,12-31 $PY research/data_maritime_source_curation_v2/tools/build_curated_views_v2.py \
  --clear-warn-harsh-sun 0.40 --clear-warn-sky-sat 0.25

# 2. 重新生成 45 张高清带框视觉核验拼图（~25 秒）
taskset -c 0-7,12-31 $PY research/data_maritime_source_curation_v2/tools/make_visual_audits_v2.py

# 3. 执行程序化完整性与零泄漏门禁核验（~5 秒）
taskset -c 0-7,12-31 $PY research/data_maritime_source_curation_v2/tools/verify_curation_v2.py

# 4. 人工确认绿框无误后，将 783 张边缘水印/OSD 图物化为干净裁剪图（不改动原图）
taskset -c 0-7,12-31 $PY research/data_maritime_source_curation_v2/tools/apply_border_crops.py \
  --crop-csv datasets/MaritimeSourcePool_V2/manifests/border_crop_plan.csv \
  --out-root datasets/MaritimeSourcePool_V2/cropped_materialized
```
