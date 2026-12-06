# `MaritimeHazeV2/clear` 二次清洗、无损裁边与多模态视觉核验报告

> **目标目录**：`/home/xieyuhang/Learn/BasicSR/datasets/MaritimeHazeV2/clear/`（总占盘 **749 MB**，不改动任何只读原图或 `datasets/MaritimeSourcePool_V2/`）
> **输入范围**：`datasets/MaritimeSourcePool_V2/clear_for_synthesis/` 下 3 个可用/待确认子桶（共 **6,421 张**）：
> - `clean_ready/`：**2,688** 张
> - `border_crop_needed/`：**460** 张
> - `manual_review_borderline/`：**3,273** 张（纳入确认与全量复审）
> - `holdout_downstream_eval/lars_v1/`：**26** 张（**严格排除**，原位完整保留隔离）

---

## 1. 最终产出与程序化完整性验收

核验报告：`/home/xieyuhang/Learn/BasicSR/datasets/MaritimeHazeV2/manifests/clear_verification_report.json`

| 验收项 | 结果 |
| --- | ---: |
| 核验总状态 | **`PASSED`** |
| 候选输入（已排除 26 张 `lars_v1` holdout） | `6,421` |
| **最终保留 `MaritimeHazeV2/clear/`** | **`5,806`（90.42%）** |
| 累计二次剔除（全量记录于 `clear_rejected_audit.csv`） | `615`（9.58%） |
| 账实核对（`kept + rejected == 6421 == disk == clear_list.txt`） | `100%` 一致 |
| 存储方式：零拷贝相对软链接 / 无损裁边 PNG | `4,995` / `811`（总占盘 `749 MB`） |
| 损坏软链接 / 精确 SHA256 重复 | `0` / `0` |
| `lars_v1` holdout 保留数 / 真实路径重叠 | `26` / `0`（最大 SigLIP 相似度 **`0.8349`**） |
| 与 `real_hazy/verified_*`（499 张）最大 SigLIP 相似度 | **`0.8752`** |
| 与 `Ref-5469` 参考集最大 SigLIP 相似度（5 官方测试集 0 泄漏） | **`0.9146`**（已剔除 `OWI_train` 0.92–0.96 重叠 3 图） |
| 独立场景聚类数 `mhv2_scene_cluster_id`（`SigLIP >= 0.860`） | **`4,944` 簇** |
| 池内最大两两 SigLIP（固定机位同源 / 通用同源 / 跨源） | `0.9000` / `0.9146` / `0.8642` |
| 随机 400 张全图 `cv2.imread` 解码失败 / 尺寸不符 / 短边 `<448` | `0` / `0` / `0` |

### 关键质量分位数（5,806 张终版池）

| 指标 | Min | p50 | p95 | Max |
| --- | ---: | ---: | ---: | ---: |
| 短边 `min_side` (px) | `448` | `591.5` | `1,080` | `4,000` |
| `MUSIQ` ↑ | `52.00` | `66.33` | `72.40` | `76.97` |
| `FADE_384` ↓ | `0.121` | `0.960` | `1.646` | `1.850` |
| `v2_p_real_fog` ↓ | `0.144` | `0.481` | `0.624` | `0.754` |
| `p_hazy_zs` ↓ | `0.074` | `0.287` | `0.435` | `0.561` |
| 综合雾度 `composite_haze_s` ↓ | `0.429` | `1.408` | `1.884` | `2.058` |
| `rgb_ch_diff_mean` | `3.77` | `21.12` | `48.82` | `95.55` |
| `v2_p_color_filter_cast` ↓ | `0.161` | `0.429` | `0.619` | `0.757` |

---

## 2. 二次清洗发现与漏斗明细（6,421 → 5,806）

### 2.1 统一两轮无损边缘裁边（最终保留 `811` 张无损 PNG）
- **Pass-1 统一裁边（`910` 张）**：除 `border_crop_needed`（`460` 张）外，审计发现 `manual_review_borderline` 中仍含 **`445` 张**真实边缘水印/OSD（含 `wutdet_partA` 87 张时间戳、`seaships7000` 13 张时间戳、`视觉中国`/`图虫`/`昵图`/`环球军事` 底条与摄影师签名）以及 `clean_ready` 中 **`5` 张**实心边条；全部按精确 OCR 框（`+1.0%` 安全留白）+ 实心边条无损裁切（同时正确忽略 V2 Round-1 在阴天白角上的误报 `corner_white`）。
- **Pass-2 高分 `1440px` 边缘 OCR 补裁（`65` 张）**：V2 原先以 `det_limit_side_len=640` 跑 OCR，漏掉了高分辨率图像上的细小版权字与双边 OSD。我们对全部 `6,421` 张图像的上下 12% 边缘条（及裁后图/网图源左右旋转边条）以 **`1440px`** 重扫并全部目检 `S01`–`S04`/`S21`/`S23`：
  - 补裁 `4` 张 Pass-1 裁后残留（`#3161 shipol/中国船舶在线`、`#5201 seaships7000 HQ211球机`、`#6205/#6212 wutdet IR/IP PTZ Camera`）；
  - 补裁 `16` 张未裁图新检出关键词水印（`图行天下`×4、`图虫创意`、`360.com`、`ershoujunshi.blog.163.com`、`cankaoxiaoxi.com`、`参考消息`（`#757` 调深至 `8.8%` 完整切除双行）、`wutdet_partA/0023520` 时间戳等）；
  - 补裁 `6` 张 `lars_v1/yt019_*` 全序列顶角彩虹地球 YouTube 角标（顶部 `11.5%`）；
  - 补裁 `35` 张 `owh_mixed_clear`/`marine_obj_insseg` 细小摄影师署名与 `4000x2666` 标签 + `4` 张目检发现的微弱草书角标（`#452, #2217, #3374, #4517`）。
  - Pass-2 裁后二次高分 OCR 复检：**`64/65` 零命中**，唯一 `1` 条（`#2691 Mist_05509.jpg` `MARLIKA`）经目检确认为真实船身涂装船名。

### 2.2 按规则剔除汇总（共 `615` 张）

| 规则阶段 | 剔除数 | 核心判定条件与典型案例 |
| --- | ---: | --- |
| `R1_visual_audit` | **101** | **多模态 31 张高清拼图（`S01`–`S28`）逐图确认**：中心/平铺水印（`dreamstime`×8、`VShi` 巨型中心水印 `#439`、`汇图网` 天空平铺 `#378`、`RoelVan deVelde` `#3031`、`saiooz` `#3753`、`大众点评` `#453` 等）、90° 侧躺游轮 `#3427`、PS 合成漂流瓶泰坦尼克 `#690`、三联拼图 `#473`、白羽化/阴影海报框 `#415/#429`、码头大白牛 `#559`、全部 7 张 `modd2_keyframes` 绿偏过曝、复古泛黄/黑白照、脏镜 `inhouse_seq_113`、倾斜灰雾 `yt090`、`marine_obj` 连拍与 `lars_v1↔marishipinsseg` 7 张跨源 SMD 重复、`OWI_train` 3 张同岛雾照（`0.92–0.96`）、`owh_accv2020_clean/472↔53` 像素级重复（`NCC=0.994`）等 |
| `R2_holdout_leak` | **5** | 与 `holdout_downstream_eval/lars_v1`（26 张）中心化 `SigLIP >= 0.850`（含全部 4 张同簇图） |
| `R2_real_hazy_overlap` | **5** | 与 `real_hazy/verified_*`（499 张）中心化 `SigLIP >= 0.880`（同序列 `wutdet_partA` 雾帧） |
| `R3_postcrop_geometry` | **6** | 裁边后短边 `< 440 px` 或纵横比越界 `[0.88, 2.85]` |
| `R4_secondary_haze` | **267** | 经 `S12/S13/S14/S19` 标定并在 `S26` 抽检确认（精确率 ~92%）：拦截 V2 漏网的真雾/江面霾/白化海面（如 `v2_p_real_fog >= 0.71 & FADE >= 0.55`、`fog >= 0.66 & (FADE >= 1.05 | hz >= 0.45 | dc_low >= 0.44)`、`p_hazy_zs >= 0.53`、综合雾度 `S >= 2.06`、`FADE >= 1.78 & (fog >= 0.52 | std <= 0.06)`） |
| `R5_color_bw_filter` | **13** | 经 `S11/S22` 标定：近黑白（`rgb_ch_diff_mean < 3.6`）、强复古/滤镜（`fl >= 0.76` 或 `fl >= 0.72` 伴明显 `Lab` 偏色）、荧光青偏 |
| `R6_secondary_dedup` | **218** | 经 `S15/S16/S17` 标定：裁后 `dHash<=4 & NCC>=0.965` + 中心化 `SigLIP` 质量优先贪心去重（固定机位同源收紧至 **`0.900`**，通用多场景同源由 `0.948` 收紧至 **`0.915`**，跨源 **`0.870`**） |
| **合计剔除** | **615** | 全部记录于 `datasets/MaritimeHazeV2/manifests/clear_rejected_audit.csv` |

### 2.3 按来源桶与数据源统计

- **按 V2 原桶**：`clean_ready`: `2,688 → 2,482`（92.3%）；`border_crop_needed`: `460 → 357`（77.6%）；`manual_review_borderline`: `3,273 → 2,967`（90.6%）。（其中 `S05` 全部 40 张 `center_unremovable` 逐图审核后，保留 33 张真实船体/港口文字，剔除 7 张真水印/侧躺/特写；`S27`+`S28` 对 `marine_obj_insseg` 剩余全部 `146` 张执行了 **100% CLAHE 增强全覆盖目检**。）

| 数据源 | 候选数 | 最终保留 | 剔除数 | 备注 |
| --- | ---: | ---: | ---: | --- |
| `owh_mixed_clear` | 3,477 | **3,307** | 170 | 连拍去重 + 摄影师底角署名补裁 + 复古扫描/真雾剔除 |
| `owh_accv2020_clean` | 701 | **678** | 23 | 含剔除 `472↔53` 精确重复与 3 张 `OWI_train` 同岛雾照 |
| `wsodd` | 431 | **353** | 78 | 剔除长江雾霾低对比帧与短间隔连拍 |
| `lars_v1` | 359 | **330** | 29 | 剔除 5 张 holdout 近邻、`seq113` 脏镜、`yt090` 倾斜雾帧；`yt019` 全序列去顶角标 |
| `waterscenes_mini` | 278 | **222** | 56 | 固定河道高相似帧去重 |
| `marishipinsseg` | 234 | **211** | 23 | 剔除 7 张跨源 SMD 重复、PS 合成图、复古黑白、码头白牛等 |
| `wutdet_partA` | 272 | **181** | 91 | 全量裁除时间 OSD（含补裁 `0023520` 与 `IR/IP PTZ Camera`），剔除白化浓雾帧 |
| `mvtd_keyframes` | 202 | **152** | 50 | USV 近重复帧去重 |
| `shore_livecams` | 156 | **140** | 16 | 固定海岸机位高相似帧去重 |
| `marine_obj_insseg` | 161 | **123** | 38 | **100% CLAHE 逐图扫查**，清除 `dreamstime`/`VShi`/`汇图`/`大众点评`/拼图/相框/连拍 |
| `seaships7000` | 42 | **36** | 6 | 上下双 OSD 全量无损裁除（含补裁 `#5201`） |
| `small_shipinsseg` | 51 | **34** | 17 | 剔除薄雾眩光与室内船窗遮挡 |
| `mcships_lite` | 38 | **33** | 5 | 补裁 `#757 参考消息`，剔除军舰连拍重复（`#776`, `#791`） |
| `ots_sea_clean` | 10 | **4** | 6 | 剔除电视塔/石舫/窄渠/逆光 |
| `multiaqua_sample` | 2 | **2** | 0 | 2208×1242 ZED 彩色港湾 |
| `modd2_keyframes` | 7 | **0** | 7 | 整源青绿偏色过曝，全量剔除 |
| **合计** | **6,421** | **5,806** | **615** | `4,944` 个独立场景簇 |

---

## 3. 目录与脚本清单

```text
datasets/MaritimeHazeV2/
├── clear/<source>/                       # 5,806 张终版清晰 GT（4,995 软链 + 811 无损裁边 PNG）
└── manifests/
    ├── clear_manifest.csv                # 5,806 行完整元数据（含 mhv2_scene_cluster_id 与裁边坐标）
    ├── clear_rejected_audit.csv          # 615 行剔除台账（精确规则与 dup_of）
    ├── clear_list.txt                    # 5,806 行排序相对路径
    ├── clear_summary.json                # 全局统计汇总
    └── clear_verification_report.json    # 程序化完整性门禁报告（PASSED）

research/data_maritime_haze_v2_clear/
├── README.md                             # 本报告
├── secondary_audit_6421.csv              # 6,421 张全量二次特征 + 高分边缘 OCR + 相似度总表
├── unified_crop_plan.csv                 # Pass-1 910 张统一裁边计划
├── audit_sheets/S01..S28*.jpg            # 31 张（S01–S28 共 28 组）高清多模态核验拼图（含 CLAHE 水印增强）
└── tools/
    ├── step1_crop_and_audit.py           # Pass-1 裁边 + 1440px 边缘 OCR + GPU 相似度矩阵
    ├── step2_inspect_and_sheets.py       # S01-S18 专题拼图生成
    ├── step3_targeted_audit.py           # S19-S22 边界标定拼图
    └── step4_build_mhv2_clear.py         # Pass-2 补裁 + R1-R6 漏斗 + MaritimeHazeV2/clear 构建
```

> **后续提醒**：
> 1. 若需要**100% 零网图纯实拍子集**，读取 `clear_manifest.csv` 时跳过 4 个网图源（`marine_obj_insseg 123`、`marishipinsseg 211`、`small_shipinsseg 34`、`mcships_lite 33`）即可，仍余 **`5,405` 张**纯实拍清晰底图。
> 2. 划分 `train / val / test` 时务必按 **`mhv2_scene_cluster_id`**（`4,944` 簇）整簇切分，防止同场景跨划分泄漏；
> 3. 下一步提取 `Depth-Anything-V2-Large` 16-bit 深度图时，**4,995 张未裁边图可直接复用旧缓存**，**811 张裁边 PNG 务必对裁后图像重新计算深度图**。
