# Building_seg — 用户使用手册

> **版本**：v1.0.0 | **更新日期**：2026-06-14 | **目标读者**：最终用户 / 操作人员
>
> **编写依据**：GB/T 8567-2006 第 9.3 节 "用户手册" + 第 9.5 节 "操作手册"、项目文档编写标准规范 DOC-STD-001

---

## 目录

- [1. 使用概述](#1-使用概述)
- [2. 快速入门](#2-快速入门)
- [3. 训练模式](#3-训练模式)
- [4. 评估模式](#4-评估模式)
- [5. 推理模式](#5-推理模式)
- [6. 输出说明](#6-输出说明)
- [7. 高级用法](#7-高级用法)

---

## 1. 使用概述

### 1.1 程序整体工作流程

```
┌──────────┐    ┌──────────┐    ┌──────────┐
│  配置文件  │    │  影像数据  │    │ 模型权重  │
│  .yaml    │    │  .tif     │    │  .pth     │
└────┬─────┘    └────┬─────┘    └────┬─────┘
     │               │               │
     ▼               ▼               ▼
┌─────────────────────────────────────────────┐
│              main.py (CLI 统一入口)           │
│   python main.py --mode <模式> --config ...   │
└────────┬────────────┬────────────┬──────────┘
         │            │            │
    ┌────▼────┐  ┌────▼────┐  ┌───▼────────┐
    │  train  │  │evaluate │  │  inference  │
    │ (训练)   │  │ (评估)   │  │  (推理)     │
    └────┬────┘  └────┬────┘  └───┬────────┘
         │            │            │
         ▼            ▼            ▼
   ┌──────────┐ ┌──────────┐ ┌──────────────┐
   │ 检查点    │ │ 指标报告  │ │ 掩膜 + 矢量   │
   │ .pth     │ │ .json/.md │ │ .tif/.shp    │
   │ 日志     │ │ 样本对比  │ │ .geojson      │
   └──────────┘ └──────────┘ └──────────────┘
```

### 1.2 三种运行模式

| 模式 | CLI 参数 | 输入 | 输出 | 典型耗时 |
|------|---------|------|------|---------|
| **训练** | `--mode train` | 数据集 + 配置 | 模型检查点 (.pth) + 日志 + TensorBoard | 约 30 分钟（50 epochs） |
| **评估** | `--mode evaluate` | 模型 + 测试集 | 指标 JSON + 报告 MD + 样本对比图 | 约 1 分钟（10 张） |
| **推理** | `--mode inference` | 模型 + 影像 | 掩膜 GeoTIFF + 矢量 GeoJSON/Shapefile | 约 0.7 秒/张（1500×1500） |

### 1.3 命令行语法

```bash
python main.py --mode <模式> --config <配置文件> [其他参数...]
```

`--mode` 和 `--config` 为必选参数，其他参数按模式需要提供。

---

## 2. 快速入门

> **前提**：已完成环境安装和数据集准备。详见 [INSTALL.md](INSTALL.md)。

### 2.1 三步跑通全流程

```bash
# 第一步：训练模型（约 3 分钟，3 轮快速测试）
python main.py --mode train --config configs/config_test.yaml

# 第二步：评估模型（验证训练效果）
python main.py --mode evaluate --config configs/config_test.yaml \
  --model checkpoints/best_model.pth

# 第三步：推理一张影像（查看实际效果）
python main.py --mode inference --config configs/config_test.yaml \
  --model checkpoints/best_model.pth \
  --image "D:/Data/Massachusetts_Buildings/tiff_datasets/test/22828930_15.tiff" \
  --export-geojson
```

### 2.2 预期输出（全流程）

训练完成后会在 `checkpoints/` 目录下生成 `best_model.pth`；评估完成后终端打印各项指标（IoU ≈ 0.6、F1 ≈ 0.75）；推理完成后在 `outputs/` 目录下生成掩膜和矢量文件。

---

## 3. 训练模式

### 3.1 基本命令

```bash
# 正式训练（推荐，50 epochs）
python main.py --mode train --config configs/config.yaml

# 快速验证（3 epochs，仅验证流程）
python main.py --mode train --config configs/config_test.yaml
```

### 3.2 命令行参数

| 参数 | 必填 | 说明 |
|------|------|------|
| `--mode train` | ✅ | 指定训练模式 |
| `--config <路径>` | ✅ | 配置文件路径（如 `configs/config.yaml`） |

训练模式下无需 `--model` 参数（模型由配置文件指定架构，从头训练或加载预训练权重）。

### 3.3 训练过程日志解读

训练启动后会输出以下关键信息：

```
训练集样本数: 137, 验证集样本数: 292 (4 张大图切分)
构建模型: U-Net, encoder=mobilenet_v2, encoder_weights=imagenet, classes=1
模型总参数量: 6,628,945 (训练中: 6,628,945)
使用 DiceLoss
优化器: adam, 学习率: 0.0001
学习率调度器: CosineAnnealingLR
TensorBoard 日志目录: D:/Building_seg20260413/Building_seg/logs
```

每个 epoch 输出一行：

```
Epoch 000/50 - train_loss: 0.7442, val_loss: 0.7462, lr: 1.00e-04, peak_mem: 276.7 MB
Epoch 000 耗时: 188.6 秒
```

**字段说明**：

| 字段 | 含义 | 健康范围 |
|------|------|---------|
| `train_loss` | 训练集损失 | 起始 ~0.75，应持续下降 |
| `val_loss` | 验证集损失 | 起始 ~0.77，最低约 0.36 |
| `lr` | 当前学习率 | 随 Cosine 衰减 |
| `peak_mem` | 本 epoch 峰值显存 | GTX 1050 Ti：~277 MB（正常） |

### 3.4 监控训练进度

#### 方法一：查看日志文件

```bash
# 实时跟踪
tail -f logs/train.log
```

#### 方法二：使用 TensorBoard

```bash
# 启动 TensorBoard（在另一个终端）
tensorboard --logdir logs/

# 浏览器打开 http://localhost:6006
```

TensorBoard 提供：
- **Scalars** 标签：`train_loss`、`val_loss` 曲线（每 epoch）
- **Images** 标签：验证集样本预测对比图（每 5 epochs，左=原图，中=预测，右=真值）

### 3.5 训练输出文件

| 文件 | 位置 | 说明 |
|------|------|------|
| `best_model.pth` | `checkpoints/` | 验证损失最优的模型（覆盖更新） |
| `checkpoint_epoch_XXX.pth` | `checkpoints/` | 每个 epoch 的检查点 |
| `emergency_epoch_XXX.pth` | `checkpoints/` | 中断时保存的紧急检查点 |
| `train.log` | `logs/` | 训练过程文本日志 |
| `events.out.tfevents.*` | `logs/` | TensorBoard 事件文件 |
| `epoch_XXX.png` | `logs/samples/` | 验证集样本预测对比图 |
| `config_<时间戳>.yaml` | `configs/` 或 `checkpoints/` | 训练配置快照 |

### 3.6 训练中断处理

- 按 `Ctrl+C` 中断：程序自动保存 `emergency_epoch_XXX.pth` 后退出
- 当前版本暂不支持从检查点自动恢复训练，需从头开始重新训练
- `emergency` 检查点仍可用于推理（模型权重完整）

---

## 4. 评估模式

### 4.1 基本命令

```bash
python main.py --mode evaluate --config configs/config.yaml \
  --model checkpoints/best_model.pth
```

### 4.2 命令行参数

| 参数 | 必填 | 说明 |
|------|------|------|
| `--mode evaluate` | ✅ | 指定评估模式 |
| `--config <路径>` | ✅ | 配置文件路径（需含测试集路径） |
| `--model <路径>` | ✅ | 待评估的模型检查点路径 |

### 4.3 评估指标含义

评估完成后，终端打印以下指标：

```
评估完成，指标已保存。
------------------------
  pixel_accuracy: 0.8991
  precision: 0.6967
  recall: 0.8105
  f1_score: 0.7493
  iou: 0.5992
```

| 指标 | 英文 | 公式 | 含义 | 取值说明 |
|------|------|------|------|---------|
| 像素准确率 | Pixel Accuracy | (TP+TN) / (TP+TN+FP+FN) | 整体分类正确比例 | 越接近 1 越好 |
| 精确率 | Precision | TP / (TP+FP) | 预测为"建筑物"的像素中真正是建筑物的比例 | 越接近 1，误检越少 |
| 召回率 | Recall | TP / (TP+FN) | 真实建筑物像素中被正确检出的比例 | 越接近 1，漏检越少 |
| F1 分数 | F1 Score | 2×P×R / (P+R) | 精确率与召回率的调和平均 | 综合性指标 |
| 交并比 | IoU (Jaccard) | TP / (TP+FP+FN) | 预测区域与真值区域的重叠度 | **核心指标**，越接近 1 越好 |

> TP = 正确检测为建筑物的像素；FP = 错误检测为建筑物的背景像素；FN = 漏检的建筑物像素；TN = 正确检测为背景的像素

### 4.4 评估输出文件

| 文件 | 路径 | 说明 |
|------|------|------|
| `evaluation_metrics.json` | `outputs/masks/evaluation/` | 指标 JSON（程序可读） |
| `evaluation_report.md` | `outputs/masks/evaluation/` | 评估报告 Markdown（人类可读） |
| `sample_XXX.png` | `outputs/masks/evaluation/` | 样本对比图（掩膜-真值叠加） |

---

## 5. 推理模式

推理模式是本系统最常用的运行模式。输入一张或多张遥感影像，输出建筑物分割掩膜和矢量轮廓。

### 5.1 单张影像推理

```bash
python main.py --mode inference \
  --config configs/config.yaml \
  --model checkpoints/best_model.pth \
  --image "D:/Data/Massachusetts_Buildings/tiff_datasets/test/22828930_15.tiff" \
  --export-geojson
```

**预期输出**：

```
启动推理...
  输出子目录: test
  轮廓导出: Shapefile=False, GeoJSON=True
  最小面积: 50.0 像素²

✅ 掩膜已保存: outputs/masks/test/22828930_15_mask.tif
📊 建筑物像素占比: 2.35%
📐 GeoJSON 已导出: outputs/contours/test/22828930_15_contours.geojson

程序正常结束。
```

### 5.2 批量推理

```bash
python main.py --mode inference \
  --config configs/config.yaml \
  --model checkpoints/best_model.pth \
  --input-dir "D:/Data/Massachusetts_Buildings/tiff_datasets/test/" \
  --output-subdir test20260614 \
  --export-geojson --export-shape --min-area 100
```

**预期输出**：

```
启动推理...
  输出子目录: test20260614
  轮廓导出: Shapefile=True, GeoJSON=True
  最小面积: 100.0 像素²

找到 10 个影像文件

[1/10] 处理: 22828930_15.tiff
  ✅ 掩膜已保存: 22828930_15_mask.tif
  📊 建筑物像素占比: 2.35%
  📐 GeoJSON 已导出
  📐 Shapefile 已导出

[2/10] 处理: 22828990_15.tiff
  ...

============================================================
批量推理完成！
  成功: 10/10
  失败: 0/10
============================================================
```

### 5.3 完整命令行参数

| 参数 | 必填 | 类型 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--mode inference` | ✅ | — | — | 指定推理模式 |
| `--config <路径>` | ✅ | `str` | — | 配置文件路径 |
| `--model <路径>` | ✅ | `str` | — | 模型检查点路径 |
| `--image <路径>` | 二选一 | `str` | — | 单张影像路径 |
| `--input-dir <路径>` | 二选一 | `str` | — | 批量推理输入目录 |
| `--output-dir <路径>` | 否 | `str` | 配置文件值 | 输出根目录（覆盖配置文件中的 `output_mask_dir`） |
| `--output-subdir <名称>` | 否 | `str` | `"test"` | 输出子目录名称，最终路径为 `<output-dir>/<subdir>/` |
| `--export-shape` | 否 | `flag` | `False` | 是否导出 Shapefile 矢量格式（需 Fiona/GeoPandas） |
| `--export-geojson` | 否 | `flag` | `False` | 是否导出 GeoJSON 矢量格式 |
| `--min-area <面积>` | 否 | `float` | `50.0` | 轮廓最小面积（平方米），过滤小于此值的碎斑 |
| `--threshold <值>` | 否 | `float` | `0.6` | 二值化阈值（覆盖配置文件中的 `model.threshold`） |

### 5.4 推理参数选择指南

#### 矢量导出选择

| 场景 | 推荐参数 | 原因 |
|------|---------|------|
| 仅需查看掩膜 | 不加 `--export-*` | 最快（约 0.7 秒/张） |
| 需在 GIS 中叠加 | `--export-geojson` | 开放格式，无字段限制 |
| 需与传统 GIS 交换 | `--export-shape` | Shapefile 行业标准格式 |
| 需全面分析 | `--export-geojson --export-shape` | 两种格式都生成 |

#### 阈值选择

| 阈值 | 效果 | 适用场景 |
|------|------|---------|
| `0.5` | 保守：更多像素判为建筑物，轮廓更完整 | 追求高召回率、不遗漏建筑物 |
| `0.6`（默认） | 平衡：精确率与召回率折中 | 大多数场景 |
| `0.7` | 激进：仅高分像素判为建筑物 | 追求高精确率、减少误检 |

#### 最小面积（min-area）选择

| 值 | 效果 | 适用场景 |
|------|------|---------|
| `50`（默认） | 保留大多数建筑及少量噪声 | 通用 |
| `100` | 过滤小型构筑物（车棚、工具房等） | 仅需主要建筑物 |
| `200+` | 仅保留大型建筑物 | 宏观分析 |

### 5.5 推理输出文件

#### 掩膜文件

| 格式 | 文件名 | 说明 |
|------|--------|------|
| GeoTIFF | `<影像名>_mask.tif` | 单波段 8-bit，0=背景 255=建筑物，含 CRS 和仿射变换 |
| PNG | `<影像名>_mask.png` | 仅当输入非 TIFF 格式时生成 |

#### 矢量文件

| 格式 | 文件名 | 配套文件 | 属性字段 |
|------|--------|---------|---------|
| GeoJSON | `<影像名>_contours.geojson` | 无（单文件） | `area_m2`、`perimeter` |
| Shapefile | `<影像名>_contours.shp` | `.dbf` `.prj` `.shx` `.cpg` | `area_m2`、`perimeter` |

---

## 6. 输出说明

### 6.1 输出目录结构

```
outputs/
├── masks/
│   ├── evaluation/                       # 评估输出
│   │   ├── evaluation_metrics.json       # 指标 JSON
│   │   ├── evaluation_report.md          # 评估报告
│   │   └── sample_XXX.png                # 样本对比图
│   │
│   └── <output-subdir>/                  # 推理输出（默认 test/）
│       ├── <影像名>_mask.tif              # 掩膜 GeoTIFF
│       └── <影像名>_mask.png              # 掩膜 PNG（非 TIFF 输入时）
│
└── contours/
    └── <output-subdir>/                  # 矢量输出
        ├── <影像名>_contours.geojson      # GeoJSON 轮廓
        ├── <影像名>_contours.shp          # Shapefile 轮廓
        ├── <影像名>_contours.dbf          # 属性表
        ├── <影像名>_contours.prj          # 投影定义
        ├── <影像名>_contours.shx          # 空间索引
        └── <影像名>_contours.cpg          # 字符编码
```

### 6.2 文件格式详情

#### 掩膜 GeoTIFF（`_mask.tif`）

- **数据类型**：8-bit 无符号整数，单波段
- **像素值**：0 = 背景，255 = 建筑物
- **坐标系**：与输入影像一致（MA 数据集为 EPSG:26986 — NAD83 / Massachusetts Mainland）
- **仿射变换**：与输入影像完全对齐
- **兼容软件**：QGIS、ArcGIS、Python rasterio、GDAL

#### 矢量 GeoJSON（`_contours.geojson`）

- **几何类型**：MultiPolygon（自动处理带孔建筑物）
- **坐标系**：EPSG:26986（NAD83 / Massachusetts Mainland）
- **属性**：`area_m2`（面积，平方米）、`perimeter`（周长，米）
- **兼容软件**：QGIS、Leaflet、Mapbox、任何支持 GeoJSON 的工具

#### 矢量 Shapefile（`_contours.shp`）

- **几何类型**：MultiPolygon
- **坐标系**：EPSG:26986（含 `.prj` 投影文件）
- **属性**：`area_m2`（面积，平方米）、`perimeter`（周长，米）
- **兼容软件**：ArcGIS、QGIS、Global Mapper

### 6.3 在 GIS 软件中查看结果

**QGIS（免费开源）**：

1. 打开 QGIS
2. 拖入 `_mask.tif` 查看掩膜
3. 拖入 `_contours.geojson` 或 `_contours.shp` 查看矢量轮廓
4. 两者应完全叠加，无空间偏移

**验证空间对齐**：

```bash
python src/check_alignment.py
```

预期 `✅ 空间位置基本一致（偏移 < 10 米）`。

---

## 7. 高级用法

### 7.1 使用不同数据集

修改 `configs/config.yaml` 中的 `data.raw_dir`，确保目录结构符合要求：

```
<你的数据集根目录>/
├── train/              # 训练影像 (.tif)
├── train_labels/       # 训练掩膜 (.tif)
├── val/                # 验证影像 (.tif)
├── val_labels/         # 验证掩膜 (.tif)
├── test/               # 测试影像 (.tif)
└── test_labels/        # 测试掩膜 (.tif)
```

**注意事项**：
- 影像和掩膜文件名必须一一对应
- 掩膜为单波段 TIFF，0=背景，255=建筑物
- 所有影像需有一致的 CRS（或至少保证同一数据集的 CRS 一致）

### 7.2 按场景调整训练参数

#### 场景 A：追求最高精度

```yaml
train:
  epochs: 50
  loss: dice+bce            # 组合损失
  lr_scheduler: plateau     # 验证不降时自动降低学习率
model:
  threshold: 0.6
augmentation:
  horizontal_flip: 0.5
  vertical_flip: 0.5
  rotation_90: true
  brightness_contrast: 0.2
```

#### 场景 B：显存紧张（< 3 GB）

```yaml
data:
  crop_size: 128            # 减半裁剪尺寸
train:
  batch_size: 1
  amp: true                 # 必须开启
  grad_accumulation: 8      # 累积模拟大 batch
system:
  gpu_memory_fraction: 0.6  # 保守显存限制
augmentation:
  rotation_90: false        # 关闭旋转节省显存
```

#### 场景 C：快速实验与调试

```yaml
data:
  crop_size: 128
train:
  epochs: 3                 # 仅 3 轮
  batch_size: 1
  grad_accumulation: 1
augmentation:
  horizontal_flip: 0.0      # 关闭所有增强
  vertical_flip: 0.0
  rotation_90: false
  brightness_contrast: 0.0
system:
  num_workers: 0
  log_level: DEBUG
```

### 7.3 多实验管理

#### 使用不同配置文件

```bash
# 创建实验专用配置
cp configs/config.yaml configs/config_exp_v2.yaml

# 修改 config_exp_v2.yaml 中的 experiment_name 和参数

# 分别训练
python main.py --mode train --config configs/config_exp_v2.yaml
```

#### 使用不同输出子目录

```bash
# 避免推理结果相互覆盖
python main.py --mode inference ... --output-subdir experiment_1
python main.py --mode inference ... --output-subdir experiment_2
```

### 7.4 仅推理（不训练）

如果已有训练好的模型，仅需推理时：

```bash
# 1. 确保 data.raw_dir 配置正确（推理需要 CRS 信息从源影像读取）
# 2. 直接运行推理
python main.py --mode inference \
  --config configs/config.yaml \
  --model checkpoints/best_model.pth \
  --input-dir "D:/new_images/" \
  --output-subdir new_batch \
  --export-geojson
```

推理模式下 `data.raw_dir` 为空也不会报错（校验跳过），但为了 CRS 信息完整，建议保留配置。

### 7.5 TensorBoard 远程监控

```bash
# 在训练机器上启动 TensorBoard
tensorboard --logdir logs/ --host 0.0.0.0 --port 6006

# 在另一台机器浏览器访问
# http://<训练机器IP>:6006
```

### 7.6 批量导出自定义区域

```bash
# 使用 min_area 过滤小面积碎斑
python main.py --mode inference ... --min-area 200

# 使用 threshold 调整检测灵敏度
python main.py --mode inference ... --threshold 0.7

# 组合使用
python main.py --mode inference \
  --config configs/config.yaml \
  --model checkpoints/best_model.pth \
  --input-dir "D:/data/urban_area/" \
  --output-subdir urban_high_precision \
  --export-geojson \
  --min-area 150 \
  --threshold 0.65
```

---

> **文档结束** | 配置参数完整说明见 [CONFIG_GUIDE.md](CONFIG_GUIDE.md)，故障排除见 [TROUBLESHOOTING.md](TROUBLESHOOTING.md)，安装指南见 [INSTALL.md](INSTALL.md)。
