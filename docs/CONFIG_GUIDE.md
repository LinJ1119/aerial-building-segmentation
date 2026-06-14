# Building_seg — 配置指南

> **版本**：v1.0.0 | **更新日期**：2026-06-14 | **目标读者**：开发者 / 高级用户
>
> **编写依据**：GB/T 8567-2006 设计说明配置章节、项目文档编写标准规范 DOC-STD-001

---

## 目录

- [1. 配置文件总览](#1-配置文件总览)
- [2. 各节详解](#2-各节详解)
  - [2.1 顶层配置](#21-顶层配置)
  - [2.2 system — 系统配置](#22-system--系统配置)
  - [2.3 data — 数据配置](#23-data--数据配置)
  - [2.4 augmentation — 数据增强配置](#24-augmentation--数据增强配置)
  - [2.5 model — 模型配置](#25-model--模型配置)
  - [2.6 train — 训练配置](#26-train--训练配置)
  - [2.7 inference — 推理配置](#27-inference--推理配置)
- [3. 参数速查表](#3-参数速查表)
- [4. 典型配置示例](#4-典型配置示例)
- [5. 调参建议](#5-调参建议)

---

## 1. 配置文件总览

本系统使用 **YAML** 格式的配置文件，由 `src/config.py` 统一加载、校验和后处理。配置对象为不可变的 `dataclass` 实例（`frozen=True`），运行时无法意外修改。

### 1.1 YAML 结构层级

```
config.yaml                            ← 入口，通过 --config 参数指定
│
├── experiment_name: <str>             ← 顶层：实验标识
├── seed: <int>                        ← 顶层：随机种子
│
├── system:                            ← SystemConfig
│   ├── gpu_memory_fraction: <float>
│   ├── num_workers: <int>
│   └── log_level: <str>
│
├── data:                              ← DataConfig
│   ├── raw_dir: <str>
│   ├── crop_size: <int>
│   ├── overlap: <int>
│   └── pre_crop: <bool>
│
├── augmentation:                      ← AugmentationConfig
│   ├── normalize: <str>
│   ├── horizontal_flip: <float>
│   ├── vertical_flip: <float>
│   ├── rotation_90: <bool>
│   └── brightness_contrast: <float>
│
├── model:                             ← ModelConfig
│   ├── encoder: <str>
│   ├── encoder_weights: <str|null>
│   ├── classes: <int>                 ← 固定 1，不可改
│   ├── activation: <str|null>
│   └── threshold: <float>
│
├── train:                             ← TrainConfig
│   ├── batch_size: <int>
│   ├── epochs: <int>
│   ├── learning_rate: <float>
│   ├── optimizer: <str>
│   ├── loss: <str>
│   ├── amp: <bool>
│   ├── grad_accumulation: <int>
│   ├── lr_scheduler: <str>
│   ├── checkpoint_dir: <str>
│   └── log_dir: <str>
│
└── inference:                         ← InferenceConfig
    ├── window_size: <int>
    ├── overlap: <int>
    ├── batch_size: <int>
    ├── output_mask_dir: <str>
    └── output_contour_dir: <str>
```

### 1.2 路径解析规则

| 路径类型 | 行为 | 示例 |
|---------|------|------|
| 绝对路径 | 直接使用 | `D:/Building_seg/checkpoints` |
| 相对路径 | 自动基于项目根目录解析 | `checkpoints` → `<项目根>/checkpoints` |
| 环境变量 | `data.raw_dir` 未配置时尝试读取 `BUILDING_DATA_DIR` | `set BUILDING_DATA_DIR=D:\data` |
| YAML 中未知字段 | 忽略并打印警告 | 不会导致加载失败 |

### 1.3 加载流程

```
YAML 文件 ──→ safe_load 解析 ──→ 递归构造 dataclass ──→ 路径后处理（解析相对路径）
                                                                  │
                                                                  ▼
                                                      _validate_config() 校验
                                                                  │
                                                                  ▼
                                                          返回冻结 Config 对象
```

### 1.4 配置快照

训练启动时会自动在 `configs/` 目录下保存一份配置快照，文件名为 `config_<时间戳>.yaml`（如 `config_20260614_093015.yaml`）。快照记录了训练时的完整配置，便于实验复现。

---

## 2. 各节详解

### 2.1 顶层配置

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `experiment_name` | `str` | ✅ 是 | 实验名称，用于区分不同训练实验，会出现在日志前缀和检查点命名中 |
| `seed` | `int` | 否（默认 42） | 全局随机种子，固定后可保证模型初始化、数据增强和训练/验证集划分的可复现性 |

**示例**：

```yaml
experiment_name: building_extract_v1
seed: 42
```

---

### 2.2 system — 系统配置

对应代码：`src/config.py` → `SystemConfig`

| 参数 | 类型 | 默认值 | 取值范围 | 说明 |
|------|------|--------|---------|------|
| `gpu_memory_fraction` | `float` | `0.75` | `(0, 1]` | 进程可用的 GPU 显存比例上限。0.75 表示为办公软件预留约 1 GB（GTX 1050 Ti 4 GB × 0.75 = 3 GB 可用）。若需同时运行其他 GPU 程序，可适当降低 |
| `num_workers` | `int` | `4` | `≥ 0` | DataLoader 子进程数。**Windows 下有 spawn 开销**，建议设为 0~4；设 0 表示主进程加载。过大会导致启动缓慢 |
| `log_level` | `str` | `"INFO"` | `DEBUG` / `INFO` / `WARNING` / `ERROR` | 全局日志级别。`DEBUG` 输出详细调试信息；`INFO` 输出常规进度；`WARNING` 仅输出警告和错误 |

**示例**：

```yaml
system:
  gpu_memory_fraction: 0.75
  num_workers: 4
  log_level: INFO
```

---

### 2.3 data — 数据配置

对应代码：`src/config.py` → `DataConfig`

| 参数 | 类型 | 默认值 | 取值范围 | 说明 |
|------|------|--------|---------|------|
| `raw_dir` | `str` | `""` | 有效路径 | 数据集根目录。**唯一必改项**。支持绝对路径、相对路径（基于项目根目录）、环境变量 `BUILDING_DATA_DIR`（优先级：YAML > 环境变量） |
| `crop_size` | `int` | `256` | `128 / 256 / 512`，建议 2 的幂 | 训练/推理时从大图裁剪的子图尺寸（像素）。**直接影响显存**：256→显存约 0.3 GB，512→显存约 1.2 GB |
| `overlap` | `int` | `64` | `≥ 0`，建议为 `crop_size` 的 1/4 | 滑动窗口重叠像素数。增大可减少拼接伪影，但增加计算量。设 0 则无重叠 |
| `pre_crop` | `bool` | `false` | `true` / `false` | 是否使用离线预切分。`false`（在线切分）：训练时随机裁剪，验证时网格裁剪；`true`（离线切分）：需预先运行切分脚本 |

**示例**：

```yaml
data:
  raw_dir: "D:/Data/Massachusetts_Buildings/tiff_datasets"
  crop_size: 256
  overlap: 64
  pre_crop: false
```

**数据集目录结构要求**：

```
<raw_dir>/
├── train/              # 训练影像 (.tif)
├── train_labels/       # 训练掩膜 (.tif)
├── val/                # 验证影像 (.tif)
├── val_labels/         # 验证掩膜 (.tif)
├── test/               # 测试影像 (.tif)
└── test_labels/        # 测试掩膜 (.tif)
```

---

### 2.4 augmentation — 数据增强配置

对应代码：`src/config.py` → `AugmentationConfig`

| 参数 | 类型 | 默认值 | 取值范围 | 说明 |
|------|------|--------|---------|------|
| `normalize` | `str` | `"imagenet"` | `"imagenet"` / `"0_1"` | 归一化方式。`imagenet`：mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]；`0_1`：简单缩放到 [0, 1] 区间 |
| `horizontal_flip` | `float` | `0.5` | `[0, 1]` | 随机水平翻转概率。0 表示不做水平翻转 |
| `vertical_flip` | `float` | `0.5` | `[0, 1]` | 随机垂直翻转概率。0 表示不做垂直翻转 |
| `rotation_90` | `bool` | `true` | `true` / `false` | 是否启用 90° 倍数随机旋转（0/90/180/270 度之一）。对建筑物方向不敏感，建议开启 |
| `brightness_contrast` | `float` | `0.2` | `[0, 1]` | 亮度/对比度随机调整的最大幅度。0.2 表示在原图基础上变化 ±20%。设 0 则不做调整 |

**示例**：

```yaml
augmentation:
  normalize: imagenet
  horizontal_flip: 0.5
  vertical_flip: 0.5
  rotation_90: true
  brightness_contrast: 0.2
```

---

### 2.5 model — 模型配置

对应代码：`src/config.py` → `ModelConfig`

| 参数 | 类型 | 默认值 | 取值范围 | 说明 |
|------|------|--------|---------|------|
| `encoder` | `str` | `"mobilenet_v2"` | SMP 支持的编码器名 | 编码器骨干网络。可选值取决于 SMP 0.3.2 支持的编码器，常见的有：`mobilenet_v2`（推荐）、`resnet18`、`resnet34`、`resnet50`、`efficientnet-b0` 等。更换编码器需相应调整 `batch_size` 和 `crop_size` |
| `encoder_weights` | `str` 或 `null` | `"imagenet"` | `"imagenet"` / `null` / `"none"` / `""` | 预训练权重。`"imagenet"` 加载 ImageNet 预训练权重（推荐）；`null`/`"none"`/`""` 为随机初始化（仅在没有预训练权重可用时使用） |
| `classes` | `int` | `1` | **固定 1，不可改** | 分割类别数。建筑物提取为二分类（建筑物 / 背景），输出单通道 logits。配置文件可写其他值但会被警告并忽略 |
| `activation` | `str` 或 `null` | `null` | `null` / `"sigmoid"` / `"softmax"` | 输出层激活函数。`null` 表示输出 logits，由损失函数内部处理 Sigmoid。设为 `"sigmoid"` 则直接输出概率 |
| `threshold` | `float` | `0.6` | `[0.3, 0.7]` | 二值化阈值，将概率图转为二值掩膜。**0.5 偏保守**（更多像素判为建筑物，召回率高但精确率低）；**0.6~0.7 偏激进**（精确率高但召回率低）。推荐从 0.6 起步 |

**示例**：

```yaml
model:
  encoder: mobilenet_v2
  encoder_weights: imagenet
  classes: 1
  activation: null
  threshold: 0.6
```

---

### 2.6 train — 训练配置

对应代码：`src/config.py` → `TrainConfig`

| 参数 | 类型 | 默认值 | 取值范围 | 说明 |
|------|------|--------|---------|------|
| `batch_size` | `int` | `2` | `1~4`（4 GB 显存） | 训练批次大小。每增大 1，显存约增 0.2 GB。**GTX 1050 Ti 建议 ≤4**。搭配 `grad_accumulation` 可模拟更大的有效批次 |
| `epochs` | `int` | `50` | `≥ 1` | 总训练轮数。50 轮约需 30 分钟（GTX 1050 Ti）；初期验证可用 1~5 轮快速检查流程 |
| `learning_rate` | `float` | `1e-4` | `[1e-6, 1e-1]` | 初始学习率。Adam 优化器常用 `1e-4`；SGD 常用 `1e-2~1e-3`。过大会导致不收敛，过小则收敛缓慢 |
| `optimizer` | `str` | `"adam"` 在代码中，config.yaml 实际设为 `"adam"` | `"adam"` / `"sgd"` | 优化器类型。`adam` 自适应学习率，收敛快，推荐；`sgd` 需要手动调 `learning_rate`，收敛慢但泛化性可能更好 |
| `loss` | `str` | `"dice"` | `"dice"` / `"bce"` / `"dice+bce"` | 损失函数。`dice`：直接优化 IoU，对类别不平衡不敏感；`bce`：二元交叉熵，收敛稳定；`dice+bce`：组合损失，兼顾两者优势 |
| `amp` | `bool` | `true` | `true` / `false` | 混合精度训练（Automatic Mixed Precision）。**强烈建议开启**：显存节省约 30%，速度提升约 20%，精度几乎无损 |
| `grad_accumulation` | `int` | `4` 在代码中，config.yaml 设为 `1` | `≥ 1` | 梯度累积步数。例如 batch_size=2 + grad_accumulation=4 → 有效 batch=8。可在不增加显存的情况下稳定梯度。设为 `1` 则不累积 |
| `lr_scheduler` | `str` | `"cosine"` | `"cosine"` / `"plateau"` | 学习率调度策略。`cosine`：余弦退火，从初始值平滑衰减至 0；`plateau`：验证损失不下降时自动降低学习率 |
| `checkpoint_dir` | `str` | `"checkpoints"` | 有效路径 | 检查点保存目录。支持相对路径（基于项目根目录）和绝对路径。训练时在此保存 `best_model.pth` 和 `checkpoint_epoch_XXX.pth` |
| `log_dir` | `str` | `"logs"` | 有效路径 | 日志和 TensorBoard 事件文件保存目录。支持相对路径和绝对路径 |

**示例**：

```yaml
train:
  batch_size: 2
  epochs: 50
  learning_rate: 0.0001
  optimizer: adam
  loss: dice
  amp: true
  grad_accumulation: 4
  lr_scheduler: cosine
  checkpoint_dir: checkpoints
  log_dir: logs
```

---

### 2.7 inference — 推理配置

对应代码：`src/config.py` → `InferenceConfig`

| 参数 | 类型 | 默认值 | 取值范围 | 说明 |
|------|------|--------|---------|------|
| `window_size` | `int` | `256` | 建议与 `data.crop_size` 一致 | 推理滑窗尺寸（像素）。应与训练时的裁剪尺寸保持一致，否则可能影响拼接效果 |
| `overlap` | `int` | `64` | `≥ 0` | 推理滑窗重叠像素数。用于高斯加权融合消除拼接缝隙。设为窗口大小的 1/4 可获得良好效果 |
| `batch_size` | `int` | `8` | `1~16`（4 GB 显存） | 推理批次大小。纯前向传播无梯度，可适当增大。GTX 1050 Ti 在 256×256 窗口下≤8 安全 |
| `output_mask_dir` | `str` | `"outputs/masks"` | 有效路径 | 分割掩膜输出目录。支持相对路径和绝对路径。输出文件名格式：`<影像名>_mask.tif` |
| `output_contour_dir` | `str` | `"outputs/contours"` | 有效路径 | 轮廓矢量输出目录。支持相对路径和绝对路径。输出格式：GeoJSON (`.geojson`) 和 Shapefile (`.shp`) |

**示例**：

```yaml
inference:
  window_size: 256
  overlap: 64
  batch_size: 8
  output_mask_dir: outputs/masks
  output_contour_dir: outputs/contours
```

---

## 3. 参数速查表

### 3.1 完整参数速查

| 参数路径 | 类型 | 默认值 | 取值范围 | 显存影响 |
|---------|------|--------|---------|---------|
| `experiment_name` | `str` | —（必填） | 任意字符串 | — |
| `seed` | `int` | `42` | 任意整数 | — |
| `system.gpu_memory_fraction` | `float` | `0.75` | `(0, 1]` | ⭐⭐ |
| `system.num_workers` | `int` | `4` | `≥ 0` | ⭐（内存） |
| `system.log_level` | `str` | `"INFO"` | `DEBUG/INFO/WARNING/ERROR` | — |
| `data.raw_dir` | `str` | `""` | 有效路径 | — |
| `data.crop_size` | `int` | `256` | `128/256/512` | ⭐⭐⭐⭐⭐ |
| `data.overlap` | `int` | `64` | `≥ 0` | ⭐⭐ |
| `data.pre_crop` | `bool` | `false` | `true/false` | — |
| `augmentation.normalize` | `str` | `"imagenet"` | `"imagenet"/"0_1"` | — |
| `augmentation.horizontal_flip` | `float` | `0.5` | `[0, 1]` | — |
| `augmentation.vertical_flip` | `float` | `0.5` | `[0, 1]` | — |
| `augmentation.rotation_90` | `bool` | `true` | `true/false` | — |
| `augmentation.brightness_contrast` | `float` | `0.2` | `[0, 1]` | — |
| `model.encoder` | `str` | `"mobilenet_v2"` | SMP 编码器名 | ⭐⭐⭐⭐ |
| `model.encoder_weights` | `str\|null` | `"imagenet"` | `"imagenet"/null/"none"/""` | — |
| `model.classes` | `int` | `1` | 固定 1 | — |
| `model.activation` | `str\|null` | `null` | `null/"sigmoid"` | — |
| `model.threshold` | `float` | `0.6` | `[0.3, 0.7]` | — |
| `train.batch_size` | `int` | `2` | `1~4`（4 GB） | ⭐⭐⭐⭐ |
| `train.epochs` | `int` | `50` | `≥ 1` | —（时间） |
| `train.learning_rate` | `float` | `1e-4` | `[1e-6, 1e-1]` | — |
| `train.optimizer` | `str` | `"adam"` | `"adam"/"sgd"` | ⭐ |
| `train.loss` | `str` | `"dice"` | `"dice"/"bce"/"dice+bce"` | — |
| `train.amp` | `bool` | `true` | `true/false` | ⭐⭐⭐ |
| `train.grad_accumulation` | `int` | `4` | `≥ 1` | —（等效 batch） |
| `train.lr_scheduler` | `str` | `"cosine"` | `"cosine"/"plateau"` | — |
| `train.checkpoint_dir` | `str` | `"checkpoints"` | 有效路径 | — |
| `train.log_dir` | `str` | `"logs"` | 有效路径 | — |
| `inference.window_size` | `int` | `256` | 建议 = crop_size | ⭐⭐⭐⭐ |
| `inference.overlap` | `int` | `64` | `≥ 0` | ⭐⭐ |
| `inference.batch_size` | `int` | `8` | `1~16`（4 GB） | ⭐⭐⭐ |
| `inference.output_mask_dir` | `str` | `"outputs/masks"` | 有效路径 | — |
| `inference.output_contour_dir` | `str` | `"outputs/contours"` | 有效路径 | — |

### 3.2 显存影响评级说明

| 评级 | 含义 |
|------|------|
| ⭐⭐⭐⭐⭐ | 决定性因素，改动直接决定能否运行 |
| ⭐⭐⭐⭐ | 显著影响，改动 50% 可能触发 OOM |
| ⭐⭐⭐ | 中等影响，改动后需配合其他参数调整 |
| ⭐⭐ | 轻微影响，大多情况下无需关注 |
| ⭐ | 几乎不影响显存 |
| — | 无影响 |

---

## 4. 典型配置示例

### 4.1 快速功能验证（3 分钟跑通）

适用场景：验证环境、检查代码流程、调试。

```yaml
experiment_name: quick_test
seed: 42

data:
  raw_dir: "D:/Data/Massachusetts_Buildings/tiff_datasets"
  crop_size: 128
  overlap: 32
  pre_crop: false

augmentation:
  normalize: imagenet
  horizontal_flip: 0.0       # 关闭翻转
  vertical_flip: 0.0
  rotation_90: false          # 关闭旋转
  brightness_contrast: 0.0    # 关闭亮度调整

model:
  encoder: mobilenet_v2
  encoder_weights: imagenet
  classes: 1
  activation: null
  threshold: 0.6

train:
  batch_size: 1               # 最小批次
  epochs: 3                   # 仅 3 轮
  learning_rate: 0.0001
  optimizer: adam
  loss: dice
  amp: true
  grad_accumulation: 1
  lr_scheduler: cosine
  checkpoint_dir: checkpoints
  log_dir: logs

inference:
  window_size: 128
  overlap: 32
  batch_size: 4
  output_mask_dir: outputs/masks
  output_contour_dir: outputs/contours

system:
  gpu_memory_fraction: 0.75
  num_workers: 0               # Windows 下单进程避免 spawn 开销
  log_level: DEBUG             # 详细日志
```

**特点**：关闭所有数据增强，最小 batch，3 轮训练，约 3 分钟完成。

---

### 4.2 正式训练（约 30 分钟，推荐）

适用场景：获得可用于推理的模型。

```yaml
experiment_name: production_train
seed: 42

data:
  raw_dir: "D:/Data/Massachusetts_Buildings/tiff_datasets"
  crop_size: 256
  overlap: 64
  pre_crop: false

augmentation:
  normalize: imagenet
  horizontal_flip: 0.5
  vertical_flip: 0.5
  rotation_90: true
  brightness_contrast: 0.2

model:
  encoder: mobilenet_v2
  encoder_weights: imagenet
  classes: 1
  activation: null
  threshold: 0.6

train:
  batch_size: 2
  epochs: 50
  learning_rate: 0.0001
  optimizer: adam
  loss: dice
  amp: true
  grad_accumulation: 4
  lr_scheduler: cosine
  checkpoint_dir: checkpoints
  log_dir: logs

inference:
  window_size: 256
  overlap: 64
  batch_size: 8
  output_mask_dir: outputs/masks
  output_contour_dir: outputs/contours

system:
  gpu_memory_fraction: 0.75
  num_workers: 4
  log_level: INFO
```

**特点**：标准数据增强 + Dice Loss + AMP + 梯度累积，峰值显存约 277 MB，训练约 30 分钟。

---

### 4.3 推理部署（仅推理，不训练）

适用场景：已有训练好的模型，仅需对新影像进行推理。

```yaml
experiment_name: inference_only
seed: 42

data:
  raw_dir: ""                  # 推理可留空（不校验）
  crop_size: 256
  overlap: 64
  pre_crop: false

augmentation:
  normalize: imagenet
  horizontal_flip: 0.0         # 推理不增强
  vertical_flip: 0.0
  rotation_90: false
  brightness_contrast: 0.0

model:
  encoder: mobilenet_v2
  encoder_weights: null        # 推理时不加载预训练权重
  classes: 1
  activation: null
  threshold: 0.6               # 可根据需要调整

train:
  batch_size: 2
  epochs: 1
  learning_rate: 0.0001
  optimizer: adam
  loss: dice
  amp: false                   # 推理不使用 AMP
  grad_accumulation: 1
  lr_scheduler: cosine
  checkpoint_dir: checkpoints
  log_dir: logs

inference:
  window_size: 256
  overlap: 64
  batch_size: 8
  output_mask_dir: outputs/masks
  output_contour_dir: outputs/contours

system:
  gpu_memory_fraction: 0.8     # 推理可适当放宽
  num_workers: 0
  log_level: INFO
```

**使用命令**：

```bash
python main.py --mode inference --config configs/config_inference.yaml \
  --model checkpoints/best_model.pth --input-dir D:/new_images/ \
  --export-shape --export-geojson
```

---

## 5. 调参建议

### 5.1 按场景推荐

| 场景 | 目标 | 关键调整 |
|------|------|---------|
| **显存紧张**（OOM） | 能跑起来 | `crop_size: 128`、`batch_size: 1`、`amp: true`、关闭 `rotation_90` |
| **追求精度** | 提高 IoU | `epochs: 50+`、`loss: dice+bce`、`lr_scheduler: plateau`、正常增强 |
| **追求速度** | 缩短训练时间 | `batch_size: 4`、`grad_accumulation: 1`、`crop_size: 128`、减少 `epochs` |
| **推理加速** | 快速处理大批量 | `inference.batch_size: 16`（需确认不 OOM）、减小 `overlap` |
| **更精准的掩膜** | 减少误检 | `model.threshold: 0.7`（更激进过滤） |
| **更完整的掩膜** | 减少漏检 | `model.threshold: 0.5`（更保守保留） |

### 5.2 损失函数选择指南

| 损失函数 | 优点 | 缺点 | 适用场景 |
|---------|------|------|---------|
| `dice` | 直接优化 IoU，对类别不平衡鲁棒 | 梯度可能不稳定 | 建筑物像素占比较小（推荐起步） |
| `bce` | 收敛稳定，梯度平滑 | 对类别不平衡敏感 | 建筑物与背景面积相当的场景 |
| `dice+bce` | 结合两者优势 | 计算稍多 | 追求最高精度时使用 |

### 5.3 编码器选择

| 编码器 | 参数量 | 显存占用 | 推理速度 | 推荐场景 |
|--------|--------|---------|---------|---------|
| `mobilenet_v2` | ~2.2M | 低 | 快 | **GTX 1050 Ti 首选**，精度-效率最佳平衡点 |
| `resnet18` | ~11.7M | 中 | 中 | 稍高精度需求，4 GB 显存仍可运行 |
| `resnet34` | ~21.8M | 中高 | 中 | 需降低 `batch_size` 和 `crop_size` |
| `efficientnet-b0` | ~5.3M | 中 | 中 | MobileNetV2 替代方案 |

### 5.4 有效批次大小速算

有效批次 = `train.batch_size` × `train.grad_accumulation`

| batch_size | grad_accumulation | 有效批次 | 显存 | 适用显卡 |
|------------|------------------|---------|------|---------|
| 1 | 8 | 8 | 最低 | 2 GB 显存 |
| 2 | 4 | 8 | 低 | 4 GB 显存（推荐） |
| 4 | 2 | 8 | 中 | 6 GB 显存 |
| 8 | 1 | 8 | 高 | 8 GB+ 显存 |

### 5.5 训练日志中监控的关键信号

```
# 正常训练
train_loss: 下降趋势（从 ~0.8 降至 ~0.1）
val_loss:   先降后平（最低约 0.35~0.40）
peak_mem:   稳定（~277 MB，GTX 1050 Ti）

# 异常信号
train_loss 不下降      → 学习率太小或太大，尝试 1e-3 或 1e-5
val_loss 持续上升      → 过拟合，增加数据增强或减小 epochs
train_loss=NaN         → 学习率爆炸，降低 10 倍
peak_mem 突然飙升     → 检查 batch_size × crop_size 组合
val_loss 剧烈震荡     → batch_size 太小，增大 grad_accumulation
```

---

> **文档结束** | 故障排除见 [TROUBLESHOOTING.md]。
