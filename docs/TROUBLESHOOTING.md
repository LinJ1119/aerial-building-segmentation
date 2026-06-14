# Building_seg — 故障排除指南

> **版本**：v1.0.0 | **更新日期**：2026-06-14 | **目标读者**：所有用户
>
> **编写依据**：GB/T 8567-2006 操作手册异常处理章节、项目文档编写标准规范 DOC-STD-001

---

## 目录

- [1. 环境问题](#1-环境问题)
  - [1.1 CUDA 不可用](#11-cuda-不可用)
  - [1.2 rasterio 导入失败（Windows GDAL 依赖）](#12-rasterio-导入失败windows-gdal-依赖)
  - [1.3 Conda 环境创建失败](#13-conda-环境创建失败)
  - [1.4 PyTorch 与 SMP 版本不兼容](#14-pytorch-与-smp-版本不兼容)
- [2. 训练问题](#2-训练问题)
  - [2.1 显存溢出（OOM）](#21-显存溢出oom)
  - [2.2 Loss 不下降或震荡剧烈](#22-loss-不下降或震荡剧烈)
  - [2.3 Loss 变成 NaN](#23-loss-变成-nan)
  - [2.4 训练被中断后的恢复](#24-训练被中断后的恢复)
  - [2.5 PIL ANTIALIAS 警告](#25-pil-antialias-警告)
- [3. 推理问题](#3-推理问题)
  - [3.1 掩膜全黑或全白](#31-掩膜全黑或全白)
  - [3.2 推理速度异常慢](#32-推理速度异常慢)
  - [3.3 checkpoint 加载失败](#33-checkpoint-加载失败)
- [4. 输出问题](#4-输出问题)
  - [4.1 矢量导出失败（Permission denied）](#41-矢量导出失败permission-denied)
  - [4.2 Shapefile 写入失败（NoneType 错误）](#42-shapefile-写入失败nonetype-错误)
  - [4.3 矢量与掩膜空间位置偏移](#43-矢量与掩膜空间位置偏移)
  - [4.4 掩膜输出不包含坐标系信息](#44-掩膜输出不包含坐标系信息)
  - [4.5 GeoJSON/Shapefile 属性字段值异常（Fiona 警告）](#45-geojsonshapefile-属性字段值异常fiona-警告)

---

## 1. 环境问题

### 1.1 CUDA 不可用

**现象**：

```
❌ CUDA 不可用，请检查驱动和 PyTorch 安装
```

或执行 `python -c "import torch; print(torch.cuda.is_available())"` 输出 `False`。

**原因**：
1. NVIDIA 显卡驱动未安装或版本过旧（CUDA 11.3 需要驱动版本 ≥ 465）
2. PyTorch 安装的是 CPU-only 版本（`torch.__version__` 不含 `+cu113` 后缀）
3. CUDA 工具包版本与 PyTorch 编译版本不匹配

**解决方案**：

```bash
# 第一步：确认驱动情况
nvidia-smi

# 第二步：确认 PyTorch CUDA 版本
python -c "import torch; print(torch.version.cuda)"   # 应输出 11.3

# 第三步：若版本错误，卸载后重装 CUDA 版本
pip uninstall torch torchvision torchaudio -y
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1+cu113 \
  -f https://download.pytorch.org/whl/torch_stable.html
```

**预防措施**：安装 PyTorch 前先用 `nvidia-smi` 确认右上角 `CUDA Version` 字段，选择与该版本匹配的 PyTorch 构建。

---

### 1.2 rasterio 导入失败（Windows GDAL 依赖）

**现象**：

```
ImportError: DLL load failed while importing _io: 找不到指定的程序
```

或安装 `rasterio` 后无法 `import rasterio`。

**原因**：`rasterio` 依赖 GDAL 的 C 扩展库。Windows 下纯 pip 安装可能缺少必需的 DLL 文件（特别是 Visual C++ 运行时）。

**解决方案**：

```bash
# 方案 A：使用 Conda 安装（推荐，自动解决 GDAL 依赖）
conda install -c conda-forge rasterio=1.3.10

# 方案 B：pip 强制使用预编译 wheel
pip install rasterio==1.3.10 --only-binary rasterio

# 方案 C：手动安装 GDAL 后再装 rasterio
# 从 https://www.gisinternals.com/release.php 下载对应版本的 GDAL
```

**预防措施**：优先使用 `environment.yml`（Conda 方式）创建环境，已内置正确的 channel 配置。若使用 pip，确保系统已安装 [Visual C++ 2015-2022 Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)。

---

### 1.3 Conda 环境创建失败

**现象**：

```
CondaHTTPError: HTTP 000 CONNECTION FAILED
```

或 `Solving environment` 阶段长时间无进度（超过 10 分钟）。

**原因**：默认 conda 源（`repo.anaconda.com`）在国内访问不稳定，或 conda-forge 通道连接超时。

**解决方案**：

```bash
# 方案 A：使用清华镜像（environment.yml 已配置）
# 确认 .condarc 中有镜像配置：
conda config --show channels

# 方案 B：手动指定 conda-forge 镜像创建
conda env create -f environment.yml \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/

# 方案 C：先恢复默认配置再重试
conda config --remove-key channels
conda env create -f environment.yml
```

**预防措施**：`environment.yml` 已内置 `mirrors.tuna.tsinghua.edu.cn` 通道。如仍失败，可科学上网后重试，或更换其他镜像站（如阿里云、中科大）。

---

### 1.4 PyTorch 与 SMP 版本不兼容

**现象**：

```
AttributeError: module 'segmentation_models_pytorch' has no attribute 'Unet'
```

或模型构建时报类型错误 `TypeError: __init__() got an unexpected keyword argument`。

**原因**：Segmentation Models PyTorch (SMP) 的 API 在不同版本间有变化。SMP 0.3.2 要求 PyTorch ≥ 1.10。

**解决方案**：

```bash
# 检查版本
python -c "import segmentation_models_pytorch as smp; print(smp.__version__)"
python -c "import torch; print(torch.__version__)"

# SMP 应为 0.3.2，PyTorch 应为 1.12.1
# 若不对，重装：
pip install segmentation-models-pytorch==0.3.2 --force-reinstall
```

**预防措施**：严格遵照 `requirements.txt` 中的精确版本安装，**不要使用 `pip install segmentation-models-pytorch`（不指定版本号）**。

---

## 2. 训练问题

### 2.1 显存溢出（OOM）

**现象**：

```
RuntimeError: CUDA out of memory. Tried to allocate XX MiB
  (GPU 0; 4.00 GiB total capacity; XX GiB already allocated)
```

或训练在首个 batch 直接中断退出。

**原因**：`crop_size` 和 `batch_size` 的组合超出了可用显存。在 GTX 1050 Ti（4 GB）上，默认配置峰值约 277 MB，但增大参数后可能飙升。

**解决方案**（按优先级依次尝试，每次只改一项）：

```yaml
# config.yaml 修改优先级

# 方案 1：减小 batch_size（最安全，几乎不影响精度）
train:
  batch_size: 1

# 方案 2：减小裁剪尺寸（可能轻微影响精度）
data:
  crop_size: 128

# 方案 3：关闭旋转增强（节省约 15% 显存）
augmentation:
  rotation_90: false

# 方案 4：降低显存比例上限
system:
  gpu_memory_fraction: 0.6
```

**显存占用估算**（GTX 1050 Ti，256×256，batch_size=2，AMP 开启）：

| 配置 | 显存占用 | 安全性 |
|------|---------|--------|
| crop_size=256, batch=2, amp=on（默认） | ~277 MB | ✅ 安全 |
| crop_size=256, batch=4, amp=on | ~550 MB | ✅ 安全 |
| crop_size=512, batch=2, amp=on | ~1.2 GB | ⚠️ 可运行 |
| crop_size=512, batch=4, amp=off | ~3.5 GB | ❌ 危险 |

**预防措施**：默认配置已验证安全。增大 `batch_size` 或 `crop_size` 前先小幅递增并观察 `peak_mem` 日志。

---

### 2.2 Loss 不下降或震荡剧烈

**现象**：

```
Epoch 000/50 - train_loss: 0.7500, val_loss: 0.7700
Epoch 005/50 - train_loss: 0.7400, val_loss: 0.7600    ← 几乎没降
```

或每 epoch 的 `train_loss` 在 0.5 到 0.8 之间大幅来回波动。

**原因**：
1. **学习率过大**：loss 来回震荡，无法收敛
2. **学习率过小**：loss 缓慢下降但极其缓慢，50 epoch 后仍未收敛
3. **batch_size 太小**：每个 batch 的梯度方向不稳定
4. **数据增强过强**：训练集和验证集分布差异过大

**解决方案**：

```yaml
# 学习率过大 → 降 10 倍
train:
  learning_rate: 0.00001       # 原 0.0001 → 降至 1e-5

# 学习率过小 → 升 10 倍
train:
  learning_rate: 0.001          # 原 0.0001 → 升至 1e-3

# batch_size 太小 → 增大梯度累积
train:
  batch_size: 2
  grad_accumulation: 8          # 有效 batch = 16，梯度更稳定

# 数据增强过强 → 降低强度
augmentation:
  brightness_contrast: 0.05     # 降低亮度和对比度幅度
  horizontal_flip: 0.3          # 降低翻转概率
```

**正常训练曲线参考**（137 train, 4 val, 50 epochs）：

```
Epoch 000: train_loss=0.75, val_loss=0.77
Epoch 010: train_loss=0.30, val_loss=0.45
Epoch 030: train_loss=0.15, val_loss=0.38
Epoch 049: train_loss=0.08, val_loss=0.36
```

**预防措施**：先用 `config_test.yaml`（epochs=3）跑快速验证，确认 loss 下降趋势后再进行正式训练。

---

### 2.3 Loss 变成 NaN

**现象**：

```
Epoch 001/50 - train_loss: nan, val_loss: nan
```

**原因**：
1. **学习率过高**（最常见）：Adam 下 `lr ≥ 0.01` 极易导致梯度爆炸
2. **损失函数中使用了对数操作**，而输入值超出合法范围（如概率 < 0 或 > 1）
3. **数据中存在异常值**（影像像素值异常）

**解决方案**：

```yaml
# 第一步：大幅降低学习率
train:
  learning_rate: 0.00001      # 降至 1e-5

# 第二步：切换到 BCE（更稳定）
train:
  loss: bce

# 第三步：检查数据
# 逐张检查是否有全黑/全白/损坏的影像
python -c "
import rasterio, os
d = 'D:/Data/Massachusetts_Buildings/tiff_datasets/train'
for f in os.listdir(d)[:5]:
    with rasterio.open(os.path.join(d,f)) as src:
        arr = src.read()
        print(f'{f}: min={arr.min()}, max={arr.max()}, shape={arr.shape}')
"
```

**预防措施**：从默认 `lr=1e-4` 起步，不要激进增大学习率。若必须尝试大学习率，先用 1 个 epoch 验证。

---

### 2.4 训练被中断后的恢复

**现象**：训练过程中按 `Ctrl+C` 或意外断电后，希望从上次位置继续训练。

**原因**：程序已实现中断捕获机制——收到中断信号后会自动保存 `emergency_epoch_XXX.pth`。但当前版本暂不支持从 `emergency` 检查点自动恢复训练。

**解决方案**：

```bash
# 第一步：检查是否有紧急检查点
ls checkpoints/emergency_epoch_*.pth

# 第二步：使用该模型对新数据做推理（仍可使用）
python main.py --mode inference --config configs/config.yaml \
  --model checkpoints/emergency_epoch_000.pth \
  --input-dir D:/data/test/

# 第三步：从头重新训练（当前版本不支持断点续训）
python main.py --mode train --config configs/config.yaml
```

**预防措施**：
- 正式训练时确保电脑不自动休眠/关机
- 使用 `config_test.yaml`（epochs=3）快速跑通后再进行长时间训练
- 后续版本将支持从 `checkpoint_epoch_XXX.pth` 自动恢复训练

---

### 2.5 PIL ANTIALIAS 警告

**现象**：

```
WARNING: module 'PIL.Image' has no attribute 'ANTIALIAS'
```

**原因**：训练中保存样本对比图时，Albumentations 内部使用了 Pillow 10.x 中已移除的 `ANTIALIAS` 常量（Pillow 10.0+ 将常量重命名为 `LANCZOS`）。

**影响**：**完全不影响训练、不影响模型精度、不影响推理结果**。仅是一个无害的兼容性警告信息，在训练日志中会出现但不会导致任何功能异常。

**解决方案**（可选，不处理也无妨）：

```bash
# 降级 Pillow 到 9.x 消除警告
pip install pillow==9.5.0

# 或忽略该警告（推荐）
python -W ignore::DeprecationWarning main.py --mode train --config configs/config.yaml
```

**预防措施**：忽略即可。该警告已被标记为已知无害项，无需处理。

---

## 3. 推理问题

### 3.1 掩膜全黑或全白

**现象**：推理输出的掩膜（PNG/TIF）全部为黑色或全部为白色，看不到任何建筑物轮廓。

**原因**：
1. **阈值设置不当**：`model.threshold` 过小导致全白（所有像素判为建筑物），过大导致全黑（所有像素判为背景）
2. **未加载正确的模型**：checkpoint 文件损坏或训练不充分
3. **输入影像与训练数据分布差异过大**（如不同城市、不同分辨率的影像）

**解决方案**：

```bash
# 第一步：调整阈值并重新推理
python main.py --mode inference --config configs/config.yaml \
  --model checkpoints/best_model.pth \
  --image D:/data/test_image.tif \
  --threshold 0.5            # ← 尝试不同阈值：0.3, 0.4, 0.5, 0.6, 0.7

# 第二步：验证模型是否正常
python src/check_env.py       # 确认模型构建和前向传播通过

# 第三步：检查概率图的统计信息
python -c "
import torch, rasterio
from src.model import load_checkpoint, build_model
# 加载模型并推理一张图，输出概率图的 min/mean/max
"
```

**阈值选择经验**：

| 阈值 | 效果 | 适用场景 |
|------|------|---------|
| 0.3~0.4 | 保守：更多像素判为建筑物，轮廓更完整，但误检增加 | 需要完整建筑物覆盖 |
| 0.5~0.6（推荐） | 平衡：精确率与召回率折中 | 大多数场景 |
| 0.7~0.8 | 激进：仅高分像素判为建筑物，轮廓精确但可能漏检 | 追求高精确率 |

**预防措施**：推荐从 `threshold=0.6` 起步，根据目测效果上下微调 0.05。

---

### 3.2 推理速度异常慢

**现象**：单张 1500×1500 影像推理超过 30 秒（正常约 0.65~2.5 秒）。

**原因**：
1. **首张影像推理包含模型预热**（CUDA kernel 编译，约 2~3 秒），后续影像恢复正常
2. `inference.batch_size` 设置为 1
3. `inference.overlap` 设置过大导致滑窗数量剧增
4. 同时导出 Shapefile + GeoJSON 增加了计算量

**解决方案**：

```yaml
# 增大推理 batch_size（与前向传播有关，影响显存但不大）
inference:
  batch_size: 8               # 默认值，GTX 1050 Ti 安全上限

# 减小重叠（可节省约 30% 时间）
inference:
  overlap: 32                 # 原 64 → 减半，需观察拼接缝隙

# 仅导出一种矢量格式
python main.py --mode inference ... --export-geojson   # 不导出 Shapefile
```

**正常推理速度**（GTX 1050 Ti，1500×1500，256×256 滑窗）：

| 场景 | 单张耗时 |
|------|---------|
| 首张（含 CUDA 预热） | 2.0~2.5 秒 |
| 后续（纯推理） | 0.6~0.7 秒 |
| 推理 + GeoJSON 导出 | +0.5~1.0 秒 |
| 推理 + Shapefile 导出 | +2.0~3.0 秒 |

**预防措施**：预热后的推理速度稳定，如持续缓慢请检查是否有其他 GPU 程序抢占资源。

---

### 3.3 checkpoint 加载失败

**现象**：

```
FileNotFoundError: 检查点文件不存在: checkpoints/best_model.pth
RuntimeError: 加载检查点失败: unexpected key in state_dict
```

**原因**：
1. 路径不存在或使用了错误的相对/绝对路径格式
2. checkpoint 文件损坏（下载中断、磁盘错误）
3. checkpoint 来自不同模型架构（如不同 encoder）

**解决方案**：

```bash
# 第一步：确认文件存在
ls -la checkpoints/best_model.pth

# 第二步：使用绝对路径
python main.py --mode inference --config configs/config.yaml \
  --model "D:/Building_seg20260413/Building_seg/checkpoints/best_model.pth" \
  --image D:/data/test.tif

# 第三步：验证 checkpoint 完整性
python -c "
import torch
ckpt = torch.load('checkpoints/best_model.pth', map_location='cpu')
print('Keys:', list(ckpt.keys()))
print('Epoch:', ckpt.get('epoch'))
print('Model keys count:', len(ckpt.get('model_state_dict', {})))
"
```

**预防措施**：训练日志中会记录 `best_model.pth` 的保存路径。使用绝对路径可避免工作目录不同导致的路径解析问题。

---

## 4. 输出问题

### 4.1 矢量导出失败（Permission denied）

**现象**：

```
ERROR - 处理 xxx.tiff 失败: Deleting D:/xxx/outputs/masks/xxx_mask.tif failed: Permission denied
```

推理成功率为 0/10，全部报 Permission denied 错误。

**原因**：推理模块在写入掩膜前会尝试覆盖已有的同名 `.tif` 文件。若该文件正被其他程序（如 QGIS、Windows 照片查看器、文件资源管理器预览）打开或占用，GDAL/rasterio 删除操作会被 Windows 拒绝。

**解决方案**：

```bash
# 第一步：关闭所有可能占用文件的程序
#   - QGIS / ArcGIS
#   - Windows 照片查看器
#   - 文件资源管理器（带有预览窗格的窗口）
#   - 任何打开 outputs/ 目录的程序

# 第二步：删除旧的输出文件后重新推理
rm -rf outputs/masks/* outputs/contours/*
python main.py --mode inference --config configs/config.yaml \
  --model checkpoints/best_model.pth --input-dir D:/data/test/
```

**预防措施**：推理前确保 `outputs/` 目录下没有正在被其他程序使用的文件。推理期间不要打开输出目录中的文件。

---

### 4.2 Shapefile 写入失败（NoneType 错误）

**现象**：

```
ERROR - 处理 xxx.tiff 失败: 'NoneType' object has no attribute 'open'
```

或 Shapefile 导出中途崩溃。

**原因**：Fiona Shapefile writer 初始化失败。常见原因：
1. `output_contour_dir` 目标目录不存在且创建失败
2. 之前的 writer 未正确关闭（上一次推理异常退出），导致同名 `.shp` 文件被锁定
3. Fiona 版本与 GDAL 版本不兼容

**解决方案**：

```bash
# 第一步：删除旧输出
rm -rf outputs/contours/*

# 第二步：确保目录存在
mkdir -p outputs/contours/test

# 第三步：重试推理
python main.py --mode inference --config configs/config.yaml \
  --model checkpoints/best_model.pth --input-dir D:/data/test/ \
  --export-shape --output-subdir test

# 第四步（若仍失败）：检查 Fiona 与 GDAL 版本兼容性
python -c "
import fiona; print('Fiona:', fiona.__version__)
import rasterio; print('GDAL:', rasterio.__gdal_version__)
"
```

**预防措施**：每次推理使用不同的 `--output-subdir`（如 `test`、`test20260614`），避免文件冲突。

---

### 4.3 矢量与掩膜空间位置偏移

**现象**：在 QGIS 中叠加显示掩膜（GeoTIFF）和矢量（GeoJSON/Shapefile），两者空间位置有明显偏移（>10 米）。

**原因**：
1. **Standard_Parallel 参数顺序错误**（EPSG:26986 的 WKT 格式中 `standard_parallel_1` 和 `standard_parallel_2` 的数值顺序与 rasterio 的 CRS 构建不一致，导致投影计算错误）
2. 推理时未使用 `--export-shape` 附带正确的 CRS 信息

**诊断方法**：

```bash
# 运行对齐检查脚本
python src/check_alignment.py

# 输出示例：
# 掩膜范围: X=[227486.44, 228986.44], Y=[892271.02, 893771.02]
# 矢量范围: X=[227486.44, 228986.44], Y=[892271.02, 893771.02]
# X 方向偏移: 0.00 米
# Y 方向偏移: 0.00 米
# ✅ 空间位置基本一致（偏移 < 10 米）
```

**解决方案**：

```bash
# CRS 诊断
python src/diagnose_crs.py

# 推理时确保传递 CRS（当前版本自动处理）
python main.py --mode inference --config configs/config.yaml \
  --model checkpoints/best_model.pth --image D:/data/test.tif \
  --export-shape --export-geojson
```

当前版本（`src/inference.py`）已内置 Standard_Parallel 顺序检测和自动修正逻辑，正常推理时不需要额外操作。

**预防措施**：推理后运行 `src/check_alignment.py` 验证输出结果的空间一致性。

---

### 4.4 掩膜输出不包含坐标系信息

**现象**：输出的 `.png` 掩膜文件在 GIS 软件中无法自动定位（无地理参考）。

**原因**：
1. `.png` 格式本身不存储 CRS 信息，仅 `.tif` 格式支持内嵌地理参考
2. 早期版本的推理脚本默认输出 `.png` 格式

**解决方案**：

当前版本（`src/inference.py`）已默认输出 **GeoTIFF 格式**（`.tif`），包含完整的 CRS 和仿射变换信息。若推理输出为 `.png` 格式，请确认使用的是最新代码。

**验证掩膜是否包含 CRS**：

```bash
python -c "
import rasterio
with rasterio.open('outputs/masks/test/22828930_15_mask.tif') as src:
    print('CRS:', src.crs)
    print('EPSG:', src.crs.to_epsg())
    print('Transform:', src.transform)
"
# 预期输出：CRS: EPSG:26986
```

**预防措施**：使用最新版 `src/inference.py`，输出默认为 GeoTIFF 格式。

---

### 4.5 GeoJSON/Shapefile 属性字段值异常（Fiona 警告）

**现象**：

```
WARNING: Value xxxx of field area_m2 of feature xxx not successfully written.
 Possibly due to too large a value with the field width.
```

**原因**：Shapefile 的 `.dbf` 属性表对数值字段有宽度限制。当多边形面积（`area_m2`）或周长（`perimeter`）值过大且超出字段定义宽度时，Fiona 会发出此警告。

**影响**：**不影响几何数据的正确性**。坐标信息完全准确，仅在属性表的 `area_m2` 字段中可能出现截断。GeoJSON 格式不受此限制。

**解决方案**：

```bash
# 方案 A：仅使用 GeoJSON（无字段宽度限制）
python main.py --mode inference ... --export-geojson    # 不导出 Shapefile

# 方案 B：忽略警告（几何数据完全正确）
# 该警告仅影响属性表的数值显示，不影响几何和坐标
```

**预防措施**：如需精确的属性数值，优先使用 GeoJSON 格式。Shapefile 的 `.dbf` 限制是该格式的固有特性，非本系统问题。

---

> **文档结束** | 安装问题见 [INSTALL.md](INSTALL.md)，配置问题见 [CONFIG_GUIDE.md](CONFIG_GUIDE.md)，使用方式见 [README.md](../README.md)和 [USER_GUIDE.md](../USER_GUIDE.md)。
