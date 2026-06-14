# Building_seg — 安装部署指南

> **版本**：v1.0.0 | **更新日期**：2026-06-14 | **目标读者**：部署人员 / 最终用户
>
> **编写依据**：GB/T 8567-2006 第 9.4 节 "安装手册"、项目文档编写标准规范 DOC-STD-001

---

## 目录

- [1. 系统要求](#1-系统要求)
- [2. 环境创建](#2-环境创建)
- [3. 依赖安装](#3-依赖安装)
- [4. 安装验证](#4-安装验证)
- [5. 数据集准备](#5-数据集准备)
- [6. 配置文件](#6-配置文件)
- [7. 常见问题](#7-常见问题)

---

## 1. 系统要求

### 1.1 硬件

| 项目 | 最低要求 | 推荐配置 | 说明 |
|------|---------|---------|------|
| GPU | NVIDIA GTX 1050 Ti（4 GB 显存） | 同左 | 必须支持 CUDA 11.3，计算能力 ≥ 6.1 |
| 内存 | 8 GB | 16 GB | 不足时需减小 `crop_size` 或关闭部分增强 |
| 磁盘 | 5 GB 可用空间 | 10 GB（含数据集与输出） | 数据集约 470 MB，检查点约 50 MB/epoch |

### 1.2 软件

| 项目 | 版本 | 说明 |
|------|------|------|
| 操作系统 | Windows 10 64-bit（开发环境） / Linux（兼容） | 本文档以 Windows 为例 |
| Python | **3.8.20**（3.8.x 系列均可） | 3.9+ 未经测试，不推荐 |
| CUDA Toolkit | **11.3** | 需与 GPU 驱动兼容（驱动版本 ≥ 465） |
| cuDNN | 8.x（与 CUDA 11.3 匹配） | 训练时需用到 |
| 包管理 | Conda（Miniconda / Anaconda）+ pip | Conda 解决 GDAL 等二进制依赖 |

### 1.3 预检清单

在开始安装前，请确认：

```bash
# 检查 NVIDIA 驱动与 CUDA 版本（在 PowerShell 中执行）
nvidia-smi
```

**预期输出（关键行）**：

```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 4xx.xx    Driver Version: 4xx.xx    CUDA Version: 11.3           |
+-----------------------------------------------------------------------------+
```

若 `CUDA Version` 低于 11.0 或无 NVIDIA GPU 信息，请先安装/更新显卡驱动。

---

## 2. 环境创建

### 2.1 安装 Conda（如未安装）

下载并安装 [Miniconda（Python 3.8 版本）](https://docs.conda.io/en/latest/miniconda.html)，或使用已有的 Anaconda。

### 2.2 通过 `environment.yml` 创建（推荐）

> **幂等性**：此命令可重复执行。若环境已存在会提示，先执行 `conda env remove -n building_seg` 即可重建。

```bash
# 在项目根目录下执行（Building_seg/）
conda env create -f environment.yml
```

**预期耗时**：首次下载约 5-15 分钟（取决于网络）。完成后会提示：

```
# To activate this environment, use
#     conda activate building_seg
```

### 2.3 激活环境

```bash
conda activate building_seg
```

验证 Python 版本：

```bash
python --version
```

**预期输出**：

```
Python 3.8.20
```

---

## 3. 依赖安装

### 3.1 Conda 安装方式（推荐）

`environment.yml` 已包含全部依赖（含 pip 子依赖），按第 2.2 节操作即可一步完成。无需单独执行 `pip install`。

### 3.2 pip 安装方式（备选）

若未使用 Conda，可通过 pip 直接安装：

```bash
# 1. 先安装 PyTorch（CUDA 11.3 版本，必须最先安装）
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1+cu113 \
  -f https://download.pytorch.org/whl/torch_stable.html

# 2. 再安装其余依赖
pip install -r requirements.txt
```

> **注意**：Windows 下 `rasterio` 和 `geopandas` 依赖 GDAL 二进制库。使用 Conda 安装可自动处理这些依赖；纯 pip 安装可能遇到编译错误，此时可尝试：
> ```bash
> pip install rasterio==1.3.10 --only-binary rasterio
> ```

### 3.3 国内镜像加速（可选）

```bash
# 配置 pip 清华镜像（加速下载）
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 4. 安装验证

### 4.1 运行环境检测脚本

```bash
python src/check_env.py
```

### 4.2 预期输出

```
==================================================
环境检测开始...
==================================================
✅ Python 版本: 3.8.20 (符合 3.8 要求)
✅ PyTorch 版本: 1.12.1+cu113
✅ GPU: NVIDIA GeForce GTX 1050 Ti, 显存: 4.00 GB
✅ 显存容量满足 4 GB 要求
✅ SMP 版本: 0.3.2
✅ SMP 版本符合 0.3.2 要求
✅ Albumentations 版本: 1.3.0
✅ OpenCV 版本: 4.8.1
✅ 显存限制功能正常（已设置为 75%）
✅ 模型构建与前向传播测试通过，输出尺寸: torch.Size([1, 1, 256, 256])
==================================================
🎉 环境检测全部通过！可以开始开发。
==================================================
```

### 4.3 判断标准

| 状态 | 含义 | 下一步 |
|------|------|--------|
| ✅ 全部通过 | 环境完整可用 | 跳到第 5 节准备数据集 |
| ⚠️ 版本警告 | 库版本略有差异，通常不影响运行 | 可继续使用，或严格按照 `requirements.txt` 重装 |
| ❌ CUDA 不可用 | PyTorch 未检测到 GPU | 见第 7.1 节 |
| ❌ 模型构建失败 | SMP 或 PyTorch 版本不匹配 | 见第 7.4 节 |

---

## 5. 数据集准备

### 5.1 数据集说明

本系统使用 **Massachusetts Buildings Dataset**（马萨诸塞州建筑物数据集），由 151 张 1500×1500 像素的航拍影像及对应二值掩膜组成。

| 子集 | 影像数量 | 目录 |
|------|---------|------|
| 训练集 | 137 | `train/` + `train_labels/` |
| 验证集 | 4 | `val/` + `val_labels/` |
| 测试集 | 10 | `test/` + `test_labels/` |

### 5.2 数据集获取

1. 下载 Massachusetts Buildings Dataset（TIFF 格式）
2. 解压后确保目录结构如下：

```
<数据集根目录>/
├── train/              # 137 张训练影像 (.tif)
├── train_labels/       # 137 张训练掩膜 (.tif)
├── val/                # 4 张验证影像 (.tif)
├── val_labels/         # 4 张验证掩膜 (.tif)
├── test/               # 10 张测试影像 (.tif)
└── test_labels/        # 10 张测试掩膜 (.tif)
```

### 5.3 配置数据集路径

打开 `configs/config.yaml`，修改 `data.raw_dir` 为实际路径：

```yaml
data:
  raw_dir: "D:/DataDownload/Massachusetts_Buildings_Dataset/tiff_datasets"
  crop_size: 256
  overlap: 64
  pre_crop: false
```

> 也可设置环境变量 `BUILDING_DATA_DIR` 替代配置文件中的路径。

### 5.4 验证数据集

```bash
python -c "import os; d='<你的数据集路径>'; \
  [print(f'{sub}: {len(os.listdir(os.path.join(d,sub)))} 文件') \
   for sub in ['train','train_labels','val','val_labels','test','test_labels']]"
```

**预期输出**：

```
train: 137 文件
train_labels: 137 文件
val: 4 文件
val_labels: 4 文件
test: 10 文件
test_labels: 10 文件
```

---

## 6. 配置文件

### 6.1 快速开始配置

项目提供两套预设配置：

| 配置文件 | 用途 | epochs | batch_size |
|---------|------|--------|------------|
| `configs/config.yaml` | 正式训练 | 1（可按需改为 50） | 2 |
| `configs/config_test.yaml` | 快速功能验证 | 3 | 2 |

### 6.2 最低修改项

首次使用时，只需修改 `configs/config.yaml` 中的一项：

```yaml
data:
  raw_dir: "<你的数据集路径>"   # ← 必改
```

其他参数使用默认值即可在 GTX 1050 Ti 上正常运行。详细的各参数说明、取值范围和调参建议请参见 `CONFIG_GUIDE.md`（待编写）。

### 6.3 关键参数速查

| 参数路径 | 默认值 | 说明 |
|---------|--------|------|
| `data.crop_size` | 256 | 裁剪尺寸（增大则显存占用增加） |
| `train.batch_size` | 2 | 训练批次大小（4 GB 显存建议 ≤4） |
| `train.amp` | true | 混合精度训练（强烈建议开启） |
| `train.grad_accumulation` | 4 | 梯度累积（小 batch 模拟大批次效果） |
| `system.gpu_memory_fraction` | 0.75 | GPU 显存使用比例上限 |
| `system.num_workers` | 4 | 数据加载线程数（Windows 建议 0~4） |
| `model.threshold` | 0.6 | 二值化阈值（0.5 偏保守，0.7 偏激进） |

---

## 7. 常见问题

### 7.1 CUDA 不可用

**现象**：

```
❌ CUDA 不可用，请检查驱动和 PyTorch 安装
```

或运行 `python -c "import torch; print(torch.cuda.is_available())"` 输出 `False`。

**原因**：
1. 未安装 NVIDIA 显卡驱动，或驱动版本过旧（不支持 CUDA 11.3）
2. PyTorch 安装的是 CPU-only 版本
3. CUDA 工具包未安装或版本不匹配

**解决方案**：

```bash
# 1. 确认驱动支持 CUDA 11.3
nvidia-smi

# 2. 确认 PyTorch 版本含 CUDA
python -c "import torch; print(torch.version.cuda)"   # 应输出 11.3

# 3. 若版本不对，卸载后重装（Conda 环境）
conda activate building_seg
pip uninstall torch torchvision torchaudio -y
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 \
  -f https://download.pytorch.org/whl/torch_stable.html
```

**预防措施**：安装 PyTorch 前先用 `nvidia-smi` 确认 CUDA 版本，选择对应的 PyTorch 构建。

---

### 7.2 Conda 环境创建失败（镜像/网络问题）

**现象**：

```
CondaHTTPError: HTTP 000 CONNECTION FAILED
```

或 `Solving environment` 长时间无进度。

**原因**：默认 conda 源连接超时。

**解决方案**：

```bash
# 恢复默认源
conda config --remove-key channels

# 或手动指定镜像
conda env create -f environment.yml -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/
```

**预防措施**：`environment.yml` 已内置清华镜像通道，如仍失败可科学上网或更换镜像站。

---

### 7.3 训练时显存溢出（OOM）

**现象**：

```
RuntimeError: CUDA out of memory. Tried to allocate XX MiB
```

或训练在首个 batch 直接中断。

**原因**：`batch_size` 或 `crop_size` 过大，超出 4 GB 显存。

**解决方案**（按优先级依次尝试）：

```bash
# 方案 1：减小 batch_size（config.yaml）
train.batch_size: 1

# 方案 2：减小裁剪尺寸
data.crop_size: 128

# 方案 3：关闭部分增强
augmentation.rotation_90: false

# 方案 4：降低 GPU 显存比例上限
system.gpu_memory_fraction: 0.6
```

**预防措施**：使用默认配置（batch_size=2, crop_size=256）在 GTX 1050 Ti 上已验证安全（峰值约 277 MB）。

---

### 7.4 SMP / PyTorch 版本兼容问题

**现象**：

```
AttributeError: module 'segmentation_models_pytorch' has no attribute 'Unet'
```

或模型构建时报类型错误。

**原因**：SMP 版本与 PyTorch 版本不兼容。SMP 0.3.2 需要 PyTorch ≥ 1.10。

**解决方案**：

```bash
# 确认版本
python -c "import segmentation_models_pytorch as smp; print(smp.__version__)"  # 应为 0.3.2
python -c "import torch; print(torch.__version__)"                             # 应为 1.12.1

# 若版本不对，重新安装
pip install segmentation-models-pytorch==0.3.2
```

**预防措施**：严格按照 `requirements.txt` 中的版本安装，不要使用 `latest`。

---

### 7.5 rasterio 导入失败（Windows GDAL 依赖）

**现象**：

```
ImportError: DLL load failed while importing _io: 找不到指定的程序
```

或 `rasterio` 安装后无法导入。

**原因**：Windows 下 `rasterio` 依赖 GDAL 的 C 扩展，纯 pip 安装可能缺少二进制 DLL。

**解决方案**：

```bash
# Conda 用户（推荐）：让 conda 处理 GDAL 依赖
conda install -c conda-forge rasterio=1.3.10

# pip 用户：从 wheels 安装预编译版本
pip install rasterio==1.3.10 --only-binary rasterio
```

**预防措施**：优先使用 Conda 环境。若用 pip，确保系统已安装 Visual C++ 2015-2022 Redistributable。

---

### 7.6 PIL ANTIALIAS 警告

**现象**：

```
WARNING: module 'PIL.Image' has no attribute 'ANTIALIAS'
```

**原因**：训练中保存样本对比图时，Albumentations 内部使用了 Pillow 10.x 中已弃用的 `ANTIALIAS` 常量。

**影响**：**不影响训练、不影响模型精度、不影响推理结果**。仅是一个无害的兼容性警告。

**解决方案**（可选）：

```bash
# 降级 Pillow 到 9.x 消除警告
pip install pillow==9.5.0
```

**预防措施**：忽略该警告，或在启动脚本中添加 `-W ignore::DeprecationWarning`。

---

> **文档结束** | 安装过程中遇到其他问题请查阅 [TROUBLESHOOTING.md]
