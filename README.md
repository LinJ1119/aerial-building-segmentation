# Building_seg — 遥感影像建筑物轮廓自动提取

> **版本**：v1.0.0 | **编制日期**：2026-06-14 |

基于 **U-Net + MobileNetV2** 的语义分割系统，从高分辨率遥感影像中自动提取建筑物掩膜，导出为带地理坐标系的矢量轮廓（GeoJSON / Shapefile）。针对 **GTX 1050 Ti（4 GB 显存）** 深度优化。

---

## 功能特性

- 🏗️ **U-Net + MobileNetV2** 语义分割，~6.6M 参数，ImageNet 预训练
- ⚡ **AMP 混合精度训练** + 梯度累积，4 GB 显存安全运行
- 🗺️ **GeoTIFF 掩膜输出**，自动继承源影像 CRS 和仿射变换
- 📐 **GeoJSON / Shapefile 矢量导出**，含 `area_m2`、`perimeter` 属性
- 🔧 **YAML 统一配置**，自动校验 + 路径解析 + 快照保存
- 🛡️ **OOM 自动恢复**，中断紧急保存，训练过程可监控

## 快速开始

```bash
# 1. 安装环境
conda env create -f environment.yml && conda activate building_seg

# 2. 验证环境
python src/check_env.py

# 3. 训练模型（3 轮快速测试，约 3 分钟）
python main.py --mode train --config configs/config_test.yaml

# 4. 推理影像
python main.py --mode inference \
  --config configs/config.yaml \
  --model checkpoints/best_model.pth \
  --image "D:/data/test_image.tif" \
  --export-geojson
```

## 评估结果

Massachusetts Buildings Dataset 测试集（10 张，1500×1500）：

| IoU | F1 | Precision | Recall | Pixel Acc |
|-----|-----|-----------|--------|------------|
| **0.599** | 0.749 | 0.697 | 0.811 | 0.899 |

## 环境要求

| 项目 | 版本/要求 |
|------|----------|
| Python | 3.8.20 |
| PyTorch | 1.12.1+cu113 |
| CUDA | 11.3 |
| GPU | NVIDIA GTX 1050 Ti（4 GB）或更高 |
| SMP | 0.3.2 |
| Rasterio | 1.3.10 |

## 使用方法

### 训练

```bash
python main.py --mode train --config configs/config.yaml
```

TensorBoard 监控：`tensorboard --logdir logs/`

### 评估

```bash
python main.py --mode evaluate --config configs/config.yaml \
  --model checkpoints/best_model.pth
```

### 推理

```bash
# 单张
python main.py --mode inference --config configs/config.yaml \
  --model checkpoints/best_model.pth \
  --image D:/data/test.tif --export-geojson

# 批量
python main.py --mode inference --config configs/config.yaml \
  --model checkpoints/best_model.pth \
  --input-dir D:/data/images/ --export-shape --export-geojson
```

## 项目结构

```
Building_seg/
├── main.py                # CLI 统一入口
├── configs/               # YAML 配置文件
├── src/                   # 源代码（config/data/model/train/evaluate/inference/utils）
├── docs/                  # 完整文档
├── checkpoints/           # 模型检查点
├── logs/                  # 训练日志 + TensorBoard
└── outputs/               # 掩膜 + 矢量输出
```

## 文档索引

| 文档 | 说明 |
|------|------|
| [INSTALL.md](docs/INSTALL.md) | 安装部署指南（环境搭建 → 数据集准备） |
| [USER_GUIDE.md](docs/USER_GUIDE.md) | 用户使用手册（训练/评估/推理完整操作） |
| [CONFIG_GUIDE.md](docs/CONFIG_GUIDE.md) | 配置指南（32 个参数详解 + 典型配置） |
| [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | 故障排除（4 类 15 条常见问题） |


## 许可证

本项目遵循 MIT License。数据集 Massachusetts Buildings Dataset 的版权归原作者所有，请遵循其原始许可条款使用。

---

> 完整文档见 [docs/](docs/) 目录
