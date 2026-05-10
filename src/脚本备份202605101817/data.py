"""
data 模块

职责：封装 Massachusetts Buildings 数据集的加载、预处理、增强及 DataLoader 构建。
      数据集已预划分为 train/val/test，直接按目录加载，不执行随机划分。

项目：基于 U-Net + MobileNetV2 的建筑物轮廓自动提取系统 (GTX 1050 Ti 适配版)
技术栈：Python 3.8, PyTorch 1.12.1, SMP 0.3.2, Albumentations 1.3.0
"""

import logging
import os
import sys
from typing import List, Tuple, Optional, Dict

import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import rasterio
import torch
from torch.utils.data import Dataset, DataLoader

# 兼容直接运行和模块运行两种方式
try:
    from . import config
    from . import utils
except ImportError:
    import config
    import utils

logger = logging.getLogger(__name__)

# ImageNet 均值与标准差
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _load_image_rgb(path: str) -> np.ndarray:
    """
    使用 rasterio 读取影像并转为 RGB 格式 (H, W, C)。

    Args:
        path: 影像文件路径（TIFF 或 PNG）。

    Returns:
        np.ndarray: 形状 (H, W, 3)，dtype uint8。
    """
    with rasterio.open(path) as src:
        img = src.read()  # (C, H, W)
        if img.shape[0] == 3:
            # 已为三波段，转为 HWC
            img = np.transpose(img, (1, 2, 0))
        elif img.shape[0] == 1:
            # 灰度图转为三通道
            img = np.repeat(img, 3, axis=0)
            img = np.transpose(img, (1, 2, 0))
        else:
            # 多光谱，取前三个波段作为 RGB
            logger.warning(f"影像 {path} 波段数 {img.shape[0]}，仅使用前三个作为 RGB。")
            img = img[:3, :, :]
            img = np.transpose(img, (1, 2, 0))
        # 确保 8-bit
        if img.dtype != np.uint8:
            img = (img / img.max() * 255).astype(np.uint8)
        return img


def _load_mask(path: str) -> np.ndarray:
    """
    加载单通道掩膜，像素值 0/255，返回 (H, W) uint8。

    Args:
        path: 掩膜文件路径。

    Returns:
        np.ndarray: 形状 (H, W)，dtype uint8，像素 0 或 255。
    """
    with rasterio.open(path) as src:
        mask = src.read(1)  # 单波段
        if mask.dtype != np.uint8:
            mask = (mask > 127).astype(np.uint8) * 255
        return mask


def _build_transform(
    config: config,
    is_train: bool,
) -> A.Compose:
    """
    根据配置构建 Albumentations 增强管道。

    Args:
        config: 全局配置。
        is_train: 是否训练模式。

    Returns:
        A.Compose 对象。
    """
    # 归一化参数
    if config.augmentation.normalize == "imagenet":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
        max_pixel_value = 1.0  # 归一化后像素在 [0,1]
    else:
        mean, std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
        max_pixel_value = 255.0

    # 基础变换：归一化 + ToTensor
    transforms = [
        A.Normalize(mean=mean, std=std, max_pixel_value=max_pixel_value),
        ToTensorV2(),
    ]

    if is_train:
        # 训练数据增强，添加到归一化之前（直接在原始图像上操作）
        extra = [
            A.HorizontalFlip(p=config.augmentation.horizontal_flip),
            A.VerticalFlip(p=config.augmentation.vertical_flip),
            A.RandomRotate90(p=1.0 if config.augmentation.rotation_90 else 0.0),
            A.RandomBrightnessContrast(
                brightness_limit=config.augmentation.brightness_contrast,
                contrast_limit=config.augmentation.brightness_contrast,
                p=0.5,
            ),
        ]
        transforms = extra + transforms

    return A.Compose(transforms)


class MassachusettsDataset(Dataset):
    """Massachusetts Buildings 数据集类，支持在线切分与增强。"""

    def __init__(
        self,
        raw_dir: str,
        split: str,
        config: config,
        skip_on_error: bool = True,
    ):
        """
        Args:
            raw_dir: 数据根目录，内含 train/, val/, test/ 及 _labels 子目录。
            split: 数据集分割，'train' / 'val' / 'test'。
            config: 全局配置。
            skip_on_error: 遇到尺寸不匹配或损坏文件时是否跳过。
        """
        super().__init__()
        self.raw_dir = raw_dir
        self.split = split
        self.config = config
        self.skip_on_error = skip_on_error
        self.is_train = (split == "train")
        self.crop_size = config.data.crop_size
        self.overlap = config.data.overlap

        # 目录路径
        self.images_dir = os.path.join(raw_dir, split)
        self.masks_dir = os.path.join(raw_dir, f"{split}_labels")

        if not os.path.isdir(self.images_dir):
            raise FileNotFoundError(f"影像目录不存在: {self.images_dir}")
        if not os.path.isdir(self.masks_dir):
            raise FileNotFoundError(f"掩膜目录不存在: {self.masks_dir}")

        # 收集并匹配文件名
        self.samples = self._match_samples()
        if len(self.samples) == 0:
            raise RuntimeError(f"分割 {split} 未找到任何匹配的样本。")

        # 构建增强管道
        self.transform = _build_transform(config, self.is_train)

        # 验证/测试模式下生成网格滑窗索引
        self.grid_slices: List[Tuple[int, int, int]] = []  # (sample_idx, y, x)
        if not self.is_train and not config.data.pre_crop:
            self._build_grid_slices()

    def _match_samples(self) -> List[str]:
        """获取两个目录中共同存在的文件主名列表。"""
        img_stems = set()
        for fname in os.listdir(self.images_dir):
            if fname.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg')):
                stem = os.path.splitext(fname)[0]
                if stem:  # 忽略隐藏文件
                    img_stems.add(stem)

        mask_stems = set()
        for fname in os.listdir(self.masks_dir):
            if fname.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg')):
                stem = os.path.splitext(fname)[0]
                if stem:
                    mask_stems.add(stem)

        common = sorted(img_stems & mask_stems)
        missing_img = mask_stems - img_stems
        missing_mask = img_stems - mask_stems
        if missing_img:
            logger.warning(f"掩膜存在但影像缺失: {missing_img}")
        if missing_mask:
            logger.warning(f"影像存在但掩膜缺失: {missing_mask}")
        logger.info(f"分割 '{self.split}': 匹配到 {len(common)} 对样本。")
        return common

    def _build_grid_slices(self) -> None:
        """为非训练模式构建网格滑窗索引（基于第一张图像尺寸，假设所有图尺寸一致）。"""
        if not self.samples:
            return
        # 读取第一张图像获取尺寸
        first_img_path = self._resolve_image_path(self.samples[0])
        with rasterio.open(first_img_path) as src:
            H, W = src.height, src.width
        stride = self.crop_size - self.overlap

        for sample_idx in range(len(self.samples)):
            y = 0
            while y < H:
                x = 0
                while x < W:
                    self.grid_slices.append((sample_idx, y, x))
                    x += stride
                y += stride
            # 确保覆盖右下角（最后一行/列可能不足，仍生成，由 __getitem__ 填充）
            if H % stride != 0:
                last_y = max(0, H - self.crop_size)
                x = 0
                while x < W:
                    self.grid_slices.append((sample_idx, last_y, x))
                    x += stride
                if W % stride != 0:
                    last_x = max(0, W - self.crop_size)
                    self.grid_slices.append((sample_idx, last_y, last_x))
        logger.info(f"验证/测试切片总数: {len(self.grid_slices)}")

    def _resolve_image_path(self, stem: str) -> str:
        """根据文件主名推断影像文件路径（支持常见扩展名）。"""
        for ext in ['.tif', '.tiff', '.png', '.jpg', '.jpeg']:
            path = os.path.join(self.images_dir, stem + ext)
            if os.path.isfile(path):
                return path
        raise FileNotFoundError(f"无法定位影像文件: {stem}")

    def _resolve_mask_path(self, stem: str) -> str:
        """根据文件主名推断掩膜文件路径。"""
        for ext in ['.tif', '.tiff', '.png', '.jpg', '.jpeg']:
            path = os.path.join(self.masks_dir, stem + ext)
            if os.path.isfile(path):
                return path
        raise FileNotFoundError(f"无法定位掩膜文件: {stem}")

    def _load_and_validate(self, stem: str) -> Tuple[np.ndarray, np.ndarray]:
        """加载影像与掩膜，校验尺寸一致性。返回 image (H,W,3) uint8, mask (H,W) uint8。"""
        img_path = self._resolve_image_path(stem)
        mask_path = self._resolve_mask_path(stem)
        image = _load_image_rgb(img_path)
        mask = _load_mask(mask_path)

        if image.shape[:2] != mask.shape[:2]:
            msg = (f"尺寸不匹配: {stem} image {image.shape[:2]} vs mask {mask.shape[:2]}")
            logger.error(msg)
            raise ValueError(msg)
        return image, mask

    def __len__(self) -> int:
        if self.is_train or self.config.data.pre_crop:
            return len(self.samples)
        else:
            return len(self.grid_slices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回 (image_tensor, mask_tensor)，图像形状 (3, H, W)，掩膜形状 (1, H, W)。
        """
        if self.is_train or self.config.data.pre_crop:
            # 训练模式：随机裁剪，或离线预切分直接加载（预留）
            stem = self.samples[idx]
            try:
                image, mask = self._load_and_validate(stem)
            except Exception as e:
                if self.skip_on_error:
                    logger.warning(f"跳过样本 {stem}: {e}")
                    # 返回下一个随机索引（避免错误跳出）
                    # 简单处理：随机选择一个有效索引
                    idx = np.random.randint(0, len(self.samples))
                    return self.__getitem__(idx)
                else:
                    raise

            # 随机裁剪
            H, W = image.shape[:2]
            if H < self.crop_size or W < self.crop_size:
                # 填充到至少 crop_size
                pad_h = max(0, self.crop_size - H)
                pad_w = max(0, self.crop_size - W)
                image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
                mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode='reflect')
                H, W = image.shape[:2]
            top = np.random.randint(0, max(1, H - self.crop_size + 1))
            left = np.random.randint(0, max(1, W - self.crop_size + 1))
            image_crop = image[top:top+self.crop_size, left:left+self.crop_size]
            mask_crop = mask[top:top+self.crop_size, left:left+self.crop_size]

            # 将图像转换为 [0, 1] 范围以适配 Normalize(max_pixel_value=1.0)
            image_crop = image_crop.astype(np.float32) / 255.0

            # 增强 + 归一化
            transformed = self.transform(image=image_crop, mask=mask_crop)
            image_tensor = transformed["image"]  # (3, H, W) float32
            mask_tensor = (transformed["mask"].unsqueeze(0) > 0.5).float()  # (1, H, W) 0/1
            return image_tensor, mask_tensor

        else:
            # 验证/测试模式：网格滑窗
            sample_idx, y, x = self.grid_slices[idx]
            stem = self.samples[sample_idx]
            try:
                image, mask = self._load_and_validate(stem)
            except Exception as e:
                if self.skip_on_error:
                    logger.warning(f"跳过样本 {stem} 的切片 ({y},{x}): {e}")
                    # 返回下一个有效切片
                    idx = (idx + 1) % len(self.grid_slices)
                    return self.__getitem__(idx)
                else:
                    raise

            H, W = image.shape[:2]

            # 提取窗口，可能需要镜像填充
            y1 = max(0, y)
            y2 = min(H, y + self.crop_size)
            x1 = max(0, x)
            x2 = min(W, x + self.crop_size)
            image_crop = image[y1:y2, x1:x2]
            mask_crop = mask[y1:y2, x1:x2]

            pad_top = max(0, -y)
            pad_bottom = max(0, (y + self.crop_size) - H)
            pad_left = max(0, -x)
            pad_right = max(0, (x + self.crop_size) - W)

            if any(p > 0 for p in [pad_top, pad_bottom, pad_left, pad_right]):
                image_crop = np.pad(image_crop, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode='reflect')
                mask_crop = np.pad(mask_crop, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='reflect')

            # 将图像转换为 [0, 1] 范围以适配 Normalize(max_pixel_value=1.0)
            image_crop = image_crop.astype(np.float32) / 255.0

            # 仅归一化（增强管道在验证模式下不含几何变换）
            transformed = self.transform(image=image_crop, mask=mask_crop)
            image_tensor = transformed["image"]
            mask_tensor = (transformed["mask"].unsqueeze(0) > 0.5).float()
            return image_tensor, mask_tensor


def create_datasets(config: config) -> Tuple[MassachusettsDataset, MassachusettsDataset, MassachusettsDataset]:
    """
    工厂函数，创建训练/验证/测试三个数据集。

    Args:
        config: 全局配置。

    Returns:
        (train_ds, val_ds, test_ds)
    """
    raw_dir = config.data.raw_dir
    # 从配置文件尝试读取 skip_on_error，默认为 True
    skip = getattr(config.data, "skip_on_error", True)

    train_ds = MassachusettsDataset(raw_dir, "train", config, skip_on_error=skip)
    val_ds = MassachusettsDataset(raw_dir, "val", config, skip_on_error=skip)
    test_ds = MassachusettsDataset(raw_dir, "test", config, skip_on_error=skip)
    return train_ds, val_ds, test_ds


def get_dataloaders(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """
    为给定数据集创建 DataLoader。

    Args:
        dataset: 数据集实例。
        batch_size: 批大小。
        shuffle: 是否打乱。
        num_workers: 加载线程数。
        pin_memory: 是否锁页内存。

    Returns:
        DataLoader 对象。
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,  # 验证集不丢弃最后一批
    )


# ======================== 自检代码 ========================
if __name__ == "__main__":
    import argparse

    # 解析命令行参数（可选）
    parser = argparse.ArgumentParser(description="data 模块自检")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径，默认尝试 configs/configs.yaml")
    parser.add_argument("--batch_size", type=int, default=2, help="自检时 DataLoader 批大小")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader 工作线程数，Windows 下建议 0")
    parser.add_argument("--no_skip", action="store_true", help="遇到错误样本时不跳过（即严格模式）")
    args = parser.parse_args()

    # ---------- 1. 加载配置 ----------
    if args.config:
        config_path = args.config
    else:
        # 尝试默认位置
        config_path = os.path.join("D:/Building_seg20260413/Building_seg/configs/", "config.yaml")
        if not os.path.isfile(config_path):
            # 若不存在，尝试项目根目录下的 config.yaml
            config_path = "config.yaml"
    if not os.path.isfile(config_path):
        print(f"错误：找不到配置文件，请通过 --config 指定路径。当前尝试: {config_path}")
        sys.exit(1)

    print(f"使用配置文件: {config_path}")
    try:
        cfg = config.load_config(config_path)  # 注意：此处应使用 config 模块的 load_config
    except Exception as e:
        print(f"加载配置失败: {e}")
        sys.exit(1)

    # ---------- 2. 设置日志 ----------
    from utils import setup_logger

    _ = setup_logger(level=cfg.system.log_level)
    logger.info("data 模块自检开始")

    # ---------- 3. 创建数据集 ----------
    skip_on_error = not args.no_skip
    try:
        train_ds, val_ds, test_ds = create_datasets(cfg)
    except Exception as e:
        logger.exception("创建数据集失败")
        sys.exit(1)

    # ---------- 4. 打印基本信息 ----------
    print("\n========== 数据集信息 ==========")
    print(f"训练集样本数（原图）: {len(train_ds)}")
    print(f"验证集样本数（或子图总数）: {len(val_ds)}")
    print(f"测试集样本数（或子图总数）: {len(test_ds)}")
    print(f"数据根目录: {cfg.data.raw_dir}")
    print(f"裁剪尺寸: {cfg.data.crop_size}×{cfg.data.crop_size}")
    print(f"在线切分: {'是' if not cfg.data.pre_crop else '否（离线预切分）'}")
    print(f"归一化方式: {cfg.augmentation.normalize}")
    print(f"训练增强: {'启用' if cfg.augmentation.horizontal_flip > 0 else '仅归一化'}")

    # ---------- 5. 构建 DataLoader ----------
    train_loader = get_dataloaders(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = get_dataloaders(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = get_dataloaders(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # ---------- 6. 抽样检查数据形状与值域 ----------
    print("\n========== 数据抽样检查 ==========")
    for name, loader in [("训练", train_loader), ("验证", val_loader), ("测试", test_loader)]:
        try:
            images, masks = next(iter(loader))
        except StopIteration:
            print(f"{name}集为空，跳过。")
            continue
        print(f"{name}集: images.shape = {images.shape}, masks.shape = {masks.shape}")
        print(f"  图像 - dtype: {images.dtype}, 值域: [{images.min().item():.4f}, {images.max().item():.4f}]")
        print(f"  掩膜 - dtype: {masks.dtype}, 值域: [{masks.min().item():.4f}, {masks.max().item():.4f}]")
        # 检查掩膜二进制特性
        unique_vals = masks.unique()
        if len(unique_vals) > 2 or (0.0 not in unique_vals and 1.0 not in unique_vals):
            logger.warning(f"掩膜可能不是严格的 0/1 值: {unique_vals}")
        else:
            print(f"  掩膜值: {unique_vals.tolist()}")

    # ---------- 7. 性能粗略估算 ----------
    import time

    print("\n========== 加载性能测试 ==========")
    start = time.time()
    count = 0
    for batch_idx, (images, masks) in enumerate(train_loader):
        count += images.size(0)
        if batch_idx >= 5:  # 仅测试前几个 batch
            break
    elapsed = time.time() - start
    if count > 0:
        print(f"训练集加载 {count} 张样本耗时 {elapsed:.2f} 秒（{count / elapsed:.1f} 样本/秒）")

    print("\ndata 模块自检完成。")