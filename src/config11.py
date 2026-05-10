"""
config 模块

职责：加载并校验 YAML 配置文件，将配置项封装为不可变的数据对象，
      提供全局统一的配置访问入口，支持配置快照保存。

项目：基于 U-Net + MobileNetV2 的建筑物轮廓自动提取系统 (GTX 1050 Ti 适配版)
技术栈：Python 3.8, PyTorch 1.12.1, SMP 0.3.2, Albumentations 1.3.0
"""

import os
import logging
from typing import Optional, List
from dataclasses import dataclass, field
from datetime import datetime

import yaml  # PyYAML 6.0

logger = logging.getLogger(__name__)


# ============= 嵌套配置数据类 =============

@dataclass(frozen=True)
class SystemConfig:
    gpu_memory_fraction: float = 0.75
    num_workers: int = 4
    log_level: str = "INFO"


@dataclass(frozen=True)
class DataConfig:
    raw_dir: str = r"D:\\DataDownload\\Massachusetts_Buildings_Dataset\\Massachusetts Buildings Dataset_tiff_datasets"
    crop_size: int = 256
    overlap: int = 64
    pre_crop: bool = False


@dataclass(frozen=True)
class AugmentationConfig:
    normalize: str = "imagenet"       # "imagenet" 或 "0_1"
    horizontal_flip: float = 0.5
    vertical_flip: float = 0.5
    rotation_90: bool = True
    brightness_contrast: float = 0.2


@dataclass(frozen=True)
class ModelConfig:
    encoder: str = "mobilenet_v2"
    encoder_weights: str = "imagenet"
    classes: int = 1
    activation: Optional[str] = None


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 2
    epochs: int = 50
    learning_rate: float = 1e-4
    optimizer: str = "adam"
    loss: str = "dice"
    amp: bool = True
    grad_accumulation: int = 4
    lr_scheduler: str = "cosine"
    checkpoint_dir: str = "D:/Building_seg20260413/Building_seg/checkpoints"
    log_dir: str = "D:/Building_seg20260413/Building_seg/logs"


@dataclass(frozen=True)
class InferenceConfig:
    window_size: int = 256
    overlap: int = 64
    batch_size: int = 8
    output_mask_dir: str = "D:/Building_seg20260413/Building_seg/outputs/masks"
    output_contour_dir: str = "D:/Building_seg20260413/Building_seg/outputs/contours"


@dataclass(frozen=True)
class Config:
    experiment_name: str
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    system: SystemConfig = field(default_factory=SystemConfig)


# ============= 校验函数 =============

def _validate_config(cfg: Config) -> None:
    """
    校验 Config 对象的合法性，并针对 4GB 显存环境给出警告和建议。
    不满足条件时抛出 ValueError。
    """
    # 系统配置校验
    if not (0.0 < cfg.system.gpu_memory_fraction <= 1.0):
        raise ValueError(
            f"system.gpu_memory_fraction 必须在 (0, 1] 之间，当前值: {cfg.system.gpu_memory_fraction}"
        )
    if cfg.system.num_workers < 0:
        raise ValueError(f"system.num_workers 不能为负: {cfg.system.num_workers}")

    # 数据目录校验 (适配真实数据集结构：train/, train_labels/, val/, val_labels/, test/, test_labels/)
    raw_dir = cfg.data.raw_dir
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(f"原始数据目录不存在: {raw_dir}")
    required_subdirs = ["train", "train_labels", "val", "val_labels", "test", "test_labels"]
    missing = [d for d in required_subdirs if not os.path.isdir(os.path.join(raw_dir, d))]
    if missing:
        logger.warning(f"数据集目录缺少以下子目录: {missing}。若仅进行推理，可忽略。")
    # 非必须，但提醒
    if not os.path.isdir(raw_dir):
        logger.error(f"raw_dir {raw_dir} 不存在")
        raise FileNotFoundError(f"raw_dir {raw_dir} 不存在")

    # 裁剪尺寸限制 (建议为256)
    if cfg.data.crop_size > 512:
        logger.warning(f"crop_size 过大 ({cfg.data.crop_size})，GTX 1050 Ti 推荐 256。")

    # 危险参数组合警告 (AC-1.3)
    if cfg.train.batch_size >= 8 and cfg.data.crop_size >= 512:
        logger.warning(
            "检测到危险参数组合：batch_size >= 8 且 crop_size >= 512。"
            "在 4GB 显存下极可能导致 OOM，建议将 batch_size 设为 <=4，crop_size <= 256。"
        )

    # 模型固定 classes=1
    if cfg.model.classes != 1:
        logger.warning(f"model.classes 应为 1（二分类），当前值 {cfg.model.classes} 将被忽略，强制使用 1。")
        # 由于 frozen=True，不能直接修改，这里仅警告，实际模型创建时会使用 1

    # encoder_weights 检查
    if cfg.model.encoder_weights not in ("imagenet", None, "none", ""):
        logger.warning(f"不支持的预训练权重: {cfg.model.encoder_weights}，将使用 imagenet 或随机初始化。")

    # 学习率范围
    if not (1e-6 <= cfg.train.learning_rate <= 1e-1):
        logger.warning(f"学习率异常: {cfg.train.learning_rate}")

    # AMP 检查，若关闭给出建议
    if not cfg.train.amp:
        logger.warning(
            "混合精度训练 (AMP) 已关闭。在 GTX 1050 Ti 上强烈建议开启以降低显存占用。"
        )

    # 打印显存推荐信息 (AC-1.2)
    try:
        import torch
        if torch.cuda.is_available():
            total_mem = torch.cuda.get_device_properties(0).total_memory
            total_gb = total_mem / (1024 ** 3)
            logger.info(f"检测到 GPU 总显存: {total_gb:.2f} GB")
            if total_gb <= 4.5:  # 略大于4，考虑4GB显卡
                logger.info(
                    "推荐配置：裁剪尺寸 256x256，训练批大小 ≤ 4，推理批大小 ≤ 8。"
                )
    except ImportError:
        logger.warning("PyTorch 未安装，无法检测 GPU 显存。")


# ============= 配置加载 =============

def load_config(path: str) -> Config:
    """
    加载 YAML 配置文件，构造不可变的 Config 对象。

    Args:
        path: YAML 配置文件路径。

    Returns:
        Config: 冻结的配置对象。

    Raises:
        FileNotFoundError: 配置文件不存在。
        ValueError: 配置内容非法或 YAML 解析错误。
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"配置文件不存在: {path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw_dict = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(f"配置文件 YAML 格式错误: {e}") from e
    if raw_dict is None:
        raise ValueError("配置文件为空")

    # 递归构造嵌套 dataclass
    def _dict_to_dataclass(cls, data: dict):
        field_types = {f.name: f.type for f in cls.__dataclass_fields__.values()}
        kwargs = {}
        for key, value in data.items():
            if key not in field_types:
                logger.warning(f"配置文件包含未知字段: {key}，已忽略")
                continue
            expected_type = field_types[key]
            # 若期望类型是 dataclass 类型且值是字典，递归构造
            if hasattr(expected_type, "__dataclass_fields__") and isinstance(value, dict):
                kwargs[key] = _dict_to_dataclass(expected_type, value)
            else:
                kwargs[key] = value
        return cls(**kwargs)

    cfg = _dict_to_dataclass(Config, raw_dict)

    # 设置日志级别以利于校验输出
    logging.basicConfig(level=cfg.system.log_level.upper(), format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    _validate_config(cfg)
    return cfg


# ============= 配置快照 =============

def save_config_snapshot(cfg: Config, output_dir: str) -> str:
    """
    将当前 Config 对象序列化为 YAML 文件，文件名包含时间戳。

    Args:
        cfg: 配置对象。
        output_dir: 输出目录。

    Returns:
        str: 保存的文件路径。
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"config_{timestamp}.yaml"
    filepath = os.path.join(output_dir, filename)

    # 转换为普通字典（递归）
    def _dataclass_to_dict(obj):
        if hasattr(obj, "__dataclass_fields__"):
            return {k: _dataclass_to_dict(v) for k, v in obj.__dict__.items()}
        elif isinstance(obj, list):
            return [_dataclass_to_dict(item) for item in obj]
        else:
            return obj

    cfg_dict = _dataclass_to_dict(cfg)
    with open(filepath, "w", encoding="utf-8") as f:
        yaml.dump(cfg_dict, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    logger.info(f"配置快照已保存至: {filepath}")
    return filepath


# ============= 自检代码 =============

if __name__ == "__main__":
    # 创建示例配置并测试
    import tempfile

    # 设置简单日志
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # 构造一个最小配置文件用于测试
    sample_config = {
        "experiment_name": "test",
        "seed": 42,
        "data": {
            "raw_dir": r"D:\\DataDownload\\Massachusetts_Buildings_Dataset\\Massachusetts Buildings Dataset_tiff_datasets",  # 可故意写错以观察警告
            "crop_size": 256,
            "overlap": 64,
            "pre_crop": False,
        },
        "augmentation": {
            "normalize": "imagenet",
            "horizontal_flip": 0.5,
            "vertical_flip": 0.5,
            "rotation_90": True,
            "brightness_contrast": 0.2,
        },
        "model": {
            "encoder": "mobilenet_v2",
            "encoder_weights": "imagenet",
            "classes": 1,               # 改为2，故意错误以触发警告
            "activation": None,
        },
        "train": {
            "batch_size": 2,            # 改大于4的数，如8，与512组合触发危险警告
            "epochs": 1,
            "learning_rate": 1e-4,
            "optimizer": "adam",
            "loss": "dice",
            "amp": True,               # 改为False则触发建议
            "grad_accumulation": 1,
            "lr_scheduler": "cosine",
            "checkpoint_dir": "D:/Building_seg20260413/Building_seg/checkpoints",
            "log_dir": "D:/Building_seg20260413/Building_seg/logs",
        },
        "inference": {
            "window_size": 256,
            "overlap": 64,
            "batch_size": 8,
            "output_mask_dir": "D:/Building_seg20260413/Building_seg/outputs/masks",
            "output_contour_dir": "D:/Building_seg20260413/Building_seg/outputs/contours",
        },
        "system": {
            "gpu_memory_fraction": 0.75,
            "num_workers": 4,
            "log_level": "INFO",
        },
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(sample_config, f)
        cfg_path = f.name

    config = load_config(cfg_path)
    print(f"\n配置加载成功，实验名称: {config.experiment_name}")
    print(f"数据裁剪尺寸: {config.data.crop_size}")
    print(f"训练批大小: {config.train.batch_size}")

    # 测试快照
    # 使用绝对路径
    snapshot_dir = "D:/Building_seg20260413/Building_seg/configs/"
    snapshot_path = save_config_snapshot(config, snapshot_dir)
    print(f"快照保存于: {snapshot_path}")

    os.unlink(cfg_path)
    # 清理临时目录（仅测试使用）
    #try:
    #    os.remove(snapshot_path)
    #    os.rmdir(snapshot_dir)
    #except OSError:
    #    pass
    print("config 模块自检完成。")