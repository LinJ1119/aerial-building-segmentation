"""
evaluate 模块

职责：在测试集上全面评估模型性能，计算多项分割指标（Pixel Accuracy, Precision,
      Recall, F1-Score, IoU），生成 JSON 指标文件及可选 Markdown 评估报告。

项目：基于 U-Net + MobileNetV2 的建筑物轮廓自动提取系统 (GTX 1050 Ti 适配版)
技术栈：Python 3.8, PyTorch 1.12.1, SMP 0.3.2, Albumentations 1.3.0
"""

import json
import logging
import os
import time
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader

# 导入前置模块（兼容直接运行和模块运行两种方式）
try:
    from .config import Config, save_config_snapshot
    from . import utils
    from . import data as data_module
    from . import model as model_module
except ImportError:
    from config import Config, save_config_snapshot
    import utils
    import data as data_module
    import model as model_module

logger = logging.getLogger(__name__)

# 归一化参数（与训练保持一致）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _build_eval_transform() -> A.Compose:
    """构建仅归一化的评估变换（不包含增强）。"""
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=1.0),
        ToTensorV2(),
    ])


def _predict_full_mask(
    model: torch.nn.Module,
    image: np.ndarray,
    window_size: int = 256,
    overlap: int = 64,
    batch_size: int = 8,
    amp: bool = True,
) -> np.ndarray:
    """
    对单张大图执行滑窗推理与高斯融合，返回全图预测概率图。

    Args:
        model: 已加载权重的模型，位于 eval 模式。
        image: 输入 RGB 图像 (H, W, 3)，dtype uint8，值域 [0,255]。
        window_size: 滑窗尺寸。
        overlap: 重叠像素。
        batch_size: 推理批大小。
        amp: 是否使用混合精度推理。

    Returns:
        np.ndarray: 全图概率图 (H, W)，dtype float32，值域 [0,1]。
    """
    H, W = image.shape[:2]
    patches, coords = utils.sliding_window_split(image, window_size, overlap)

    # 构建仅归一化的变换
    transform = _build_eval_transform()
    device = next(model.parameters()).device

    # 预处理所有子图
    processed_patches = []
    for patch in patches:
        # patch 为 uint8 [0,255]，需除以255转为[0,1]以便适配 Normalize(max_pixel_value=1.0)
        patch_float = patch.astype(np.float32) / 255.0
        transformed = transform(image=patch_float)
        processed_patches.append(transformed["image"])  # (3, H, W) tensor

    # 批量化推理
    prob_patches = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(processed_patches), batch_size):
            batch = torch.stack(processed_patches[i:i+batch_size]).to(device)
            with torch.cuda.amp.autocast(enabled=amp):
                logits = model(batch)
            probs = torch.sigmoid(logits).cpu().numpy()  # (B, 1, H, W)
            for j in range(probs.shape[0]):
                prob_patches.append(probs[j, 0])  # 取单通道 (H, W)

    # 高斯融合
    full_mask = utils.gaussian_blend_merge(prob_patches, coords, (H, W), overlap)
    return full_mask


def _compute_metrics(tp: int, fp: int, fn: int, tn: int) -> Dict[str, float]:
    """
    根据混淆矩阵计算评估指标。

    Args:
        tp, fp, fn, tn: 像素级统计（整数）。

    Returns:
        dict: 包含 'pixel_accuracy', 'precision', 'recall', 'f1', 'iou' 的字典。
    """
    total = tp + tn + fp + fn
    pa = (tp + tn) / total if total > 0 else 0.0

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    return {
        "pixel_accuracy": round(pa, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1_score": round(f1, 6),
        "iou": round(iou, 6),
    }


def _generate_report(
    metrics: Dict[str, float],
    confusion: Dict[str, int],
    output_dir: str,
    sample_images: Optional[List[str]] = None,
) -> str:
    """
    生成 Markdown 格式评估报告。

    Args:
        metrics: 指标字典。
        confusion: 混淆矩阵 {'tp': int, 'fp': int, 'fn': int, 'tn': int}。
        output_dir: 报告输出目录。
        sample_images: 可选，对比图路径列表。

    Returns:
        str: 报告文件路径。
    """
    report_path = os.path.join(output_dir, "evaluation_report.md")
    lines = [
        "# 模型评估报告",
        "",
        f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 评估指标",
        "",
        "| 指标 | 值 |",
        "|------|-----|",
        f"| 像素准确率 (Pixel Accuracy) | {metrics['pixel_accuracy']:.4f} |",
        f"| 建筑物类精确率 (Precision) | {metrics['precision']:.4f} |",
        f"| 建筑物类召回率 (Recall) | {metrics['recall']:.4f} |",
        f"| 建筑物类 F1-Score | {metrics['f1_score']:.4f} |",
        f"| 建筑物类 IoU | {metrics['iou']:.4f} |",
        "",
        "## 混淆矩阵",
        "",
        "| | 预测背景 | 预测建筑物 |",
        "|----------|----------|------------|",
        f"| 真实背景 | {confusion['tn']} | {confusion['fp']} |",
        f"| 真实建筑物 | {confusion['fn']} | {confusion['tp']} |",
        "",
        "## 抽样预测对比",
        "",
    ]
    if sample_images:
        for img_path in sample_images:
            lines.append(f"![对比图]({img_path})")
            lines.append("")
    else:
        lines.append("无对比图生成。")
        lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info(f"评估报告已保存至: {report_path}")
    return report_path


def run_evaluation(config: Config, model_path: str) -> Dict[str, float]:
    """
    在测试集上运行评估，计算各项指标并保存结果。

    Args:
        config: 全局配置对象。
        model_path: 训练好的模型权重文件路径 (.pth)。

    Returns:
        dict: 包含评估指标的字典。

    Raises:
        FileNotFoundError: 模型文件不存在。
    """
    # 初始化日志
    log_dir = config.train.log_dir
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "evaluation.log")
    utils.setup_logger(log_file=log_file, level=config.system.log_level)
    logger.info("模型评估开始。")

    # 检查模型文件
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    # 加载模型
    logger.info(f"加载模型权重: {model_path}")
    model = model_module.build_model(config)
    # 直接加载 state_dict（无需恢复优化器）
    checkpoint = torch.load(model_path, map_location="cpu")
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint)))
    model.cuda() if torch.cuda.is_available() else None
    model.eval()
    logger.info("模型已加载并设置为评估模式。")

    # 创建测试数据集（直接使用 split="test"）
    raw_dir = config.data.raw_dir
    skip_on_error = getattr(config.data, "skip_on_error", True)
    test_ds = data_module.MassachusettsDataset(raw_dir, "test", config, skip_on_error=skip_on_error)
    logger.info(f"测试集样本数: {len(test_ds.samples)}")

    # 输出目录
    output_dir = config.inference.output_mask_dir  # 重用推理输出目录，但可自定义
    os.makedirs(output_dir, exist_ok=True)
    # 创建专门的评估结果目录
    eval_dir = os.path.join(output_dir, "evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    # 混淆矩阵累积
    tp_total = fp_total = fn_total = tn_total = 0
    sample_images = []  # 保存对比图路径用于报告

    # 遍历每个测试样本，逐图推理并计算指标
    for sample_idx, stem in enumerate(test_ds.samples):
        logger.info(f"处理样本 {sample_idx+1}/{len(test_ds.samples)}: {stem}")
        try:
            image, mask_gt = test_ds._load_and_validate(stem)
        except Exception as e:
            logger.error(f"加载样本 {stem} 失败: {e}，跳过。")
            if not skip_on_error:
                raise
            continue

        # 标签二值化 (0/1)
        gt_binary = (mask_gt > 127).astype(np.uint8)

        # 推理全图预测概率
        pred_prob = _predict_full_mask(
            model,
            image,
            window_size=config.inference.window_size,
            overlap=config.inference.overlap,
            batch_size=config.inference.batch_size,
            amp=config.train.amp,
        )

        # 二值化预测
        pred_binary = (pred_prob > 0.6).astype(np.uint8)

        # 计算该图的混淆矩阵
        tp = np.logical_and(pred_binary == 1, gt_binary == 1).sum()
        fp = np.logical_and(pred_binary == 1, gt_binary == 0).sum()
        fn = np.logical_and(pred_binary == 0, gt_binary == 1).sum()
        tn = np.logical_and(pred_binary == 0, gt_binary == 0).sum()
        tp_total += tp
        fp_total += fp
        fn_total += fn
        tn_total += tn

        # 保存前 3 张的对比图用于报告
        if sample_idx < 3:
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            # 原图
            axes[0].imshow(image)
            axes[0].set_title("Original Image")
            axes[0].axis("off")
            # 真实掩膜
            axes[1].imshow(gt_binary, cmap="gray")
            axes[1].set_title("Ground Truth")
            axes[1].axis("off")
            # 预测掩膜
            axes[2].imshow(pred_binary, cmap="gray")
            axes[2].set_title("Prediction")
            axes[2].axis("off")
            fig_path = os.path.join(eval_dir, f"sample_{sample_idx:03d}.png")
            plt.savefig(fig_path, dpi=100, bbox_inches="tight")
            plt.close()
            sample_images.append(os.path.relpath(fig_path, output_dir))
            logger.info(f"对比图已保存: {fig_path}")

    # 计算全局指标
    metrics = _compute_metrics(tp_total, fp_total, fn_total, tn_total)
    confusion = {"tp": int(tp_total), "fp": int(fp_total), "fn": int(fn_total), "tn": int(tn_total)}

    # 保存指标 JSON
    metrics_path = os.path.join(eval_dir, "evaluation_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({"metrics": metrics, "confusion": confusion}, f, indent=2)
    logger.info(f"评估指标已保存至: {metrics_path}")

    # 生成 Markdown 报告（始终生成，满足 AC-5.4）
    _generate_report(metrics, confusion, eval_dir, sample_images)

    logger.info("模型评估完成。")
    return metrics


# ======================== 自检代码 ========================
if __name__ == "__main__":
    import sys
    import argparse

    parser = argparse.ArgumentParser(description="evaluate 模块评估入口")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--model_path", type=str, default=None, help="模型权重文件路径")
    args = parser.parse_args()

    if not args.model_path:
        print("错误：必须通过 --model_path 指定模型权重文件路径。")
        print("用法示例：")
        print("  python -m src.evaluate --config configs/config.yaml --model_path checkpoints/best_model.pth")
        sys.exit(1)

    # 确定配置文件路径
    if args.config:
        config_path = args.config
    else:
        # 尝试默认位置
        config_path = os.path.join("configs", "config.yaml")
        if not os.path.isfile(config_path):
            config_path = "config.yaml"

    if not os.path.isfile(config_path):
        print(f"错误：找不到配置文件: {config_path}")
        print("用法: python -m src.evaluate --config configs/config.yaml --model_path checkpoints/best_model.pth")
        sys.exit(1)

    print(f"使用配置文件: {config_path}")
    print(f"使用模型文件: {args.model_path}")

    # 导入配置加载函数（兼容相对导入）
    try:
        from .config import load_config
    except ImportError:
        from config import load_config

    try:
        cfg = load_config(config_path)
    except Exception as e:
        print(f"加载配置失败: {e}")
        sys.exit(1)

    # 运行评估
    try:
        metrics = run_evaluation(cfg, args.model_path)
        print("\n=== 评估结果 ===")
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")
    except Exception as e:
        logger.exception("评估过程中发生错误")
        sys.exit(1)
