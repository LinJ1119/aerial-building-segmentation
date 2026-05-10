"""
model 模块

职责：构建 U-Net + MobileNetV2 分割模型，管理预训练权重，提供检查点保存/恢复
      及编码器冻结/解冻功能。

项目：基于 U-Net + MobileNetV2 的建筑物轮廓自动提取系统 (GTX 1050 Ti 适配版)
技术栈：Python 3.8, PyTorch 1.12.1, SMP 0.3.2, Albumentations 1.3.0
"""

import logging
import os
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

# 兼容直接运行和模块运行两种方式
try:
    from .config import Config
except ImportError:
    from config import Config

logger = logging.getLogger(__name__)


def build_model(config: Config) -> nn.Module:
    """
    根据配置构建 U-Net + MobileNetV2 模型。

    Args:
        config: 全局配置对象。

    Returns:
        torch.nn.Module: 模型实例，位于 GPU 上（若可用），输出为 logits。

    Raises:
        ImportError: 若 smp 库未安装。
        RuntimeError: 模型构建失败。
    """
    # 强制使用二分类，忽略可能配置的其他值
    classes = 1
    if config.model.classes != 1:
        logger.warning(f"配置 model.classes={config.model.classes}，但系统仅支持二分类，已强制使用 classes=1")

    encoder_name = config.model.encoder
    encoder_weights = config.model.encoder_weights

    logger.info(f"构建模型: U-Net, encoder={encoder_name}, encoder_weights={encoder_weights}, classes={classes}")

    # 尝试加载模型，若预训练权重下载失败则降级为随机初始化
    try:
        model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=classes,
            activation=None,  # 输出 logits
        )
        logger.info("成功加载 ImageNet 预训练权重。")
    except Exception as e:
        if encoder_weights and encoder_weights.lower() != "none":
            logger.warning(
                f"加载预训练权重 '{encoder_weights}' 失败: {e}。"
                "将使用随机初始化的编码器。"
            )
        model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=None,
            in_channels=3,
            classes=classes,
            activation=None,
        )
        logger.info("已使用随机初始化构建模型。")

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型总参数量: {total_params:,} (训练中: {trainable_params:,})")
    if total_params > 8_000_000:
        logger.warning(f"模型参数量超过 8M (实际: {total_params:,})，请检查是否符合需求。")

    # 移至 GPU
    if torch.cuda.is_available():
        model = model.cuda()
        logger.info("模型已移动到 GPU。")
    else:
        logger.info("CUDA 不可用，模型保留在 CPU。")

    return model


def freeze_encoder(model: nn.Module) -> None:
    """
    冻结编码器参数，仅保留解码器可训练。

    Args:
        model: U-Net 模型实例。
    """
    if hasattr(model, "encoder"):
        model.encoder.requires_grad_(False)
        logger.info("编码器已冻结。")
    else:
        logger.warning("模型没有 encoder 属性，无法冻结。")


def unfreeze_encoder(model: nn.Module) -> None:
    """
    解冻编码器参数，允许全部权重更新。

    Args:
        model: U-Net 模型实例。
    """
    if hasattr(model, "encoder"):
        model.encoder.requires_grad_(True)
        logger.info("编码器已解冻，全部参数可训练。")
    else:
        logger.warning("模型没有 encoder 属性，无法解冻。")


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: str,
    metadata: Optional[dict] = None,
) -> None:
    """
    保存训练检查点，包含模型状态、优化器状态、训练轮次、损失及元数据。

    Args:
        model: 模型实例。
        optimizer: 优化器实例。
        epoch: 当前 epoch 编号。
        loss: 验证损失（用于决定最佳模型）。
        path: 检查点保存路径（.pth 文件）。
        metadata: 额外元信息字典（如配置快照）。
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
        "metadata": metadata or {},
    }
    torch.save(checkpoint, path)
    logger.info(f"检查点已保存至: {path} (epoch={epoch}, loss={loss:.6f})")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[int, float, dict]:
    """
    加载训练检查点，恢复模型和优化器状态。

    Args:
        path: 检查点文件路径。
        model: 模型实例（将加载状态字典到该模型）。
        optimizer: 优化器实例（可选，若提供则恢复优化器状态）。

    Returns:
        (epoch, loss, metadata) 三元组。

    Raises:
        FileNotFoundError: 检查点文件不存在。
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"检查点文件不存在: {path}")

    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logger.info("优化器状态已恢复。")
    else:
        logger.info("未恢复优化器状态（未提供或检查点中无状态）。")

    epoch = checkpoint.get("epoch", 0)
    loss = checkpoint.get("loss", float("inf"))
    metadata = checkpoint.get("metadata", {})

    logger.info(f"检查点已加载: epoch={epoch}, loss={loss:.6f}")
    return epoch, loss, metadata


# ======================== 自检代码 ========================
if __name__ == "__main__":
    import sys
    import time

    # 简单日志
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # 检查依赖
    try:
        import segmentation_models_pytorch as _
    except ImportError:
        logger.error("未安装 segmentation-models-pytorch，无法运行自检。请执行: pip install segmentation-models-pytorch==0.3.2")
        sys.exit(1)

    # 构造一个模拟 Config 用于自检（不使用真实配置文件，仅测试核心功能）
    from dataclasses import replace
    try:
        from config import Config, ModelConfig
    except ImportError:
        logger.error("无法导入 config 模块，请确保 config.py 在同一目录。")
        sys.exit(1)

    # 使用默认配置创建一个测试 config
    test_cfg = Config(
        experiment_name="model_test",
        data=None,  # 此处不使用
    )
    # 确保 model 配置正确
    test_cfg = replace(test_cfg, model=ModelConfig(
        encoder="mobilenet_v2",
        encoder_weights="imagenet",
        classes=1,
        activation=None,
    ))

    print("===== 1. 构建模型 =====")
    try:
        model = build_model(test_cfg)
    except Exception as e:
        logger.exception("模型构建失败")
        sys.exit(1)

    # 打印参数量
    total = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total:,} (目标 ≤ 8,000,000)")

    # 2. 前向传播测试
    print("\n===== 2. 前向传播测试 =====")
    device = next(model.parameters()).device
    test_input = torch.randn(1, 3, 256, 256).to(device)
    model.eval()
    with torch.no_grad():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            # 显存基线（需要 utils 支持，但这里简化，直接记录显存变化）
            mem_before = torch.cuda.memory_allocated()
            t0 = time.time()
            output = model(test_input)
            torch.cuda.synchronize()
            t_elapsed = time.time() - t0
            mem_after = torch.cuda.memory_allocated()
            mem_delta = (mem_after - mem_before) / (1024 ** 2)
            print(f"推理时间: {t_elapsed*1000:.2f} ms")
            print(f"显存增量: {mem_delta:.2f} MB (目标 ≤ 200 MB)")
        else:
            output = model(test_input)
    print(f"输出形状: {output.shape} (期望: torch.Size([1, 1, 256, 256]))")
    assert output.shape == (1, 1, 256, 256), "输出形状不符合预期！"

    # 3. 冻结/解冻测试
    print("\n===== 3. 冻结/解冻编码器 =====")
    freeze_encoder(model)
    # 检查 encoder 参数 requires_grad
    enc_grad = [p.requires_grad for p in model.encoder.parameters()]
    print(f"冻结后，编码器可训练参数数量: {sum(enc_grad)} (期望: 0)")
    unfreeze_encoder(model)
    enc_grad_after = [p.requires_grad for p in model.encoder.parameters()]
    print(f"解冻后，编码器可训练参数数量: {sum(enc_grad_after)} (期望: >0)")

    # 4. 检查点保存/加载测试
    print("\n===== 4. 检查点保存与加载 =====")
    import tempfile
    dummy_optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    tmp_file = os.path.join("D:\\Building_seg20260413\\Building_seg\\checkpoints", "test_checkpoint.pth")
    save_checkpoint(
        model, dummy_optimizer, epoch=5, loss=0.123, path=tmp_file,
        metadata={"note": "test"}
    )
    # 加载到新模型
    model2 = build_model(test_cfg)  # 创建一个随机初始化的模型
    opt2 = torch.optim.Adam(model2.parameters(), lr=1e-4)
    epoch_loaded, loss_loaded, meta_loaded = load_checkpoint(tmp_file, model2, opt2)
    print(f"加载的 epoch: {epoch_loaded}, loss: {loss_loaded}, metadata: {meta_loaded}")
    # 清理
    #os.remove(tmp_file)
    print("检查点功能正常。")

    print("\nmodel 模块自检完成。")