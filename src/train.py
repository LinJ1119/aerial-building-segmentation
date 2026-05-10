"""
train 模块

职责：编排完整训练流程，包括混合精度训练、梯度累积、OOM 自动恢复、
      学习率调度、检查点保存、TensorBoard 可视化及样本对比图生成。

项目：基于 U-Net + MobileNetV2 的建筑物轮廓自动提取系统 (GTX 1050 Ti 适配版)
技术栈：Python 3.8, PyTorch 1.12.1, SMP 0.3.2, Albumentations 1.3.0
"""

import os
import time
import logging
import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import segmentation_models_pytorch as smp

# 导入前置模块（兼容直接运行和模块运行两种方式）
try:
    from .config import Config
    from . import utils
    from . import data as data_module
    from . import model as model_module
except ImportError:
    from config import Config
    import utils
    import data as data_module
    import model as model_module

logger = logging.getLogger(__name__)


class Trainer:
    """封装训练状态与逻辑，支持 AMP、梯度累积、OOM 恢复。"""

    def __init__(
        self,
        config: Config,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: optim.Optimizer,
        scheduler: optim.lr_scheduler._LRScheduler,
        criterion: nn.Module,
        scaler: torch.cuda.amp.GradScaler,
        writer: SummaryWriter,
        log_dir: str,
    ):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.scaler = scaler
        self.writer = writer
        self.log_dir = log_dir

        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.peak_memory_mb = 0.0

        # 为 OOM 恢复保存原始 batch_size
        self.original_batch_size = config.train.batch_size
        self.oom_count = 0

    def train_one_epoch(self) -> float:
        """运行一个训练 epoch，返回平均损失。"""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        optimizer = self.optimizer
        scaler = self.scaler
        grad_accum = self.config.train.grad_accumulation

        optimizer.zero_grad()
        for batch_idx, (images, masks) in enumerate(self.train_loader):
            images = images.cuda(non_blocking=True)
            masks = masks.cuda(non_blocking=True)

            with torch.cuda.amp.autocast(enabled=self.config.train.amp):
                logits = self.model(images)
                loss = self.criterion(logits, masks)
                # 梯度累积时，损失需按累积步数平均
                loss = loss / grad_accum

            scaler.scale(loss).backward()

            if (batch_idx + 1) % grad_accum == 0 or (batch_idx + 1) == num_batches:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            total_loss += loss.item() * grad_accum  # 还原原始损失用于日志

            # 每 batch 记录显存使用
            if torch.cuda.is_available():
                current_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
                self.peak_memory_mb = max(self.peak_memory_mb, current_mem)

        avg_loss = total_loss / num_batches
        return avg_loss

    @torch.no_grad()
    def validate(self) -> float:
        """在验证集上计算平均损失。"""
        self.model.eval()
        total_loss = 0.0
        for images, masks in self.val_loader:
            images = images.cuda(non_blocking=True)
            masks = masks.cuda(non_blocking=True)
            with torch.cuda.amp.autocast(enabled=self.config.train.amp):
                logits = self.model(images)
                loss = self.criterion(logits, masks)
            total_loss += loss.item()
        return total_loss / len(self.val_loader)

    def save_checkpoint(self, epoch: int, loss: float, is_best: bool):
        """保存检查点，若 is_best 则额外保存 best_model.pth。"""
        ckpt_dir = self.config.train.checkpoint_dir
        os.makedirs(ckpt_dir, exist_ok=True)
        filename = f"checkpoint_epoch_{epoch:03d}.pth"
        path = os.path.join(ckpt_dir, filename)

        metadata = {
            "experiment": self.config.experiment_name,
            "peak_memory_mb": self.peak_memory_mb,
            "oom_count": self.oom_count,
        }
        model_module.save_checkpoint(
            self.model, self.optimizer, epoch, loss, path, metadata
        )
        if is_best:
            best_path = os.path.join(ckpt_dir, "best_model.pth")
            # 直接复制（也可重新保存）
            model_module.save_checkpoint(
                self.model, self.optimizer, epoch, loss, best_path, metadata
            )
            logger.info(f"新的最佳模型已保存: {best_path} (val_loss={loss:.6f})")

    def _log_metrics(self, epoch: int, train_loss: float, val_loss: float):
        """记录标量到 TensorBoard 和控制台。"""
        lr = self.optimizer.param_groups[0]["lr"]
        self.writer.add_scalar("Loss/train", train_loss, epoch)
        self.writer.add_scalar("Loss/val", val_loss, epoch)
        self.writer.add_scalar("LR", lr, epoch)
        if torch.cuda.is_available():
            self.writer.add_scalar("Memory/peak_mb", self.peak_memory_mb, epoch)

        logger.info(
            f"Epoch {epoch:03d}/{self.config.train.epochs} - "
            f"train_loss: {train_loss:.6f}, val_loss: {val_loss:.6f}, "
            f"lr: {lr:.2e}, peak_mem: {self.peak_memory_mb:.1f} MB"
        )

    def _save_sample_predictions(self, epoch: int):
        """从验证集取 4 张样本，保存原始图、真实掩膜、预测掩膜的对比图。"""
        try:
            self.model.eval()
            images, masks = next(iter(self.val_loader))
            images = images[:4].cuda()
            masks = masks[:4].cuda()
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=self.config.train.amp):
                    logits = self.model(images)
                preds = torch.sigmoid(logits) > 0.5

            # 转换为 numpy 用于 matplotlib (H,W,3 或 H,W)
            import matplotlib
            matplotlib.use('Agg')  # 非交互式后端，避免显示窗口
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(4, 3, figsize=(12, 10))
            for i in range(4):
                # 图像反归一化（近似显示）
                img = images[i].cpu().numpy().transpose(1, 2, 0)
                # 原图是 imagenet 归一化，简单恢复 0-1 显示
                img = np.clip(img * 0.25 + 0.5, 0, 1)  # 粗略可视化
                axes[i, 0].imshow(img)
                axes[i, 0].set_title("Image" if i == 0 else "")
                axes[i, 0].axis("off")

                true = masks[i].cpu().squeeze().numpy()
                axes[i, 1].imshow(true, cmap="gray")
                axes[i, 1].set_title("Ground Truth" if i == 0 else "")
                axes[i, 1].axis("off")

                pred = preds[i].cpu().squeeze().numpy()
                axes[i, 2].imshow(pred, cmap="gray")
                axes[i, 2].set_title("Prediction" if i == 0 else "")
                axes[i, 2].axis("off")

            plt.tight_layout()
            sample_dir = os.path.join(self.log_dir, "samples")
            os.makedirs(sample_dir, exist_ok=True)
            filepath = os.path.join(sample_dir, f"epoch_{epoch:03d}.png")
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close(fig)
            logger.info(f"样本对比图已保存: {filepath}")

            # 写入 TensorBoard
            self.writer.add_figure("Predictions/sample", fig, epoch, close=True)
        except Exception as e:
            logger.warning(f"保存样本对比图失败: {e}")

    def _emergency_save(self):
        """OOM 发生时保存紧急检查点。"""
        ckpt_dir = self.config.train.checkpoint_dir
        os.makedirs(ckpt_dir, exist_ok=True)
        path = os.path.join(ckpt_dir, f"emergency_epoch_{self.current_epoch:03d}.pth")
        model_module.save_checkpoint(
            self.model, self.optimizer, self.current_epoch, float("inf"), path,
            metadata={"oom": True}
        )
        logger.warning(f"紧急检查点已保存至: {path}")

    def run(self):
        """主训练循环，包含 OOM 恢复逻辑。"""
        for epoch in range(self.config.train.epochs):
            try:
                self.current_epoch = epoch

                t0 = time.time()
                train_loss = self.train_one_epoch()
                val_loss = self.validate()
                epoch_time = time.time() - t0

                self._log_metrics(epoch, train_loss, val_loss)
                logger.info(f"Epoch {epoch:03d} 耗时: {epoch_time:.1f} 秒")

                # 学习率调度
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

                # 保存检查点（最佳验证损失）
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
                self.save_checkpoint(epoch, val_loss, is_best)

                # 每 5 个 epoch 保存对比图
                if (epoch + 1) % 5 == 0:
                    self._save_sample_predictions(epoch)

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    logger.error(f"OOM 发生: {e}")
                    self._emergency_save()

                    # 减小 batch_size 减半
                    new_batch_size = max(1, self.train_loader.batch_size // 2)
                    logger.warning(f"自动将 batch_size 减小为: {new_batch_size}")
                    # 重建 DataLoader
                    # 注意：我们需要保留原始数据集实例，这里简单地从 train_loader 中获取 dataset
                    orig_train_ds = self.train_loader.dataset
                    orig_val_ds = self.val_loader.dataset
                    self.train_loader = data_module.get_dataloaders(
                        orig_train_ds,
                        batch_size=new_batch_size,
                        shuffle=True,
                        num_workers=self.config.system.num_workers,
                        pin_memory=True,
                    )
                    self.val_loader = data_module.get_dataloaders(
                        orig_val_ds,
                        batch_size=new_batch_size,
                        shuffle=False,
                        num_workers=self.config.system.num_workers,
                        pin_memory=True,
                    )
                    # 重建优化器（新数据加载器或梯度累积变化可能导致优化器状态无效，重新初始化）
                    # 这里简单重建一个全新的优化器，但保留模型参数
                    new_lr = self.optimizer.param_groups[0]["lr"] * 0.5  # 降低学习率
                    self.optimizer = optim.Adam(self.model.parameters(), lr=new_lr)
                    # 重新创建 scheduler
                    if self.config.train.lr_scheduler == "cosine":
                        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                            self.optimizer, T_max=self.config.train.epochs
                        )
                    else:
                        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                            self.optimizer, mode='min', patience=5, factor=0.5
                        )
                    self.oom_count += 1
                    logger.info("参数已调整，重新继续当前 epoch。")
                    # 重新执行当前 epoch（注意：会重复部分数据，但训练健壮性允许）
                    # 为了不从当前 epoch 的 for 循环中跳出，这里使用递归或循环？
                    # 简单实现：重新运行当前 epoch 的 train + val
                    try:
                        logger.info(f"重新训练 epoch {self.current_epoch} ...")
                        train_loss = self.train_one_epoch()
                        val_loss = self.validate()
                        # 记录并继续后续操作
                        self._log_metrics(self.current_epoch, train_loss, val_loss)
                        is_best = val_loss < self.best_val_loss
                        if is_best:
                            self.best_val_loss = val_loss
                        self.save_checkpoint(self.current_epoch, val_loss, is_best)
                    except RuntimeError as e2:
                        if "out of memory" in str(e2).lower() and new_batch_size == 1:
                            logger.critical("batch_size=1 仍 OOM，无法继续训练。")
                            raise
                        else:
                            raise
                else:
                    raise  # 非 OOM 异常直接抛出

        # 训练结束，关闭 writer
        self.writer.close()
        logger.info("训练完成。")


def run_training(config: Config) -> None:
    """
    训练入口函数。加载配置，初始化所有组件，启动训练循环。

    Args:
        config: 全局配置对象。
    """
    # 1. 随机种子
    utils.set_seed(config.seed)

    # 2. 日志
    log_dir = config.train.log_dir
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "train.log")
    utils.setup_logger(log_file=log_file, level=config.system.log_level)
    logger.info("训练初始化开始。")

    # 3. 显存硬限制
    utils.enforce_memory_limit(config.system.gpu_memory_fraction)

    # 4. 检查显存
    utils.check_gpu_memory(threshold_gb=3.0)

    # 5. 保存配置快照
    try:
        from .config import save_config_snapshot
    except ImportError:
        from config import save_config_snapshot

    try:
        snapshot_dir = config.train.checkpoint_dir
        save_config_snapshot(config, snapshot_dir)
    except Exception as e:
        logger.warning(f"保存配置快照失败: {e}")

    # 6. 数据集和 DataLoader
    logger.info("创建数据集...")
    train_ds, val_ds, test_ds = data_module.create_datasets(config)
    train_loader = data_module.get_dataloaders(
        train_ds,
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=config.system.num_workers,
        pin_memory=True,
    )
    val_loader = data_module.get_dataloaders(
        val_ds,
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=config.system.num_workers,
        pin_memory=True,
    )
    logger.info(f"训练集样本数: {len(train_ds)}, 验证集样本数: {len(val_ds)}")

    # 7. 模型
    logger.info("构建模型...")
    model = model_module.build_model(config)
    # 可选：冻结编码器（通过配置项，暂未在配置中添加，可后续扩展）
    # if getattr(config.model, 'freeze_encoder', False):
    #     model_module.freeze_encoder(model)

    # 8. 损失函数
    loss_name = config.train.loss.lower()
    if loss_name == "dice":
        criterion = smp.losses.DiceLoss(mode="binary")
        logger.info("使用 DiceLoss")
    elif loss_name == "bce":
        criterion = nn.BCEWithLogitsLoss()
        logger.info("使用 BCEWithLogitsLoss")
    elif loss_name == "dice+bce":
        # 组合损失
        criterion = smp.losses.DiceLoss(mode="binary") + nn.BCEWithLogitsLoss()
        logger.info("使用 Dice+BCE 组合损失")
    else:
        raise ValueError(f"不支持的损失函数: {loss_name}")

    # 9. 优化器
    opt_name = config.train.optimizer.lower()
    if opt_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=config.train.learning_rate)
    elif opt_name == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=config.train.learning_rate, momentum=0.9)
    else:
        raise ValueError(f"不支持的优化器: {opt_name}")
    logger.info(f"优化器: {opt_name}, 学习率: {config.train.learning_rate}")

    # 10. 学习率调度器
    if config.train.lr_scheduler.lower() == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.train.epochs)
        logger.info("学习率调度器: CosineAnnealingLR")
    elif config.train.lr_scheduler.lower() == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
        logger.info("学习率调度器: ReduceLROnPlateau")
    else:
        raise ValueError(f"不支持的 lr_scheduler: {config.train.lr_scheduler}")

    # 11. AMP GradScaler
    scaler = torch.cuda.amp.GradScaler(enabled=config.train.amp)

    # 12. TensorBoard
    writer = SummaryWriter(log_dir=log_dir)
    logger.info(f"TensorBoard 日志目录: {log_dir}")

    # 13. 创建 Trainer 并运行
    trainer = Trainer(
        config=config,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        scaler=scaler,
        writer=writer,
        log_dir=log_dir,
    )

    try:
        trainer.run()
    except KeyboardInterrupt:
        logger.warning("训练被用户手动中断，正在保存检查点...")
        trainer._emergency_save()
        logger.info("紧急检查点已保存，程序退出。")
    finally:
        writer.close()


# ======================== 自检代码 ========================
if __name__ == "__main__":
    import sys
    import argparse

    # 解析命令行参数
    parser = argparse.ArgumentParser(description="train 模块训练入口")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    args = parser.parse_args()

    if args.config:
        config_path = args.config
    else:
        # 尝试默认位置
        config_path = os.path.join("configs", "config.yaml")
        if not os.path.isfile(config_path):
            config_path = "config.yaml"

    if not os.path.isfile(config_path):
        print(f"错误：找不到配置文件: {config_path}")
        print("用法: python -m src.train --config configs/config.yaml")
        sys.exit(1)

    print(f"使用配置文件: {config_path}")

    try:
        from .config import load_config
    except ImportError:
        from config import load_config

    try:
        cfg = load_config(config_path)
    except Exception as e:
        print(f"加载配置失败: {e}")
        sys.exit(1)

    # 运行训练
    try:
        run_training(cfg)
    except Exception as e:
        logger.exception("训练过程中发生错误")
        sys.exit(1)