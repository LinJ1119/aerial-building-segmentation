"""
utils 模块

职责：提供与业务逻辑无关的通用工具函数，涵盖日志、GPU 显存监控、滑窗切分与高斯融合、
      随机种子设置、YAML 保存等。

项目：基于 U-Net + MobileNetV2 的建筑物轮廓自动提取系统 (GTX 1050 Ti 适配版)
技术栈：Python 3.8, PyTorch 1.12.1, SMP 0.3.2, Albumentations 1.3.0
"""

import logging
import os
import random
from typing import Optional, List, Tuple

import numpy as np
import yaml

logger = logging.getLogger(__name__)


# ======================== 日志 ========================

def setup_logger(log_file: Optional[str] = None, level: str = "INFO") -> logging.Logger:
    """
    配置根日志记录器，同时输出到控制台和（可选的）文件。

    Args:
        log_file: 日志文件路径，None 则仅控制台输出。
        level: 日志级别，如 "INFO"、"DEBUG"。

    Returns:
        logging.Logger: 配置好的根日志记录器。
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(level.upper())

    # 清除已有 handler，避免重复
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台 handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # 文件 handler
    if log_file is not None:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    root_logger.info("日志系统初始化完成")
    return root_logger


# ======================== GPU 显存管理 ========================

def check_gpu_memory(threshold_gb: float = 3.0) -> float:
    """
    获取当前空闲 GPU 显存（GB），若空闲低于阈值则发出警告。

    Args:
        threshold_gb: 显存阈值（GB），低于此值时警告。

    Returns:
        float: 当前空闲显存（GB），若无 GPU 则返回 0.0。
    """
    try:
        import torch
        if not torch.cuda.is_available():
            logger.info("CUDA 不可用，无法检测 GPU 显存。")
            return 0.0

        free_bytes, total_bytes = torch.cuda.mem_get_info()
        free_gb = free_bytes / (1024 ** 3)
        total_gb = total_bytes / (1024 ** 3)
        logger.debug(f"GPU 空闲显存: {free_gb:.2f} GB / 总计: {total_gb:.2f} GB")

        if free_gb < threshold_gb:
            logger.warning(
                f"可用显存不足 {threshold_gb} GB（当前: {free_gb:.2f} GB），"
                "可能导致训练不稳定或 OOM。"
            )
        return free_gb
    except ImportError:
        logger.warning("PyTorch 未安装，跳过 GPU 显存检测。")
        return 0.0


def enforce_memory_limit(fraction: float = 0.75) -> None:
    """
    硬限制当前进程可使用的 GPU 显存比例。

    Args:
        fraction: 可用显存占总显存的比例，取值范围 (0, 1]。
    """
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction 必须在 (0, 1] 之间，当前值: {fraction}")

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(fraction, device=0)
            logger.info(f"已设置进程显存限制为总显存的 {fraction*100:.0f}%")
        else:
            logger.info("CUDA 不可用，跳过显存限制。")
    except ImportError:
        logger.warning("PyTorch 未安装，无法设置显存限制。")


# ======================== 滑窗切分与拼接 ========================

def sliding_window_split(
    image: np.ndarray,
    window_size: int = 256,
    overlap: int = 64
) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """
    将大图按滑动窗口切分为子图，边缘不足时通过镜像填充补全。

    Args:
        image: 输入图像，形状 (H, W) 或 (H, W, C)，dtype uint8 或 float32。
        window_size: 窗口尺寸（正方形）。
        overlap: 重叠像素数。

    Returns:
        patches: 子图列表（与输入相同 dtype）。
        coords: 每个子图左上角在原图坐标系下的坐标 (y, x) 列表。

    Raises:
        TypeError: 输入不是 numpy 数组。
        ValueError: 窗口尺寸过大或重叠无效。
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("输入必须是 numpy.ndarray。")

    if overlap < 0 or overlap >= window_size:
        raise ValueError(f"overlap 应在 [0, {window_size-1}] 之间，当前: {overlap}")

    H, W = image.shape[:2]
    stride = window_size - overlap

    # 生成所有起始坐标（包括可能超出边界的）
    y_starts = list(range(0, H, stride))
    # 确保最后一个窗口能覆盖到边缘，如果最后一步超出，我们仍然保留以用镜像填充
    if y_starts[-1] + window_size < H:
        y_starts.append(H - window_size)  # 紧贴边界，但仍符合镜像填充逻辑？我们保留镜像策略，此处修正为 H-window_size
    # 但为了统一镜像处理，我们允许起始点超出，只需确保 y_starts 覆盖全图，且最后一个起始点可以 > H - window_size
    # 简便：最后一个起始点设为 H - window_size（若 > 0 且未重叠太多），这样可以不用镜像？但镜像要求必须实现，所以我们允许超过。
    # 重新实现：遍历所有使窗口部分覆盖的起始点，包括负的和超出的。
    # 更可靠的方式：计算需要的窗口数量，使窗口覆盖全部区域，然后对每个窗口独立处理。
    # 我们定义 y_starts = list(range(-overlap, H, stride)) 这样保证最左侧可能覆盖不到左边？不需要。只需从0开始，最后用镜像处理边界。
    # 设计为：从0开始，步进stride，直到 y >= H - overlap（即至少覆盖一点）。然后最后一个起始点可能使得 y + window_size > H，我们会用镜像填充。
    y_starts = []
    y = 0
    while y < H:
        y_starts.append(y)
        y += stride
    # 如果最后一个 y 没有覆盖到图像底部（即 y - stride + window_size < H），增加一个起始点刚好使窗口底部对齐底部
    if y_starts[-1] + window_size < H:
        y_starts.append(H - window_size)

    x_starts = []
    x = 0
    while x < W:
        x_starts.append(x)
        x += stride
    if x_starts[-1] + window_size < W:
        x_starts.append(W - window_size)

    patches = []
    coords = []
    for ys in y_starts:
        for xs in x_starts:
            # 提取有效区域
            y1 = max(0, ys)
            y2 = min(H, ys + window_size)
            x1 = max(0, xs)
            x2 = min(W, xs + window_size)
            valid_region = image[y1:y2, x1:x2] if image.ndim == 3 else image[y1:y2, x1:x2]

            # 计算需要在各方向填充的像素数
            pad_top = max(0, -ys)
            pad_bottom = max(0, (ys + window_size) - H)
            pad_left = max(0, -xs)
            pad_right = max(0, (xs + window_size) - W)

            # 如果有多通道，pad 配置需要对应
            if image.ndim == 3:
                pad_width = ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0))
            else:
                pad_width = ((pad_top, pad_bottom), (pad_left, pad_right))

            if any(p > 0 for pw in pad_width for p in pw if isinstance(p, int)):
                # 使用镜像反射填充
                patch = np.pad(valid_region, pad_width, mode='reflect')
            else:
                patch = valid_region.copy()

            patches.append(patch)
            coords.append((ys, xs))

    return patches, coords


def _gaussian_window(window_size: int) -> np.ndarray:
    """
    生成边缘衰减的二维高斯权重矩阵。

    Args:
        window_size: 窗口尺寸（正方形）。

    Returns:
        np.ndarray: 形状 (window_size, window_size)，dtype float32，中心≈1，边缘≈0。
    """
    center = (window_size - 1) / 2.0
    sigma = window_size / 3.0  # 边缘权重约 0.1

    ax = np.arange(window_size, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    gauss = np.exp(-((xx - center) ** 2 + (yy - center) ** 2) / (2.0 * sigma ** 2))
    return gauss.astype(np.float32)


def gaussian_blend_merge(
    patches: List[np.ndarray],
    coords: List[Tuple[int, int]],
    image_size: Tuple[int, int],
    overlap: int
) -> np.ndarray:
    """
    使用高斯加权融合将子图拼接回完整图像。

    Args:
        patches: 子图列表，每个形状 (H, W)，float32 概率图（0-1）。
        coords: 子图左上角在原图中的坐标 (y, x) 列表，与 patches 一一对应。
        image_size: 原图尺寸 (height, width)。
        overlap: 滑窗时使用的重叠量（仅用于日志，不影响计算）。

    Returns:
        np.ndarray: 拼接后的概率图，形状 (height, width)，dtype float32。

    Raises:
        ValueError: patches 与 coords 长度不一致。
    """
    if len(patches) != len(coords):
        raise ValueError(f"patches 数量 ({len(patches)}) 与 coords 数量 ({len(coords)}) 不一致")

    H, W = image_size
    sum_probs = np.zeros((H, W), dtype=np.float64)
    sum_weights = np.zeros((H, W), dtype=np.float64)

    # 预计算高斯权重窗口（假设所有子图尺寸一致）
    if not patches:
        logger.warning("patches 列表为空，返回全零掩膜。")
        return np.zeros(image_size, dtype=np.float32)

    window_size = patches[0].shape[0]  # 假设正方形
    gauss_win = _gaussian_window(window_size)

    for i, (patch, (y0, x0)) in enumerate(zip(patches, coords)):
        if patch.shape[:2] != (window_size, window_size):
            logger.warning(f"子图 {i} 尺寸 {patch.shape} 不匹配窗口 {window_size}，跳过。")
            continue

        # 计算在全图中的有效区域
        y_start = max(0, y0)
        y_end = min(H, y0 + window_size)
        x_start = max(0, x0)
        x_end = min(W, x0 + window_size)

        if y_start >= y_end or x_start >= x_end:
            continue  # 完全在外

        # 对应子图和权重中的切片
        patch_y_start = y_start - y0
        patch_y_end = patch_y_start + (y_end - y_start)
        patch_x_start = x_start - x0
        patch_x_end = patch_x_start + (x_end - x_start)

        patch_crop = patch[patch_y_start:patch_y_end, patch_x_start:patch_x_end]
        weight_crop = gauss_win[patch_y_start:patch_y_end, patch_x_start:patch_x_end]

        # 累加
        sum_probs[y_start:y_end, x_start:x_end] += patch_crop * weight_crop
        sum_weights[y_start:y_end, x_start:x_end] += weight_crop

    # 归一化
    mask = sum_probs / (sum_weights + 1e-8)
    return mask.astype(np.float32)


# ======================== 随机种子 ========================

def set_seed(seed: int) -> None:
    """
    设置 Python、NumPy、PyTorch（含 CUDA）的随机种子，保证可复现。

    Args:
        seed: 随机种子整数。

    Raises:
        TypeError: seed 不是 int 类型。
    """
    if not isinstance(seed, int):
        raise TypeError(f"seed 必须为 int 类型，当前: {type(seed)}")

    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            # 确保确定性，可能影响性能，但保证可复现
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        logger.info(f"已设置随机种子: {seed}，已启用 cuDNN 确定性模式。")
    except ImportError:
        logger.info(f"已设置 Python/NumPy 随机种子: {seed}，PyTorch 不可用。")


# ======================== YAML 文件保存 ========================

def save_yaml(data: dict, path: str) -> None:
    """
    将字典保存为 YAML 文件，自动创建目录。

    Args:
        data: 待保存的字典。
        path: 目标文件路径。
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    logger.info(f"YAML 文件已保存至: {path}")


# ======================== 自检代码 ========================

if __name__ == "__main__":
    # 初始化简单日志
    setup_logger(level="DEBUG")

    # 1. 测试随机种子
    set_seed(42)
    a = random.random()
    b = np.random.rand()
    logger.info(f"随机数检查: random={a:.6f}, numpy={b:.6f}")

    # 2. 测试滑窗切分与拼接（模拟图像）
    test_img = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
    patches, coords = sliding_window_split(test_img, window_size=256, overlap=64)
    logger.info(f"滑窗切分: 图像 512x512 -> {len(patches)} 个子图")
    for i, (p, c) in enumerate(zip(patches, coords)):
        logger.debug(f"  子图 {i}: 形状 {p.shape}, 坐标 {c}")

    # 3. 测试高斯拼接（使用模拟概率图）
    prob_patches = [np.random.rand(256, 256).astype(np.float32) for _ in patches]
    fused = gaussian_blend_merge(prob_patches, coords, (512, 512), overlap=64)
    logger.info(f"拼接结果形状: {fused.shape}, 取值范围: [{fused.min():.4f}, {fused.max():.4f}]")

    # 4. 测试 GPU 显存函数（若可用）
    free_mem = check_gpu_memory(threshold_gb=3.0)
    print(f"当前空闲显存: {free_mem:.2f} GB")

    # 5. 测试显存限制（注意：可能影响后续测试，这里仅演示）
    # enforce_memory_limit(0.75)

    # 6. 测试 save_yaml
    tmp_path = "D:/Building_seg20260413/Building_seg/configs/temp_test_config.yaml"
    save_yaml({"test": 123, "nested": {"a": 1}}, tmp_path)
    # 读取验证
    with open(tmp_path, "r") as f:
        loaded = yaml.safe_load(f)
    assert loaded == {"test": 123, "nested": {"a": 1}}, "YAML 保存/加载不一致！"
    # 注释掉下面这行以保留测试文件用于手动检查
    #os.remove(tmp_path)
    logger.info("save_yaml 测试通过")

    print("utils 模块自检完成。")