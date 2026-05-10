#!/usr/bin/env python
"""环境检测脚本，用于验证开发环境是否正确配置"""
import sys
import torch
import segmentation_models_pytorch as smp
import albumentations as A
import cv2

def main():
    print("=" * 50)
    print("环境检测开始...")
    print("=" * 50)

    # 1. Python 版本检查
    py_version = sys.version_info
    if py_version.major == 3 and py_version.minor == 8:
        print(f"✅ Python 版本: {py_version.major}.{py_version.minor}.{py_version.micro} (符合 3.8 要求)")
        if py_version.micro != 20:
            print(f"⚠️ 当前为 3.8.{py_version.micro}，建议使用 3.8.20 以保证完全一致")
    else:
        print(f"❌ Python 版本: {py_version.major}.{py_version.minor} (要求 3.8.x)")
        return 1

    # 2. PyTorch 与 CUDA 检查
    print(f"✅ PyTorch 版本: {torch.__version__}")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"✅ GPU: {gpu_name}, 显存: {total_mem:.2f} GB")
        if total_mem >= 3.9:
            print("✅ 显存容量满足 4 GB 要求")
        else:
            print("⚠️ 显存小于 4 GB，请注意显存限制")
    else:
        print("❌ CUDA 不可用，请检查驱动和 PyTorch 安装")
        return 1

    # 3. 核心库版本检查
    print(f"✅ SMP 版本: {smp.__version__}")
    if smp.__version__ == "0.3.2":
        print("✅ SMP 版本符合 0.3.2 要求")
    else:
        print(f"⚠️ SMP 版本为 {smp.__version__}，建议使用 0.3.2")

    print(f"✅ Albumentations 版本: {A.__version__}")
    print(f"✅ OpenCV 版本: {cv2.__version__}")

    # 4. 显存限制测试
    try:
        torch.cuda.set_per_process_memory_fraction(0.75)
        print("✅ 显存限制功能正常（已设置为 75%）")
    except Exception as e:
        print(f"❌ 显存限制设置失败: {e}")

    # 5. 模型构建测试
    try:
        model = smp.Unet('mobilenet_v2', encoder_weights=None, classes=1)
        model = model.cuda()  # 将模型移动到 GPU
        x = torch.randn(1, 3, 256, 256).cuda()
        with torch.no_grad():
            y = model(x)
        print(f"✅ 模型构建与前向传播测试通过，输出尺寸: {y.shape}")
    except Exception as e:
        print(f"❌ 模型构建失败: {e}")
        return 1

    print("=" * 50)
    print("🎉 环境检测全部通过！可以开始开发。")
    print("=" * 50)
    return 0

if __name__ == "__main__":
    sys.exit(main())
