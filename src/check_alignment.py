import rasterio
import struct
import os
import re

# 文件路径
mask_path = r"D:\Building_seg20260413\Building_seg\outputs\masks\24179065_15_mask.tif"
shp_path = r"D:\Building_seg20260413\Building_seg\outputs\contours\24179065_15_contours.shp"
prj_path = shp_path.replace('.shp', '.prj')

print("=" * 80)
print("掩膜文件信息")
print("=" * 80)

if os.path.exists(mask_path):
    with rasterio.open(mask_path) as src:
        print(f"CRS: {src.crs}")
        print(f"EPSG: {src.crs.to_epsg()}")
        print(f"Transform: {src.transform}")
        print(f"Bounds: {src.bounds}")
        print(f"  Left:   {src.bounds.left:.2f}")
        print(f"  Right:  {src.bounds.right:.2f}")
        print(f"  Bottom: {src.bounds.bottom:.2f}")
        print(f"  Top:    {src.bounds.top:.2f}")

        # 检查 Standard_Parallel 参数
        wkt = src.crs.to_wkt()
        params = re.findall(r'PARAMETER\["standard_parallel_(\d+)",([\d.]+)\]', wkt)
        if len(params) >= 2:
            print(f"\nStandard_Parallel_1: {params[0][1]}")
            print(f"Standard_Parallel_2: {params[1][1]}")
else:
    print(f"掩膜文件不存在: {mask_path}")

print()
print("=" * 80)
print("矢量文件信息")
print("=" * 80)

if os.path.exists(shp_path):
    # 读取 .prj 文件
    if os.path.exists(prj_path):
        with open(prj_path, 'r', encoding='utf-8') as f:
            prj_content = f.read()
        print(f"CRS (from .prj):")
        print(prj_content[:300] + "...")

        # 提取 Standard_Parallel 参数
        params = re.findall(r'PARAMETER\["Standard_Parallel_(\d+)",([\d.]+)\]', prj_content)
        if len(params) >= 2:
            print(f"\nStandard_Parallel_1: {params[0][1]}")
            print(f"Standard_Parallel_2: {params[1][1]}")
    else:
        print(".prj 文件不存在")

    # 读取 .shp 文件头获取范围
    with open(shp_path, 'rb') as f:
        # Shapefile 文件头是 100 字节
        header = f.read(100)

        # 第 36-67 字节是 Bounding Box (4个 double)
        # Little-endian 格式
        xmin = struct.unpack('<d', header[36:44])[0]
        ymin = struct.unpack('<d', header[44:52])[0]
        xmax = struct.unpack('<d', header[52:60])[0]
        ymax = struct.unpack('<d', header[60:68])[0]

        print(f"\nBounds (from .shp header):")
        print(f"  Min X: {xmin:.2f}")
        print(f"  Max X: {xmax:.2f}")
        print(f"  Min Y: {ymin:.2f}")
        print(f"  Max Y: {ymax:.2f}")

        vec_bounds = (xmin, xmax, ymin, ymax)
else:
    print(f"矢量文件不存在: {shp_path}")
    vec_bounds = None

print()
print("=" * 80)
print("对比分析")
print("=" * 80)

if os.path.exists(mask_path) and vec_bounds:
    with rasterio.open(mask_path) as src:
        mask_bounds = src.bounds

    print(
        f"掩膜范围: X=[{mask_bounds.left:.2f}, {mask_bounds.right:.2f}], Y=[{mask_bounds.bottom:.2f}, {mask_bounds.top:.2f}]")
    print(f"矢量范围: X=[{vec_bounds[0]:.2f}, {vec_bounds[1]:.2f}], Y=[{vec_bounds[2]:.2f}, {vec_bounds[3]:.2f}]")

    # 计算偏移
    x_offset = abs(mask_bounds.left - vec_bounds[0])
    y_offset = abs(mask_bounds.bottom - vec_bounds[2])

    print(f"\nX 方向偏移: {x_offset:.2f} 米")
    print(f"Y 方向偏移: {y_offset:.2f} 米")

    if x_offset > 10 or y_offset > 10:
        print("\n❌ 检测到明显的空间偏移！")
        print("   可能的原因:")
        print("   1. 仿射变换矩阵应用错误")
        print("   2. Standard_Parallel 参数颠倒导致投影计算错误")
        print("   3. 坐标系定义不一致")
    else:
        print("\n✅ 空间位置基本一致（偏移 < 10 米）")