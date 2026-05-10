"""
inference 模块

职责：对单张或批量航空影像执行滑窗推理，输出二值掩膜（GeoTIFF/PNG），
      并可提取建筑物轮廓导出为 GeoJSON/Shapefile 矢量格式，
      自动识别输入影像坐标系并传递给输出矢量。

项目：基于 U-Net + MobileNetV2 的建筑物轮廓自动提取系统 (GTX 1050 Ti 适配版)
技术栈：Python 3.8, PyTorch 1.12.1, SMP 0.3.2, Albumentations 1.3.0
"""

import json
import logging
import os
import time
from typing import List, Optional, Tuple

import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import rasterio
from geopandas.io.file import fiona
from rasterio.features import shapes as rio_shapes
import torch

# 导入 geopandas 用于 Shapefile 导出（可选依赖）
try:
    import geopandas as gpd
    from shapely.geometry import shape, mapping

    HAS_GEOPANDAS = True
except ImportError:
    HAS_GEOPANDAS = False
    gpd = None
    shape = None
    mapping = None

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

# 归一化参数
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _load_model(model_path: str, config: Config) -> torch.nn.Module:
    """加载模型权重并返回 eval 模式的模型。"""
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    model = model_module.build_model(config)
    checkpoint = torch.load(model_path, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict(state)
    model.cuda() if torch.cuda.is_available() else None
    model.eval()
    logger.info(f"模型已加载: {model_path}")
    return model


def _prepare_input(image: np.ndarray) -> np.ndarray:
    """
    确保输入为 RGB 三通道 uint8 数组 (H, W, 3)。
    若为灰度图（1通道），复制为三通道；若为 RGBA，丢弃 Alpha。
    """
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    elif image.shape[2] == 4:
        image = image[:, :, :3]
    elif image.shape[2] != 3:
        raise ValueError(f"不支持的通道数: {image.shape[2]}，期望 1、3 或 4。")
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
    return image


def _build_normalize_transform() -> A.Compose:
    """仅包含 ImageNet 归一化 + ToTensor 的变换。"""
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=1.0),
        ToTensorV2(),
    ])


def _predict_full_mask(
        model: torch.nn.Module,
        image: np.ndarray,
        window_size: int,
        overlap: int,
        batch_size: int,
        amp: bool,
) -> np.ndarray:
    """
    滑窗推理并高斯融合，返回全图概率图 (H, W) float32，值域 [0,1]。
    """
    H, W = image.shape[:2]
    patches, coords = utils.sliding_window_split(image, window_size, overlap)

    transform = _build_normalize_transform()
    device = next(model.parameters()).device

    # 预处理所有子图
    processed = []
    for patch in patches:
        patch_f = patch.astype(np.float32) / 255.0
        t = transform(image=patch_f)
        processed.append(t["image"])
    prob_patches = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(processed), batch_size):
            batch = torch.stack(processed[i:i + batch_size]).to(device)
            with torch.cuda.amp.autocast(enabled=amp and torch.cuda.is_available()):
                logits = model(batch)
            probs = torch.sigmoid(logits).cpu().numpy()
            for j in range(probs.shape[0]):
                prob_patches.append(probs[j, 0])  # (H, W)
    full_mask = utils.gaussian_blend_merge(prob_patches, coords, (H, W), overlap)
    return full_mask


def predict_single_image(
        image_path: str,
        model_or_path,  # torch.nn.Module or str
        config: Config,
        output_mask_path: Optional[str] = None,
        save_geotiff: bool = True,
) -> Tuple[np.ndarray, Optional[str], Optional[list], Optional[object]]:
    """
    对单张影像执行推理，保存二值掩膜并返回。

    Args:
        image_path: 输入影像路径。
        model_or_path: 模型实例或模型权重文件路径（str）。
        config: 全局配置对象。
        output_mask_path: 输出掩膜路径，若为 None 则自动生成。
        save_geotiff: 若原图有地理参考则保存为 GeoTIFF，否则保存 PNG。

    Returns:
        Tuple[np.ndarray, Optional[str], Optional[list]]:
            - mask: 二值掩膜 (H, W)，值 0 或 255，dtype uint8
            - crs_wkt: 坐标系的 WKT 字符串（如果有的话）
            - transform_list: 仿射变换矩阵列表 [origin_x, pixel_x, rotation_x,
                                                  origin_y, rotation_y, pixel_y]
            - crs_obj: rasterio CRS 对象（保持原始参数顺序）
    """
    if isinstance(model_or_path, str):
        model = _load_model(model_or_path, config)
    else:
        model = model_or_path  # 已加载的模型

    # 读取影像并提取坐标系信息
    with rasterio.open(image_path) as src:
        img = src.read()  # (C, H, W)
        h, w = src.height, src.width
        profile = src.profile
        has_geo = src.crs is not None
        crs_wkt = src.crs.to_wkt() if has_geo else None
        transform_list = list(src.transform) if has_geo else None
        crs_obj = src.crs if has_geo else None  # 保留原始 CRS 对象

        # 输出坐标系统信息
        if has_geo:
            logger.info(f"输入影像坐标系: {src.crs.to_string()}")
            logger.info(f"仿射变换矩阵: {src.transform}")
            print(f"📍 坐标系: {src.crs.to_string()}")
            print(f"   仿射变换: {src.transform}")

            # 尝试获取 EPSG 代码
            try:
                epsg = src.crs.to_epsg()
                if epsg:
                    logger.info(f"EPSG 代码: {epsg}")
                    print(f"   EPSG: {epsg}")
                else:
                    logger.info("CRS 无 EPSG 代码，使用 WKT")
                    print(f"   ⚠️  无 EPSG 代码，将使用 WKT")
            except Exception as e:
                logger.warning(f"获取 EPSG 代码失败: {e}")
        else:
            logger.info("输入影像无地理参考信息，将使用像素坐标系")
            print(f"📍 坐标系: 无（使用像素坐标系，默认 WGS84 EPSG:4326）")

    # 将 (C, H, W) 转为 (H, W, C)
    img = np.transpose(img, (1, 2, 0))
    img = _prepare_input(img)  # 确保 RGB uint8

    logger.info(f"开始推理: {image_path}, 尺寸: {h}x{w}")

    t0 = time.time()
    prob = _predict_full_mask(
        model, img,
        window_size=config.inference.window_size,
        overlap=config.inference.overlap,
        batch_size=config.inference.batch_size,
        amp=config.train.amp,
    )
    mask = (prob > 0.6).astype(np.uint8) * 255
    elapsed = time.time() - t0
    logger.info(f"推理完成，耗时 {elapsed:.2f} 秒")

    # 确定输出路径
    if output_mask_path is None:
        base = os.path.splitext(os.path.basename(image_path))[0]
        if has_geo and save_geotiff:
            output_mask_path = os.path.join(config.inference.output_mask_dir, f"{base}_mask.tif")
        else:
            output_mask_path = os.path.join(config.inference.output_mask_dir, f"{base}_mask.png")

    os.makedirs(os.path.dirname(output_mask_path), exist_ok=True)

    # 保存掩膜，保留地理参考
    if has_geo and save_geotiff:
        out_profile = profile.copy()
        out_profile.update({
            "count": 1,
            "dtype": "uint8",
            "compress": "lzw",
        })
        with rasterio.open(output_mask_path, "w", **out_profile) as dst:
            dst.write(mask, 1)
        logger.info(f"掩膜已保存为 GeoTIFF: {output_mask_path}")
    else:
        # 保存为 PNG
        import cv2
        cv2.imwrite(output_mask_path, mask)
        logger.info(f"掩膜已保存为 PNG: {output_mask_path}")

    return mask, crs_wkt, transform_list, crs_obj


def predict_batch_folder(
        input_dir: str,
        output_dir: str,
        model_path: str,
        config: Config,
) -> None:
    """
    批量处理文件夹内所有影像，复用模型。

    Args:
        input_dir: 输入影像目录。
        output_dir: 输出掩膜目录。
        model_path: 模型权重文件路径。
        config: 全局配置。
    """
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")
    os.makedirs(output_dir, exist_ok=True)

    # 收集所有影像文件
    exts = ('.tif', '.tiff', '.png', '.jpg', '.jpeg')
    files = [f for f in os.listdir(input_dir) if f.lower().endswith(exts)]
    if not files:
        logger.warning(f"输入目录中未找到影像文件: {input_dir}")
        return
    logger.info(f"找到 {len(files)} 个影像文件，开始批量推理...")

    # 加载模型一次
    model = _load_model(model_path, config)

    for idx, fname in enumerate(files, start=1):
        img_path = os.path.join(input_dir, fname)
        # 根据输入文件格式决定输出格式
        base_name = os.path.splitext(fname)[0]
        out_ext = '.tif' if fname.lower().endswith(('.tif', '.tiff')) else '.png'
        out_path = os.path.join(output_dir, f"{base_name}_mask{out_ext}")
        try:
            predict_single_image(img_path, model, config, output_mask_path=out_path, save_geotiff=True)
            logger.info(f"已完成 {idx}/{len(files)}: {fname}")
        except Exception as e:
            logger.error(f"处理 {fname} 失败: {e}")


def _polygon_area(coords):
    """
    使用 Shoelace 公式计算多边形面积（坐标格式：[[x1,y1], [x2,y2], ...]）。
    假设第一个点和最后一个点相同。
    """
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    area = 0.0
    n = len(coords)
    for i in range(n - 1):
        area += xs[i] * ys[i + 1] - xs[i + 1] * ys[i]
    return abs(area) / 2.0


def _pixel_to_geo_coords(polygon_coords, transform_list):
    """
    将像素坐标转换为地理坐标。

    Args:
        polygon_coords: 多边形坐标列表 [[x1, y1], [x2, y2], ...]（像素坐标）
        transform_list: 仿射变换参数 [a, b, c, d, e, f]
                       对应 GDAL 标准: [pixel_width, rotation_x, origin_x,
                                      rotation_y, pixel_height, origin_y]

    Returns:
        地理坐标列表
    """
    # ✅ 修复：使用正确的 GDAL 仿射变换公式
    # rasterio 的 transform 顺序: [a, b, c, d, e, f]
    # 其中:
    #   a = pixel width (通常为正)
    #   b = row rotation (通常为0)
    #   c = x origin (左上角X坐标)
    #   d = column rotation (通常为0)
    #   e = pixel height (通常为负，因为Y轴向下)
    #   f = y origin (左上角Y坐标)

    a = transform_list[0]  # pixel_width
    b = transform_list[1]  # row_rotation
    c = transform_list[2]  # origin_x
    d = transform_list[3]  # column_rotation
    e = transform_list[4]  # pixel_height (negative)
    f = transform_list[5]  # origin_y

    geo_coords = []
    for px, py in polygon_coords:
        # ✅ 正确的 GDAL 仿射变换公式
        geo_x = c + a * px + b * py
        geo_y = f + d * px + e * py
        geo_coords.append([geo_x, geo_y])

    return geo_coords


def export_contours(
        mask: np.ndarray,
        output_path: str,
        format: str = "geojson",
        min_area: float = 0.0,
        crs_wkt: Optional[str] = None,
        transform_list: Optional[list] = None,
        crs_obj: Optional[object] = None,
) -> None:
    """
    从二值掩膜中提取建筑物多边形并导出为 GeoJSON 或 Shapefile。

    Args:
        mask: 二值掩膜 (H, W)，值 0 或 255，dtype uint8。
        output_path: 输出文件路径。
        format: 输出格式，支持 "geojson" 或 "shapefile"。
        min_area: 最小面积（像素²），过滤小于此值的碎斑。
        crs_wkt: 坐标系的 WKT 字符串（可选）。
        transform_list: 仿射变换矩阵列表（可选）。
        crs_obj: rasterio CRS 对象（可选，优先使用以保持参数顺序）。
    """
    format_lower = format.lower()

    if format_lower not in ("geojson", "shapefile"):
        raise NotImplementedError("仅支持 GeoJSON 和 Shapefile 格式导出。")

    if format_lower == "shapefile" and not HAS_GEOPANDAS:
        raise ImportError(
            "导出 Shapefile 需要安装 geopandas。请运行: pip install geopandas"
        )

    # 判断是否有地理参考
    has_geo = crs_wkt is not None and transform_list is not None

    if has_geo:
        logger.info(f"使用地理坐标系导出矢量")
    else:
        logger.info("使用默认坐标系 EPSG:4326 (WGS84)")

    # 将掩膜转换为 0/1 二值（rasterio.features.shapes 需要值区分）
    mask_bin = (mask > 127).astype(np.uint8)
    # 提取所有连通区域及其值：只取值为 1 的区域
    results = rio_shapes(mask_bin, mask_bin != 0, connectivity=4)  # 4 邻域

    features = []
    for geom, value in results:
        # geom 是 GeoJSON-like dict: {'type': 'Polygon', 'coordinates': [...]}
        # 过滤面积
        # ⚠️ 关键修复：rio_shapes 返回的坐标是像素坐标，需要转换为地理坐标
        if has_geo and transform_list:
            # 转换所有环的坐标（外环 + 内环）
            coordinates = geom['coordinates']
            transformed_coordinates = []

            for ring in coordinates:
                # ring 是 [[x1,y1], [x2,y2], ...] 格式的像素坐标
                geo_ring = _pixel_to_geo_coords(ring, transform_list)
                transformed_coordinates.append(geo_ring)

            geom['coordinates'] = transformed_coordinates

            # 使用外环计算面积（用于过滤）- 使用像素面积
            outer_pixel = coordinates[0]  # 转换前的像素坐标
            area_pixel = _polygon_area(outer_pixel)

            # 计算地理面积（平方米）- 仅用于记录，不存入 Shapefile
            outer_geo = transformed_coordinates[0]
            area_geo = _polygon_area(outer_geo)
        else:
            # 无地理参考，直接使用像素坐标
            outer = geom['coordinates'][0]
            area_pixel = _polygon_area(outer)
            area_geo = area_pixel

        # 过滤小面积（使用像素面积）
        if area_pixel < min_area:
            continue

        features.append({
            "type": "Feature",
            "properties": {
                "area_px": round(area_pixel, 2),  # 像素面积
                "area_m2": round(area_geo / 10000, 2) if has_geo else 0  # 公顷（1公顷=10000平方米）
            },
            "geometry": geom,
        })

    # 根据格式导出
    if format_lower == "geojson":
        # 构建 GeoJSON FeatureCollection
        geojson_dict = {
            "type": "FeatureCollection",
            "features": features,
        }

        # 如果有地理参考，添加正确的 CRS 信息
        if has_geo and crs_wkt:
            try:
                # 优先使用原始 CRS 对象
                if crs_obj is not None:
                    epsg_code = crs_obj.to_epsg()
                else:
                    from rasterio.crs import CRS
                    crs_obj_temp = CRS.from_wkt(crs_wkt)
                    epsg_code = crs_obj_temp.to_epsg()

                if epsg_code:
                    # 标准 GeoJSON CRS 声明
                    geojson_dict["crs"] = {
                        "type": "name",
                        "properties": {
                            "name": f"urn:ogc:def:crs:EPSG::{epsg_code}"
                        }
                    }
                    logger.info(f"GeoJSON CRS 设置为: EPSG:{epsg_code}")
                else:
                    # 如果没有 EPSG 代码，使用 WKT
                    logger.warning("CRS 没有 EPSG 代码，GeoJSON 将不包含 CRS 信息")
                    logger.warning("建议在 GIS 软件中手动指定坐标系")
            except Exception as e:
                logger.warning(f"解析 CRS 失败: {e}，GeoJSON 将不包含 CRS 信息")
        else:
            # 无地理参考时使用 WGS84
            geojson_dict["crs"] = {
                "type": "name",
                "properties": {
                    "name": "urn:ogc:def:crs:EPSG::4326"
                }
            }

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(geojson_dict, f, indent=2)
        logger.info(f"轮廓已导出至 (GeoJSON): {output_path}，共 {len(features)} 个多边形")

    elif format_lower == "shapefile":
        # 使用 geopandas 导出为 Shapefile
        from shapely.geometry import shape

        geometries = []
        properties_list = []

        for feat in features:
            try:
                geom = shape(feat['geometry'])
                geometries.append(geom)
                properties_list.append(feat['properties'])
            except Exception as e:
                logger.warning(f"转换几何体失败: {e}")
                continue

        # ✅ 关键修复：直接使用 EPSG 代码初始化 GeoDataFrame
        epsg_code = None

        # 优先从 crs_obj 获取 EPSG
        if has_geo and crs_obj is not None:
            try:
                epsg_code = crs_obj.to_epsg()
                logger.info(f"从 crs_obj 获取到 EPSG: {epsg_code}")
            except Exception as e:
                logger.warning(f"从 crs_obj 获取 EPSG 失败: {e}")

        # 如果 crs_obj 没有，从 WKT 获取
        if epsg_code is None and has_geo and crs_wkt:
            try:
                from rasterio.crs import CRS
                crs_temp = CRS.from_wkt(crs_wkt)
                epsg_code = crs_temp.to_epsg()
                logger.info(f"从 WKT 获取到 EPSG: {epsg_code}")
            except Exception as e:
                logger.warning(f"从 WKT 获取 EPSG 失败: {e}")

        # 根据是否获取到 EPSG 代码创建 GeoDataFrame
        if epsg_code:
            # ✅ 对于 EPSG:26986，fiona 写入的 .prj 文件中 Standard_Parallel 参数顺序是颠倒的
            # 我们需要手动修正这个问题

            gdf = gpd.GeoDataFrame(properties_list, geometry=geometries, crs=f"EPSG:{epsg_code}")
            logger.info(f"Shapefile 坐标系设置为: EPSG:{epsg_code}")
            logger.info(f"GeoDataFrame CRS: {gdf.crs.to_string()}")

            # 导出 Shapefile
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            gdf.to_file(output_path, driver='ESRI Shapefile')

            # ✅ 修正 .prj 文件中的 Standard_Parallel 参数顺序
            prj_path = output_path.replace('.shp', '.prj')
            if os.path.exists(prj_path):
                try:
                    with open(prj_path, 'r', encoding='utf-8') as f:
                        prj_content = f.read()

                    # 提取 Standard_Parallel 参数
                    import re
                    params = re.findall(r'PARAMETER\["Standard_Parallel_(\d+)",([\d.]+)\]', prj_content)

                    if len(params) >= 2:
                        sp1_val = float(params[0][1])
                        sp2_val = float(params[1][1])

                        # 如果 SP1 > SP2，说明顺序颠倒了（这是 fiona/GDAL 的已知问题）
                        if sp1_val > sp2_val:
                            logger.warning(f"检测到 Standard_Parallel 参数顺序颠倒: SP1={sp1_val}, SP2={sp2_val}")
                            logger.info("正在修正参数顺序...")

                            # 使用临时占位符交换两个值
                            prj_content = prj_content.replace(
                                f'PARAMETER["Standard_Parallel_1",{sp1_val}]',
                                f'PARAMETER["Standard_Parallel_1_TEMP",{sp1_val}]'
                            )
                            prj_content = prj_content.replace(
                                f'PARAMETER["Standard_Parallel_2",{sp2_val}]',
                                f'PARAMETER["Standard_Parallel_2",{sp1_val}]'
                            )
                            prj_content = prj_content.replace(
                                f'PARAMETER["Standard_Parallel_1_TEMP",{sp1_val}]',
                                f'PARAMETER["Standard_Parallel_1",{sp2_val}]'
                            )

                            # 写回修正后的内容
                            with open(prj_path, 'w', encoding='utf-8') as f:
                                f.write(prj_content)

                            logger.info(f"Standard_Parallel 参数已修正: SP1={sp2_val}, SP2={sp1_val}")
                            print(f"✅ Standard_Parallel 参数顺序已修正")
                        else:
                            logger.info(f"Standard_Parallel 参数顺序正确: SP1={sp1_val}, SP2={sp2_val}")

                    # 记录最终的 .prj 内容
                    logger.info(f"生成的 .prj 文件内容:\n{prj_content}")

                except Exception as e:
                    logger.error(f"修正 .prj 文件失败: {e}")

            logger.info(f"轮廓已导出至 (Shapefile): {output_path}，共 {len(features)} 个多边形")

        elif has_geo:
            # 有地理参考但没有 EPSG 代码，使用 WKT
            logger.warning("无法获取 EPSG 代码，将使用 WKT")
            gdf = gpd.GeoDataFrame(properties_list, geometry=geometries)
            if crs_obj:
                gdf.set_crs(crs_obj.to_dict(), inplace=True)
            else:
                from rasterio.crs import CRS
                crs_temp = CRS.from_wkt(crs_wkt)
                gdf.set_crs(crs_temp.to_dict(), inplace=True)
            logger.info(f"Shapefile 坐标系设置为: {gdf.crs.to_string()}")

            # 导出 Shapefile
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            gdf.to_file(output_path, driver='ESRI Shapefile')

            logger.info(f"轮廓已导出至 (Shapefile): {output_path}，共 {len(features)} 个多边形")

            # 验证生成的 .prj 文件
            prj_path = output_path.replace('.shp', '.prj')
            if os.path.exists(prj_path):
                with open(prj_path, 'r', encoding='utf-8') as f:
                    prj_content = f.read()
                logger.info(f"生成的 .prj 文件内容:\n{prj_content}")
        else:
            # 无地理参考，使用 WGS84
            gdf = gpd.GeoDataFrame(properties_list, geometry=geometries, crs="EPSG:4326")
            logger.info("Shapefile 坐标系设置为: EPSG:4326 (WGS84)")

            # 导出 Shapefile
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            gdf.to_file(output_path, driver='ESRI Shapefile')

            logger.info(f"轮廓已导出至 (Shapefile): {output_path}，共 {len(features)} 个多边形")

        # 验证生成的 .prj 文件
        prj_path = output_path.replace('.shp', '.prj')
        if os.path.exists(prj_path):
            with open(prj_path, 'r', encoding='utf-8') as f:
                prj_content = f.read()
            logger.info(f"生成的 .prj 文件内容:\n{prj_content}")


# ======================== 自检代码 ========================
if __name__ == "__main__":
    import sys
    import argparse
    import glob

    # 解析命令行参数
    parser = argparse.ArgumentParser(description="inference 模块推理入口")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--model", type=str, default=None, help="模型权重文件路径")
    parser.add_argument("--image", type=str, default=None, help="单张影像路径（优先使用）")
    parser.add_argument("--input-dir", type=str, default=None, help="批量推理的输入目录")
    parser.add_argument("--threshold", type=float, default=0.6, help="二值化阈值（默认0.6）")
    parser.add_argument("--export-contours", action="store_true", help="是否导出轮廓（GeoJSON）")
    parser.add_argument("--export-shape", action="store_true", help="是否导出轮廓（Shapefile）")
    parser.add_argument("--min-area", type=float, default=50.0, help="最小轮廓面积（像素²）")
    args = parser.parse_args()

    # 1. 加载配置
    if args.config:
        config_path = args.config
    else:
        config_path = os.path.join("configs", "config_test.yaml")
        if not os.path.isfile(config_path):
            config_path = "config.yaml"

    if not os.path.isfile(config_path):
        print(f"错误：找不到配置文件: {config_path}")
        print("用法: python -m src.inference --config configs/config_test.yaml")
        sys.exit(1)

    print(f"使用配置文件: {config_path}")

    try:
        from .config import load_config
    except ImportError:
        from config import load_config

    try:
        config = load_config(config_path)
    except Exception as e:
        print(f"加载配置失败: {e}")
        sys.exit(1)

    # 2. 确定模型路径
    if args.model:
        model_path = args.model
    else:
        model_path = os.path.join(config.train.checkpoint_dir, "best_model.pth")

    if not os.path.isfile(model_path):
        print(f"错误：找不到模型文件: {model_path}")
        print("用法: python -m src.inference --model checkpoints/best_model.pth")
        sys.exit(1)

    print(f"使用模型文件: {model_path}")
    print(f"二值化阈值: {args.threshold}")
    print()

    # 3. 初始化日志
    log_file = os.path.join(config.train.log_dir, "inference.log")
    os.makedirs(config.train.log_dir, exist_ok=True)
    utils.setup_logger(log_file=log_file, level=config.system.log_level)
    logger.info("推理初始化开始。")

    # 4. 执行推理
    try:
        if args.image:
            # 单张影像推理
            print(f"🔍 单张影像推理模式")
            print(f"输入影像: {args.image}")

            if not os.path.isfile(args.image):
                print(f"错误：影像文件不存在: {args.image}")
                sys.exit(1)

            # 确定输出路径
            base_name = os.path.splitext(os.path.basename(args.image))[0]
            output_mask_path = os.path.join(config.inference.output_mask_dir, "inference", f"{base_name}_mask.png")

            # 推理
            mask, crs_wkt, transform_list, crs_obj = predict_single_image(
                image_path=args.image,
                model_or_path=model_path,
                config=config,
                output_mask_path=output_mask_path,
                save_geotiff=True,
            )

            print(f"✅ 掩膜已保存: {output_mask_path}")
            print(f"📊 掩膜尺寸: {mask.shape}")
            print(f"🏠 建筑物像素占比: {(mask > 127).sum() / mask.size * 100:.2f}%")

            # 可选：导出轮廓（GeoJSON）
            if args.export_contours:
                contour_path = os.path.join(config.inference.output_contour_dir, "inference",
                                            f"{base_name}_contours.geojson")
                export_contours(
                    mask=mask,
                    output_path=contour_path,
                    format="geojson",
                    min_area=args.min_area,
                    crs_wkt=crs_wkt,
                    transform_list=transform_list,
                    crs_obj=crs_obj,
                )
                print(f"   GeoJSON 已导出: {os.path.basename(contour_path)}")

            # 可选：导出轮廓（Shapefile）
            if args.export_shape:
                if not HAS_GEOPANDAS:
                    print(f"  ⚠️  导出 Shapefile 失败：缺少 geopandas 库")
                    print(f"  安装方法: pip install geopandas")
                else:
                    shape_path = os.path.join(config.inference.output_contour_dir, "inference",
                                              f"{base_name}_contours.shp")
                    export_contours(
                        mask=mask,
                        output_path=shape_path,
                        format="shapefile",
                        min_area=args.min_area,
                        crs_wkt=crs_wkt,
                        transform_list=transform_list,
                        crs_obj=crs_obj,
                    )
                    print(f"  📐 Shapefile 已导出: {os.path.basename(shape_path)}")

        elif args.input_dir:
            # 批量推理
            print(f"🔍 批量推理模式")
            print(f"输入目录: {args.input_dir}")
            print(f"输出目录: {config.inference.output_mask_dir}")
            if args.export_contours or args.export_shape:
                print(f"轮廓导出: GeoJSON={args.export_contours}, Shapefile={args.export_shape}")
                print(f"最小面积: {args.min_area} 像素²")
            print()

            if not os.path.isdir(args.input_dir):
                print(f"错误：输入目录不存在: {args.input_dir}")
                sys.exit(1)

            # 收集所有影像文件
            exts = ('.tif', '.tiff', '.png', '.jpg', '.jpeg')
            input_files = [f for f in os.listdir(args.input_dir) if f.lower().endswith(exts)]

            if not input_files:
                print(f"错误：输入目录中未找到影像文件")
                sys.exit(1)

            print(f"找到 {len(input_files)} 个影像文件")
            print()

            # 加载模型一次
            model = _load_model(model_path, config)

            success_count = 0
            fail_count = 0

            for idx, fname in enumerate(input_files, start=1):
                try:
                    img_path = os.path.join(args.input_dir, fname)
                    base_name = os.path.splitext(fname)[0]

                    # 决定输出格式
                    out_ext = '.tif' if fname.lower().endswith(('.tif', '.tiff')) else '.png'
                    output_mask_path = os.path.join(config.inference.output_mask_dir, f"{base_name}_mask{out_ext}")

                    print(f"[{idx}/{len(input_files)}] 处理: {fname}")

                    # 推理
                    mask, crs_wkt, transform_list, crs_obj = predict_single_image(
                        image_path=img_path,
                        model_or_path=model,
                        config=config,
                        output_mask_path=output_mask_path,
                        save_geotiff=True,
                    )

                    print(f"  ✅ 掩膜已保存: {os.path.basename(output_mask_path)}")
                    print(f"  📊 建筑物像素占比: {(mask > 127).sum() / mask.size * 100:.2f}%")
                    success_count += 1

                    # 导出轮廓（GeoJSON）
                    if args.export_contours:
                        contour_path = os.path.join(config.inference.output_contour_dir,
                                                    f"{base_name}_contours.geojson")
                        export_contours(
                            mask=mask,
                            output_path=contour_path,
                            format="geojson",
                            min_area=args.min_area,
                            crs_wkt=crs_wkt,
                            transform_list=transform_list,
                            crs_obj=crs_obj,
                        )
                        print(f"  📐 GeoJSON 已导出: {os.path.basename(contour_path)}")

                    # 导出轮廓（Shapefile）
                    if args.export_shape:
                        if HAS_GEOPANDAS:
                            shape_path = os.path.join(config.inference.output_contour_dir, f"{base_name}_contours.shp")
                            export_contours(
                                mask=mask,
                                output_path=shape_path,
                                format="shapefile",
                                min_area=args.min_area,
                                crs_wkt=crs_wkt,
                                transform_list=transform_list,
                                crs_obj=crs_obj,
                            )
                            print(f"   Shapefile 已导出: {os.path.basename(shape_path)}")
                        else:
                            print(f"  ⚠️  跳过 Shapefile 导出：缺少 geopandas")

                    print()

                except Exception as e:
                    fail_count += 1
                    print(f"  ❌ 处理失败: {e}")
                    logger.error(f"处理 {fname} 失败: {e}")

            print("\n" + "=" * 60)
            print(f"批量推理完成！")
            print(f"  成功: {success_count}/{len(input_files)}")
            print(f"  失败: {fail_count}/{len(input_files)}")
            print("=" * 60)
            logger.info(f"批量推理完成：成功 {success_count}/{len(input_files)}，失败 {fail_count}。")

        else:
            # 默认模式：对 test/ 目录下的全部影像进行推理
            print(f"🔍 测试集批量推理模式（使用 test/ 目录）")

            # 查找 test 目录
            test_dir = os.path.join(config.data.raw_dir, "test")
            if not os.path.isdir(test_dir):
                print(f"错误：测试目录不存在: {test_dir}")
                sys.exit(1)

            # 查找所有影像文件
            exts = ('*.tif', '*.tiff', '*.png', '*.jpg', '*.jpeg')
            test_images = []
            for ext in exts:
                test_images.extend(glob.glob(os.path.join(test_dir, ext)))

            if not test_images:
                print(f"错误：在 {test_dir} 中未找到影像文件")
                sys.exit(1)

            print(f"找到 {len(test_images)} 个测试影像")
            print(f"输出目录: {config.inference.output_mask_dir}/test")
            print(f"轮廓目录: {config.inference.output_contour_dir}/test")
            print(f"二值化阈值: {args.threshold}")
            if args.export_contours or args.export_shape:
                print(f"最小轮廓面积: {args.min_area} 像素²")
            print()

            # 检查 geopandas 可用性
            if args.export_shape and not HAS_GEOPANDAS:
                print("⚠️  警告：未安装 geopandas，无法导出 Shapefile")
                print("   安装方法: pip install geopandas")
                print()

            # 加载模型（只加载一次，提高效率）
            model = _load_model(model_path, config)

            # 批量处理所有影像
            success_count = 0
            fail_count = 0

            for idx, test_image in enumerate(test_images, start=1):
                try:
                    base_name = os.path.splitext(os.path.basename(test_image))[0]
                    print(f"\n[{idx}/{len(test_images)}] 处理: {test_image}")

                    # 推理
                    output_mask_path = os.path.join(config.inference.output_mask_dir, "test", f"{base_name}_mask.png")

                    mask, crs_wkt, transform_list, crs_obj = predict_single_image(
                        image_path=test_image,
                        model_or_path=model,
                        config=config,
                        output_mask_path=output_mask_path,
                        save_geotiff=True,
                    )

                    print(f"  ✅ 掩膜已保存: {os.path.basename(output_mask_path)}")
                    print(f"  📊 建筑物像素占比: {(mask > 127).sum() / mask.size * 100:.2f}%")
                    success_count += 1

                    # 导出轮廓（GeoJSON）
                    if args.export_contours:
                        contour_path = os.path.join(config.inference.output_contour_dir, "test",
                                                    f"{base_name}_contours.geojson")
                        export_contours(
                            mask=mask,
                            output_path=contour_path,
                            format="geojson",
                            min_area=args.min_area,
                            crs_wkt=crs_wkt,
                            transform_list=transform_list,
                            crs_obj=crs_obj,
                        )
                        print(f"  📐 GeoJSON 已导出: {os.path.basename(contour_path)}")

                    # 导出轮廓（Shapefile）
                    if args.export_shape:
                        if HAS_GEOPANDAS:
                            shape_path = os.path.join(config.inference.output_contour_dir, "test",
                                                      f"{base_name}_contours.shp")
                            export_contours(
                                mask=mask,
                                output_path=shape_path,
                                format="shapefile",
                                min_area=args.min_area,
                                crs_wkt=crs_wkt,
                                transform_list=transform_list,
                                crs_obj=crs_obj,
                            )
                            print(f"   Shapefile 已导出: {os.path.basename(shape_path)}")
                        else:
                            print(f"  ⚠️  跳过 Shapefile 导出：缺少 geopandas")

                except Exception as e:
                    fail_count += 1
                    print(f"  ❌ 处理失败: {e}")
                    logger.error(f"处理 {test_image} 失败: {e}")

            # 输出统计信息
            print("\n" + "=" * 60)
            print(f"推理完成！")
            print(f"  成功: {success_count}/{len(test_images)}")
            print(f"  失败: {fail_count}/{len(test_images)}")
            print("=" * 60)
            logger.info(f"测试集批量推理完成：成功 {success_count}/{len(test_images)}，失败 {fail_count}。")

    except KeyboardInterrupt:
        print("\n⚠️  推理被用户中断")
        logger.warning("推理被用户中断。")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 推理失败: {e}")
        logger.exception("推理过程中发生错误。")
        sys.exit(1)
