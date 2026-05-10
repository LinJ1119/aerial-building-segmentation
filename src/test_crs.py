# test_crs.py - 测试坐标系传递
import rasterio
from rasterio.crs import CRS

# 读取一个测试影像
image_path = r"D:\DataDownload\Massachusetts_Buildings_Dataset\Massachusetts Buildings Dataset_tiff_datasets\test\22828930_15.tiff"

with rasterio.open(image_path) as src:
    print("=" * 60)
    print("原始影像坐标系信息")
    print("=" * 60)
    print(f"CRS: {src.crs}")
    print(f"CRS String: {src.crs.to_string()}")
    print(f"EPSG: {src.crs.to_epsg()}")
    print(f"\nWKT:\n{src.crs.to_wkt()}")
    print(f"\nTransform: {src.transform}")

    # 测试 WKT 转换回 CRS
    crs_from_wkt = CRS.from_wkt(src.crs.to_wkt())
    print("\n" + "=" * 60)
    print("从 WKT 恢复的 CRS")
    print("=" * 60)
    print(f"CRS: {crs_from_wkt}")
    print(f"CRS String: {crs_from_wkt.to_string()}")
    print(f"EPSG: {crs_from_wkt.to_epsg()}")

    # 对比
    print("\n" + "=" * 60)
    print("对比结果")
    print("=" * 60)
    print(f"CRS 是否一致: {src.crs == crs_from_wkt}")
    print(f"EPSG 是否一致: {src.crs.to_epsg() == crs_from_wkt.to_epsg()}")


#终端测试命令：python src/test_crs.py
