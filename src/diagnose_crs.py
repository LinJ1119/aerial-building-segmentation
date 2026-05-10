# diagnose_crs.py - 诊断 CRS 问题
import rasterio
import re
import os

# 1. 读取原始影像的 CRS
image_path = r"D:\DataDownload\Massachusetts_Buildings_Dataset\Massachusetts Buildings Dataset_tiff_datasets\test\22828930_15.tiff"
with rasterio.open(image_path) as src:
    print("=" * 80)
    print("原始影像 CRS 信息")
    print("=" * 80)
    print(f"CRS: {src.crs}")
    print(f"EPSG: {src.crs.to_epsg()}")

    wkt_str = src.crs.to_wkt()
    print(f"\nWKT:\n{wkt_str}")
    print(f"\nTransform: {src.transform}")

    # 提取 standard_parallel 参数
    params = re.findall(r'PARAMETER\["standard_parallel_(\d+)",([\d.]+)\]', wkt_str)
    if len(params) >= 2:
        print(f"\nStandard_Parallel_1: {params[0][1]}")
        print(f"Standard_Parallel_2: {params[1][1]}")
        orig_sp1 = float(params[0][1])
        orig_sp2 = float(params[1][1])
    else:
        print("\n⚠️  未找到 Standard_Parallel 参数")
        orig_sp1 = None
        orig_sp2 = None

# 2. 直接读取 Shapefile 的 .prj 文件（绕过 geopandas/fiona）
shp_path = r"D:\Building_seg20260413\Building_seg\outputs\contours\22828930_15_contours.shp"
prj_path = shp_path.replace('.shp', '.prj')

if os.path.exists(prj_path):
    print("\n" + "=" * 80)
    print("Shapefile .prj 文件信息")
    print("=" * 80)

    with open(prj_path, 'r', encoding='utf-8') as f:
        prj_content = f.read()

    print(f"\n.prj 内容:\n{prj_content}")

    # 提取 standard_parallel 参数
    params_shp = re.findall(r'PARAMETER\["standard_parallel_(\d+)",([\d.]+)\]', prj_content)
    if len(params_shp) >= 2:
        print(f"\nStandard_Parallel_1: {params_shp[0][1]}")
        print(f"Standard_Parallel_2: {params_shp[1][1]}")
        shp_sp1 = float(params_shp[0][1])
        shp_sp2 = float(params_shp[1][1])
    else:
        print("\n⚠️  未找到 Standard_Parallel 参数")
        shp_sp1 = None
        shp_sp2 = None
else:
    print(f"\n❌ .prj 文件不存在: {prj_path}")
    shp_sp1 = None
    shp_sp2 = None

# 3. 尝试使用 ogr 读取坐标范围（如果 geopandas 不可用）
print("\n" + "=" * 80)
print("坐标数值范围")
print("=" * 80)

try:
    import geopandas as gpd

    gdf = gpd.read_file(shp_path)
    bounds = gdf.total_bounds
    print(f"X 范围: {bounds[0]:.2f} - {bounds[2]:.2f}")
    print(f"Y 范围: {bounds[1]:.2f} - {bounds[3]:.2f}")

    # 检查第一个多边形
    first_geom = gdf.geometry.iloc[0]
    centroid = first_geom.centroid
    print(f"\n第一个多边形的质心: ({centroid.x:.2f}, {centroid.y:.2f})")

except Exception as e:
    print(f"⚠️  无法使用 geopandas 读取: {e}")
    print("尝试使用 ogr...")

    try:
        from osgeo import ogr

        driver = ogr.GetDriverByName('ESRI Shapefile')
        dataset = driver.Open(shp_path, 0)
        layer = dataset.GetLayer()
        extent = layer.GetExtent()
        print(f"X 范围: {extent[0]:.2f} - {extent[1]:.2f}")
        print(f"Y 范围: {extent[2]:.2f} - {extent[3]:.2f}")

        # 读取第一个要素
        feature = layer.GetNextFeature()
        geom = feature.GetGeometryRef()
        centroid = geom.Centroid()
        print(f"\n第一个多边形的质心: ({centroid.GetX():.2f}, {centroid.GetY():.2f})")

        dataset.Destroy()
    except Exception as e2:
        print(f"❌ 也无法使用 ogr: {e2}")
        print("请手动检查 Shapefile 的坐标范围")

print(f"\n预期范围（EPSG:26986 Massachusetts）:")
print(f"X: ~220000 - 250000 米")
print(f"Y: ~890000 - 910000 米")

# 4. 对比分析
if orig_sp1 is not None and orig_sp2 is not None and shp_sp1 is not None and shp_sp2 is not None:
    print("\n" + "=" * 80)
    print("对比分析")
    print("=" * 80)

    print(f"原始影像: SP1={orig_sp1}, SP2={orig_sp2}")
    print(f"Shapefile: SP1={shp_sp1}, SP2={shp_sp2}")

    if abs(orig_sp1 - shp_sp1) < 0.0001 and abs(orig_sp2 - shp_sp2) < 0.0001:
        print("\n✅ Standard_Parallel 参数完全一致")
        print("   （但注意：rasterio 读取时可能已经颠倒了顺序）")
    elif abs(orig_sp1 - shp_sp2) < 0.0001 and abs(orig_sp2 - shp_sp1) < 0.0001:
        print("\n❌ Standard_Parallel 参数再次颠倒！")
        print(f"   原始影像: SP1={orig_sp1}, SP2={orig_sp2}")
        print(f"   Shapefile: SP1={shp_sp1}, SP2={shp_sp2}")
    else:
        print("\n⚠️  Standard_Parallel 参数不一致（既不相同也不颠倒）")

# 5. 关键发现
print("\n" + "=" * 80)
print("关键发现")
print("=" * 80)

if orig_sp1 is not None and orig_sp2 is not None:
    if orig_sp1 > orig_sp2:
        print("⚠️  原始影像的 Standard_Parallel 参数已经是颠倒的！")
        print(f"   rasterio 读取结果: SP1={orig_sp1} > SP2={orig_sp2}")
        print(f"   正确应该是: SP1=41.716... < SP2=42.683...")
        print("\n这说明问题出在 rasterio/GDAL 读取影像时，而不是我们的代码！")
        print("\n建议：")
        print("1. 使用其他工具（如 QGIS、ArcGIS）检查原始影像的 .prj 文件")
        print("2. 或者直接使用 EPSG:26986 代码，让 GIS 软件自动处理")
    else:
        print("✅ 原始影像的 Standard_Parallel 参数顺序正确")
