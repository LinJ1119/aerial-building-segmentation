"""
main.py - 建筑物轮廓自动提取系统统一入口
项目: U-Net + MobileNetV2 (GTX 1050 Ti 适配版)
用法:
  python main.py --mode train --config configs/config_test.yaml
  python main.py --mode evaluate --config configs/config_test.yaml --model checkpoints/best_model.pth
  python main.py --mode inference --config configs/config_test.yaml --model checkpoints/best_model.pth --image "D:\\DataDownload\\Massachusetts_Buildings_Dataset\\Massachusetts Buildings Dataset_tiff_datasets\\test\\22828930_15.tiff"
  python main.py --mode inference --config configs/config_test.yaml --model checkpoints/best_model.pth --input-dir "D:\\DataDownload\\Massachusetts_Buildings_Dataset\\Massachusetts Buildings Dataset_tiff_datasets\\test"
"""

import argparse
import sys
import os

# 将 src 目录加入 sys.path，确保能从根目录导入模块
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

# 使用明确的包导入（消除静态分析警告）
from src.config import load_config
from src.train import run_training
from src.evaluate import run_evaluation
from src.inference import predict_single_image, predict_batch_folder, export_contours

def main():
    parser = argparse.ArgumentParser(
        description="建筑物轮廓自动提取系统"
    )

    parser.add_argument(
        "--mode", required=True, choices=["train", "evaluate", "inference"],
        help="运行模式: train (训练), evaluate (评估), inference (推理)"
    )
    parser.add_argument(
        "--config", required=True,
        help="配置文件路径 (例如 configs/config_test.yaml)"
    )
    parser.add_argument(
        "--model",
        help="模型权重文件路径 (评估/推理时需要)"
    )
    parser.add_argument(
        "--image",
        help="单张影像路径 (推理模式可用)"
    )
    parser.add_argument(
        "--input-dir",
        help="批量推理的输入目录 (推理模式可用)"
    )
    parser.add_argument(
        "--output-dir",
        help="推理输出目录 (可选，默认使用配置文件中的路径)"
    )
    parser.add_argument(
        "--output-subdir",
        default="test",
        help="输出子目录名称 (默认: test，完整路径为 outputs/masks/test/)"
    )
    parser.add_argument(
        "--export-shape",
        action="store_true",
        help="是否导出 Shapefile 格式的建筑物轮廓"
    )
    parser.add_argument(
        "--export-geojson",
        action="store_true",
        help="是否导出 GeoJSON 格式的建筑物轮廓"
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=50.0,
        help="最小轮廓面积（像素²），过滤小于此值的碎斑 (默认: 50.0)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="二值化阈值 (默认: 0.6)"
    )

    args = parser.parse_args()

    # 检查配置文件是否存在
    if not os.path.isfile(args.config):
        print(f"错误: 配置文件不存在: {args.config}")
        sys.exit(1)

    # 加载配置
    try:
        config = load_config(args.config)
    except Exception as e:
        print(f"加载配置失败: {e}")
        sys.exit(1)

    # 根据模式分发
    if args.mode == "train":
        print("启动训练...")
        try:
            run_training(config)
        except KeyboardInterrupt:
            print("\n训练被用户中断")
        except Exception as e:
            print(f"训练过程中发生错误: {e}")
            sys.exit(1)

    elif args.mode == "evaluate":
        if not args.model:
            print("错误: 评估模式需要指定 --model 模型权重路径")
            sys.exit(1)

        print("启动评估...")
        try:
            metrics = run_evaluation(config, args.model)
            print("\n评估完成，指标已保存。")
            print("------------------------")
            for k, v in metrics.items():
                print(f"  {k}: {v:.4f}")
        except Exception as e:
            print(f"评估过程中发生错误: {e}")
            sys.exit(1)

    elif args.mode == "inference":
        if not args.model:
            print("错误: 推理模式需要指定 --model 模型权重路径")
            sys.exit(1)
        if not args.image and not args.input_dir:
            print("错误: 推理模式需要指定 --image 或 --input-dir")
            sys.exit(1)

        print("启动推理...")
        print(f"  输出子目录: {args.output_subdir}")
        if args.export_shape or args.export_geojson:
            print(f"  轮廓导出: Shapefile={args.export_shape}, GeoJSON={args.export_geojson}")
            print(f"  最小面积: {args.min_area} 像素²")
        print()

        try:
            # 构建输出目录路径
            output_base = args.output_dir or config.inference.output_mask_dir
            output_mask_dir = os.path.join(output_base, args.output_subdir)
            output_contour_dir = os.path.join(config.inference.output_contour_dir, args.output_subdir)

            if args.image:
                # 单张推理
                if not os.path.isfile(args.image):
                    print(f"错误: 影像文件不存在: {args.image}")
                    sys.exit(1)

                base_name = os.path.splitext(os.path.basename(args.image))[0]

                # 决定输出格式
                out_ext = '.tif' if args.image.lower().endswith(('.tif', '.tiff')) else '.png'
                output_mask_path = os.path.join(output_mask_dir, f"{base_name}_mask{out_ext}")

                # ✅ 修复：接收 4 个返回值
                mask, crs_wkt, transform_list, crs_obj = predict_single_image(
                    image_path=args.image,
                    model_or_path=args.model,
                    config=config,
                    output_mask_path=output_mask_path,
                    save_geotiff=True
                )
                print(f"✅ 掩膜已保存: {output_mask_path}")
                print(f"📊 建筑物像素占比: {(mask > 127).sum() / mask.size * 100:.2f}%")

                # ✅ 修复：导出轮廓时传递 CRS 参数
                if args.export_geojson:
                    contour_path = os.path.join(output_contour_dir, f"{base_name}_contours.geojson")
                    export_contours(
                        mask=mask,
                        output_path=contour_path,
                        format="geojson",
                        min_area=args.min_area,
                        crs_wkt=crs_wkt,
                        transform_list=transform_list,
                        crs_obj=crs_obj,
                    )
                    print(f"📐 GeoJSON 已导出: {contour_path}")

                if args.export_shape:
                    try:
                        shape_path = os.path.join(output_contour_dir, f"{base_name}_contours.shp")
                        export_contours(
                            mask=mask,
                            output_path=shape_path,
                            format="shapefile",
                            min_area=args.min_area,
                            crs_wkt=crs_wkt,
                            transform_list=transform_list,
                            crs_obj=crs_obj,
                        )
                        print(f"📐 Shapefile 已导出: {shape_path}")
                    except ImportError as e:
                        print(f"⚠️  导出 Shapefile 失败: {e}")
                        print("   安装方法: pip install geopandas")
            else:
                # 批量推理
                if not os.path.isdir(args.input_dir):
                    print(f"错误: 输入目录不存在: {args.input_dir}")
                    sys.exit(1)

                # 收集所有影像文件
                from glob import glob
                exts = ('*.tif', '*.tiff', '*.png', '*.jpg', '*.jpeg')
                input_files = []
                for ext in exts:
                    input_files.extend(glob(os.path.join(args.input_dir, ext)))

                if not input_files:
                    print(f"错误: 输入目录中未找到影像文件")
                    sys.exit(1)

                print(f"找到 {len(input_files)} 个影像文件\n")

                success_count = 0
                fail_count = 0

                for idx, img_path in enumerate(input_files, start=1):
                    try:
                        fname = os.path.basename(img_path)
                        base_name = os.path.splitext(fname)[0]

                        # 决定输出格式
                        out_ext = '.tif' if fname.lower().endswith(('.tif', '.tiff')) else '.png'
                        output_mask_path = os.path.join(output_mask_dir, f"{base_name}_mask{out_ext}")

                        print(f"[{idx}/{len(input_files)}] 处理: {fname}")

                        # ✅ 修复：接收 4 个返回值
                        mask, crs_wkt, transform_list, crs_obj = predict_single_image(
                            image_path=img_path,
                            model_or_path=args.model,
                            config=config,
                            output_mask_path=output_mask_path,
                            save_geotiff=True
                        )
                        print(f"  ✅ 掩膜已保存: {os.path.basename(output_mask_path)}")
                        print(f"  📊 建筑物像素占比: {(mask > 127).sum() / mask.size * 100:.2f}%")
                        success_count += 1

                        # ✅ 修复：导出轮廓时传递 CRS 参数
                        if args.export_geojson:
                            contour_path = os.path.join(output_contour_dir, f"{base_name}_contours.geojson")
                            export_contours(
                                mask=mask,
                                output_path=contour_path,
                                format="geojson",
                                min_area=args.min_area,
                                crs_wkt=crs_wkt,
                                transform_list=transform_list,
                                crs_obj=crs_obj,
                            )
                            print(f"  📐 GeoJSON 已导出")

                        if args.export_shape:
                            try:
                                shape_path = os.path.join(output_contour_dir, f"{base_name}_contours.shp")
                                export_contours(
                                    mask=mask,
                                    output_path=shape_path,
                                    format="shapefile",
                                    min_area=args.min_area,
                                    crs_wkt=crs_wkt,
                                    transform_list=transform_list,
                                    crs_obj=crs_obj,
                                )
                                print(f"   Shapefile 已导出")
                            except ImportError as e:
                                print(f"  ⚠️  跳过 Shapefile: {e}")

                        print()

                    except Exception as e:
                        fail_count += 1
                        print(f"  ❌ 处理失败: {e}")
                        import traceback
                        traceback.print_exc()

                print("\n" + "=" * 60)
                print(f"批量推理完成！")
                print(f"  成功: {success_count}/{len(input_files)}")
                print(f"  失败: {fail_count}/{len(input_files)}")
                print("=" * 60)

        except Exception as e:
            print(f"推理过程中发生错误: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    print("\n程序正常结束。")
    sys.exit(0)


if __name__ == "__main__":
    main()
