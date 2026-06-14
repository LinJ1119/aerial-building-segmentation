"""
main.py - 建筑物轮廓自动提取系统统一入口
项目: U-Net + MobileNetV2 (GTX 1050 Ti 适配版)
用法:
  python main.py --mode train --config configs/config_test.yaml
  python main.py --mode evaluate --config configs/config_test.yaml --model checkpoints/best_model.pth
  python main.py --mode inference --config configs/config_test.yaml --model checkpoints/best_model.pth --image "D:\\DataDownload\\Massachusetts_Buildings_Dataset\\Massachusetts Buildings Dataset_tiff_datasets\\test\\22828930_15.tiff"
  python main.py --mode inference --config configs/config_test.yaml --model checkpoints/best_model.pth --input-dir "D:\\DataDownload\\Massachusetts_Buildings_Dataset\\Massachusetts Buildings Dataset_tiff_datasets\\test"
"""

import argparse  # 导入命令行参数解析库
import sys  # 导入系统相关功能库，用于退出程序和路径操作
import os  # 导入操作系统路径库，用于文件和目录路径处理

# 将 src 目录加入 sys.path，确保能从根目录导入模块
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

# 使用明确的包导入（消除静态分析警告）
from src.config import load_config  # 导入配置加载函数，用于解析YAML配置文件
from src.train import run_training  # 导入训练入口函数，启动模型训练流程
from src.evaluate import run_evaluation  # 导入评估入口函数，计算模型性能指标
from src.inference import predict_single_image, predict_batch_folder, export_contours  # 导入推理相关函数：单张推理、批量推理、轮廓导出

def main():
    parser = argparse.ArgumentParser(  # 创建一个命令行参数解析器对象
        description="建筑物轮廓自动提取系统"  # 设置程序的简要描述
    )

    parser.add_argument(  # 添加命令行参数定义
        "--mode", required=True, choices=["train", "evaluate", "inference"],  # 参数名，必须提供，限制可选值为三种模式
        help="运行模式: train (训练), evaluate (评估), inference (推理)"  # 参数的帮助信息
    )
    parser.add_argument(  # 添加配置文件路径参数
        "--config", required=True,  # 参数名，必须提供
        help="配置文件路径 (例如 configs/config_test.yaml)"  # 参数帮助信息
    )
    parser.add_argument(  # 添加模型权重文件路径参数（可选）
        "--model",  # 参数名
        help="模型权重文件路径 (评估/推理时需要)"  # 帮助信息说明该参数在评估和推理时必要
    )
    parser.add_argument(  # 添加单张影像路径参数（可选）
        "--image",  # 参数名
        help="单张影像路径 (推理模式可用)"  # 帮助信息
    )
    parser.add_argument(  # 添加批量推理输入目录参数（可选）
        "--input-dir",  # 参数名
        help="批量推理的输入目录 (推理模式可用)"  # 帮助信息
    )
    parser.add_argument(  # 添加输出目录参数（可选，可覆盖配置文件中的设置）
        "--output-dir",  # 参数名
        help="推理输出目录 (可选，默认使用配置文件中的路径)"  # 帮助信息
    )
    parser.add_argument(  # 添加输出子目录参数（可选，有默认值）
        "--output-subdir",  # 参数名
        default="test",  # 默认子目录名称为 "test"
        help="输出子目录名称 (默认: test，完整路径为 outputs/masks/test/)"  # 帮助信息
    )
    parser.add_argument(  # 添加是否导出 Shapefile 的开关参数
        "--export-shape",  # 参数名
        action="store_true",  # 指定动作为存储布尔值，若提供则设为 True
        help="是否导出 Shapefile 格式的建筑物轮廓"  # 帮助信息
    )
    parser.add_argument(  # 添加是否导出 GeoJSON 的开关参数
        "--export-geojson",  # 参数名
        action="store_true",  # 同样为开关参数
        help="是否导出 GeoJSON 格式的建筑物轮廓"  # 帮助信息
    )
    parser.add_argument(  # 添加最小轮廓面积参数（可选，默认50.0）
        "--min-area",  # 参数名
        type=float,  # 参数值类型为浮点数
        default=50.0,  # 默认值 50.0 像素²
        help="最小轮廓面积（像素²），过滤小于此值的碎斑 (默认: 50.0)"  # 帮助信息
    )
    parser.add_argument(  # 添加二值化阈值参数（可选，默认0.6）
        "--threshold",  # 参数名
        type=float,  # 参数值类型为浮点数
        default=0.6,  # 默认阈值为 0.6
        help="二值化阈值 (默认: 0.6)"  # 帮助信息
    )

    args = parser.parse_args()  # 解析命令行参数，返回包含所有参数值的命名空间对象

    # 检查配置文件是否存在
    if not os.path.isfile(args.config):  # 使用 os.path.isfile 检查配置文件路径是否为存在的文件
        print(f"错误: 配置文件不存在: {args.config}")
        sys.exit(1)  # 非零状态码退出，表示异常终止

    # 加载配置
    try:
        config = load_config(args.config)  # 调用加载函数，传入配置文件路径，返回不可变的 Config 对象
    except Exception as e:  # 捕获所有异常
        print(f"加载配置失败: {e}")
        sys.exit(1)

    # 根据模式分发
    if args.mode == "train":  # 如果模式为训练
        print("启动训练...")
        try:
            run_training(config)  # 启动训练，传入配置对象
        except KeyboardInterrupt:  # 捕获用户按下 Ctrl+C 的中断信号
            print("\n训练被用户中断")
        except Exception as e:  # 捕获其他所有异常
            print(f"训练过程中发生错误: {e}")
            sys.exit(1)

    elif args.mode == "evaluate":  # 如果模式为评估
        if not args.model:  # 检查是否提供了模型路径
            print("错误: 评估模式需要指定 --model 模型权重路径")
            sys.exit(1)

        print("启动评估...")
        try:
            metrics = run_evaluation(config, args.model)  # 运行评估，传入配置和模型路径，返回指标字典
            print("\n评估完成，指标已保存。")
            print("------------------------")
            for k, v in metrics.items():  # 遍历指标字典
                print(f"  {k}: {v:.4f}")  # 打印每个指标及其值，保留4位小数
        except Exception as e:
            print(f"评估过程中发生错误: {e}")
            sys.exit(1)

    elif args.mode == "inference":  # 如果模式为推理
        if not args.model:  # 检查模型路径是否提供
            print("错误: 推理模式需要指定 --model 模型权重路径")
            sys.exit(1)
        if not args.image and not args.input_dir:  # 检查是否提供了影像或输入目录
            print("错误: 推理模式需要指定 --image 或 --input-dir")
            sys.exit(1)

        print("启动推理...")
        print(f"  输出子目录: {args.output_subdir}")
        if args.export_shape or args.export_geojson:  # 如果任意一种轮廓导出开关打开
            print(f"  轮廓导出: Shapefile={args.export_shape}, GeoJSON={args.export_geojson}")
            print(f"  最小面积: {args.min_area} 像素²")
        print()

        try:
            # 构建输出目录路径
            output_base = args.output_dir or config.inference.output_mask_dir  # 输出根目录：若命令行未指定则使用配置文件中的值
            output_mask_dir = os.path.join(output_base, args.output_subdir)  # 拼接输出掩膜的完整目录路径
            output_contour_dir = os.path.join(config.inference.output_contour_dir, args.output_subdir)  # 拼接轮廓输出的完整目录路径

            if args.image:  # 单张影像推理分支
                # 单张推理
                if not os.path.isfile(args.image):  # 检查影像文件是否存在
                    print(f"错误: 影像文件不存在: {args.image}")
                    sys.exit(1)

                base_name = os.path.splitext(os.path.basename(args.image))[0]  # 提取不含扩展名的文件名

                # 决定输出格式
                out_ext = '.tif' if args.image.lower().endswith(('.tif', '.tiff')) else '.png'  # 根据输入影像扩展名决定输出格式：tif/tiff->tif，其他->png
                output_mask_path = os.path.join(output_mask_dir, f"{base_name}_mask{out_ext}")  # 构造输出掩膜文件完整路径

                # ✅ 接收 4 个返回值
                mask, crs_wkt, transform_list, crs_obj = predict_single_image(  # 调用单张影像推理函数，返回掩膜数组、CRS WKT、仿射变换列表、CRS对象
                    image_path=args.image,  # 输入影像路径
                    model_or_path=args.model,  # 模型路径或模型对象
                    config=config,  # 配置对象
                    output_mask_path=output_mask_path,  # 输出掩膜保存路径
                    save_geotiff=True  # 若原图有地理参考则保存为GeoTIFF
                )
                print(f"✅ 掩膜已保存: {output_mask_path}")
                print(f"📊 建筑物像素占比: {(mask > 127).sum() / mask.size * 100:.2f}%")  # 计算并打印建筑物像素占比

                # ✅ 导出轮廓时传递 CRS 参数
                if args.export_geojson:  # 若启用GeoJSON导出
                    contour_path = os.path.join(output_contour_dir, f"{base_name}_contours.geojson")  # 构造GeoJSON文件路径
                    export_contours(  # 调用轮廓导出函数
                        mask=mask,  # 推理生成的掩膜
                        output_path=contour_path,  # 输出文件路径
                        format="geojson",  # 格式指定为geojson
                        min_area=args.min_area,  # 最小面积阈值，用于过滤碎斑
                        crs_wkt=crs_wkt,  # 坐标系的WKT字符串
                        transform_list=transform_list,  # 仿射变换参数列表
                        crs_obj=crs_obj,  # CRS对象
                    )
                    print(f"📐 GeoJSON 已导出: {contour_path}")

                if args.export_shape:  # 若启用Shapefile导出
                    try:
                        shape_path = os.path.join(output_contour_dir, f"{base_name}_contours.shp")  # 构造Shapefile文件路径
                        export_contours(
                            mask=mask,
                            output_path=shape_path,
                            format="shapefile",  # 格式指定为shapefile
                            min_area=args.min_area,
                            crs_wkt=crs_wkt,
                            transform_list=transform_list,
                            crs_obj=crs_obj,
                        )
                        print(f"📐 Shapefile 已导出: {shape_path}")
                    except ImportError as e:  # 若缺少geopandas库
                        print(f"⚠️  导出 Shapefile 失败: {e}")
                        print("   安装方法: pip install geopandas")
            else:
                # 批量推理
                if not os.path.isdir(args.input_dir):  # 检查输入目录是否存在
                    print(f"错误: 输入目录不存在: {args.input_dir}")
                    sys.exit(1)

                # 收集所有影像文件
                from glob import glob  # 导入glob模块，用于匹配文件路径
                exts = ('*.tif', '*.tiff', '*.png', '*.jpg', '*.jpeg')  # 支持的影像文件扩展名
                input_files = []  # 初始化文件列表
                for ext in exts:  # 遍历每种扩展名
                    input_files.extend(glob(os.path.join(args.input_dir, ext)))  # 使用glob匹配文件并添加到列表

                if not input_files:  # 如果未找到任何影像文件
                    print(f"错误: 输入目录中未找到影像文件")
                    sys.exit(1)

                print(f"找到 {len(input_files)} 个影像文件\n")  # 打印找到的文件数量

                success_count = 0  # 成功计数初始化
                fail_count = 0  # 失败计数初始化

                for idx, img_path in enumerate(input_files, start=1):  # 遍历每个影像文件，索引从1开始
                    try:
                        fname = os.path.basename(img_path)  # 获取文件名
                        base_name = os.path.splitext(fname)[0]  # 获取文件主名（不含扩展名）

                        # 决定输出格式
                        out_ext = '.tif' if fname.lower().endswith(('.tif', '.tiff')) else '.png'  # 根据扩展名选择输出格式
                        output_mask_path = os.path.join(output_mask_dir, f"{base_name}_mask{out_ext}")  # 构造输出掩膜路径

                        print(f"[{idx}/{len(input_files)}] 处理: {fname}")  # 打印处理进度

                        # ✅ 接收 4 个返回值
                        mask, crs_wkt, transform_list, crs_obj = predict_single_image(  # 执行单张推理
                            image_path=img_path,
                            model_or_path=args.model,
                            config=config,
                            output_mask_path=output_mask_path,
                            save_geotiff=True
                        )
                        print(f"  ✅ 掩膜已保存: {os.path.basename(output_mask_path)}")
                        print(f"  📊 建筑物像素占比: {(mask > 127).sum() / mask.size * 100:.2f}%")
                        success_count += 1  # 成功计数加一

                        # ✅ 导出轮廓时传递 CRS 参数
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

                        print()  # 输出空行分隔不同的文件

                    except Exception as e:  # 捕获处理单个文件时的异常
                        fail_count += 1  # 失败计数加一
                        print(f"  ❌ 处理失败: {e}")
                        import traceback  # 导入堆栈跟踪模块
                        traceback.print_exc()  # 打印详细的异常信息

                print("\n" + "=" * 60)  # 打印分隔线
                print(f"批量推理完成！")
                print(f"  成功: {success_count}/{len(input_files)}")  # 打印成功数量
                print(f"  失败: {fail_count}/{len(input_files)}")  # 打印失败数量
                print("=" * 60)

        except Exception as e:  # 捕获推理过程中的顶层异常
            print(f"推理过程中发生错误: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    print("\n程序正常结束。")
    sys.exit(0)  # 正常退出，返回码0


if __name__ == "__main__":  # 如果脚本作为主程序运行
    main()  # 调用主函数