**项目 AI 开发上下文（每次对话前请阅读）**

本项目严格遵循以下核心约束，所有代码实现必须与之兼容。

**技术栈锁定**

| **组件**             | **版本**       | **备注**                     |
| ------------------ | ------------ | -------------------------- |
| **Python**         | 3.8.20       | 严格锁定，不接受 3.9+              |
| **PyTorch**        | 1.12.1+cu113 | CUDA 11.3 版本               |
| **torchvision**    | 0.13.1+cu113 | 配套版本                       |
| **SMP**            | 0.3.2        | 最新版 0.4.x 需要 Python ≥ 3.9  |
| **Albumentations** | 1.3.0        | 数据增强                       |
| **Rasterio**       | 1.3.10       | GeoTIFF 读写（推荐 conda-forge） |
| **OpenCV**         | 4.8.1        | 图像处理                       |
| **Matplotlib**     | 3.5.3        | 可视化                        |
| **PyYAML**         | 6.0          | 配置解析                       |
| **TensorBoard**    | 2.10.0       | 日志记录                       |

**硬件约束**

| **约束项**   | **具体要求**                                                |
| --------- | ------------------------------------------------------- |
| **GPU**   | NVIDIA GeForce GTX 1050 Ti (4 GB 显存，Pascal 架构，CUDA 6.1) |
| **峰值显存**  | ≤ 3.0 GB（为办公软件预留约 1.0 GB）                               |
| **训练批大小** | ≤ 4（推荐 2）                                               |
| **输入尺寸**  | 256×256（子图）                                             |
| **推理批大小** | ≤ 8                                                     |
| **办公并发**  | 训练时 GPU 占用率可控，不影响浏览网页/编写 Word                           |

**模块接口摘要**

详见 docs/概要设计说明书.md，核心接口速查：

**config 模块**

load\_config(path: str) -\> Config *\# 加载并校验 YAML 配置*

Config *\# @dataclass(frozen=True) 嵌套结构*

**utils 模块**

setup\_logger(log\_file, level) -\> Logger

check\_gpu\_memory(threshold\_gb: float) -\> float

enforce\_memory\_limit(fraction: float)

sliding\_window\_split(image, window\_size, overlap) -\> (patches,
coords)

gaussian\_blend\_merge(patches, coords, image\_size, overlap) -\>
full\_mask

set\_seed(seed: int)

save\_yaml(data, path)

**data 模块**

class MassachusettsDataset(torch.utils.data.Dataset) *\# \_\_len\_\_,
\_\_getitem\_\_*

create\_datasets(config: Config) -\> (train\_ds, val\_ds, test\_ds)

get\_dataloaders(dataset, batch\_size, shuffle, num\_workers)

**model 模块**

build\_model(config: Config) -\> torch.nn.Module *\# U-Net +
MobileNetV2*

save\_checkpoint(model, optimizer, epoch, loss, path, metadata)

load\_checkpoint(path, model, optimizer) -\> (epoch, loss, metadata)

**train 模块**

run\_training(config: Config) *\# 训练入口*

class Trainer *\# 封装训练状态*

**evaluate 模块**

run\_evaluation(config: Config, model\_path: str) -\> Dict\[str, float\]

*\# 返回：Pixel Accuracy, Precision, Recall, F1, IoU*

**inference 模块**

predict\_single\_image(image\_path, model\_path, config) -\> np.ndarray

predict\_batch\_folder(input\_dir, output\_dir, model\_path, config)

export\_contours(mask, output\_path, format='geojson')

**关键验收标准**

| **验收项**        | **目标值**        | **验证方法**            |
| -------------- | -------------- | ------------------- |
| 训练峰值显存         | ≤ 3.0 GB       | nvidia-smi / nvitop |
| 模型参数量          | ≤ 8,000,000    | torchsummary        |
| 单张子图推理         | ≤ 30 ms        | 100 次平均             |
| 1500×1500 完整推理 | ≤ 15 秒         | 端到端计时               |
| 大图无 OOM        | 通过             | 任意尺寸影像推理            |
| 滑窗拼接           | 无明显接缝          | 视觉检查                |
| OOM 自动恢复       | 批大小减半 + 日志     | 异常注入测试              |
| 办公并发           | 训练时流畅浏览网页/Word | 人工体验                |

**关键配置文件结构（config.yaml）**

data:

raw\_dir: "data/raw"

crop\_size: 256

overlap: 64

pre\_crop: false *\# false=在线切分，true=离线预切分*

train\_ratio: 0.7; val\_ratio: 0.2; test\_ratio: 0.1

train:

batch\_size: 2 *\# ≤4*

epochs: 50

learning\_rate: 1e-4

amp: true *\# 混合精度，必须开启*

grad\_accumulation: 4

inference:

window\_size: 256

overlap: 64

batch\_size: 8

system:

gpu\_memory\_fraction: 0.75 *\# 硬限制为显存的 75%*

**禁止操作（Won't Have）**

  - ❌ 直接加载 1500×1500 大图而不切分

  - ❌ 批大小 ≥ 16

  - ❌ 使用 ResNet50/101 等大型骨干

  - ❌ 实时视频流处理

  - ❌ 多 GPU 训练

**强制要求（Must Have）**

  - ✅ 混合精度训练（AMP）必须开启

  - ✅ 滑窗推理 + 高斯加权融合（重叠 ≥ 64 像素）

  - ✅ 显存硬限制 set\_per\_process\_memory\_fraction(0.75)

  - ✅ 训练时峰值显存 ≤ 3.0 GB

  - ✅ Python 3.8 严格锁定，SMP == 0.3.2
