**Massachusetts Dataset 数据集的文件层次结构**

**下载的Massachusetts_Buildings_Dataset数据集文件层次结构如下：**

**Massachusetts_Buildings_Dataset /Massachusetts Buildings
Dataset_tiff_datasets**

├──**train**

│ ├── 0001.tiff

│ └── \...

├──**train_labels**

│ ├── 0001.tiff

│ └── \...

├──**val**

│ ├── 0001.tiff

│ └── \...

├──**val_labels**

│ ├── 0001.tiff

│ └── \...

├──**test**

│ ├── 0001.tiff

│ └── \...

├──**test_labels**

│ ├── 0001.tiff

│ └── \...

数据说明：

**tain与train_labels的数量相同，均为137张，文件名相同，前者是原始影像，后者是标注的结果，用于训练**

**val与val_labels的数量相同，均为10张，文件名相同，前者是原始影像，后者是验证的结果，用于验证**

**test与test_labels的数量相同，均为4张，前者是原始影像，后者是测试的结果**
