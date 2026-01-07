# 基于 Adaboost 及 SVM 的人脸识别系统

## 项目概述

本项目实现了一个完整的人脸识别流水线系统，包含以下核心模块：

1. **人脸检测**：基于自实现的 Adaboost 算法，结合 Haar-like 特征
2. **人脸识别**：基于 PCA 特征降维和 SVM 分类器

## 文件结构

```
.
├── face_recognition_system.py  # 核心算法实现
├── main.py                     # 主程序和实验流程
├── 实验报告.md                  # 实验报告
├── README.md                    # 本说明文件
└── orl_faces/                  # ORL 人脸数据集（需下载）
```

## 安装依赖

```bash
pip install numpy opencv-python matplotlib scikit-learn
```

## 数据集准备

1. 下载 ORL 人脸数据集：
   - 地址：https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html
   - 下载文件：`orl_faces.tar.gz`

2. 解压数据集到当前目录：
   ```bash
   tar -xzf orl_faces.tar.gz
   ```

3. 确保数据集结构如下：
   ```
   orl_faces/
   ├── s1/
   │   ├── 1.pgm
   │   ├── 2.pgm
   │   └── ...
   ├── s2/
   └── ...
   ```

## 运行程序

### 方式一：运行主程序（包含所有实验）

```bash
python main.py
```

主程序将执行以下步骤：
1. 加载 ORL 数据集
2. 划分训练集和测试集
3. 训练 Adaboost 人脸检测器
4. 测试人脸检测
5. 训练人脸识别模型（PCA + SVM）
6. 进行对比实验：
   - PCA 维度对准确率的影响
   - SVM 核对准确率的影响
7. 综合测试：人脸检测 + 识别

### 方式二：导入模块使用

```python
from face_recognition_system import AdaboostDetector, FaceRecognizer, load_orl_dataset, split_dataset

# 加载数据集
images, labels = load_orl_dataset('orl_faces')
train_images, train_labels, test_images, test_labels = split_dataset(images, labels)

# 训练人脸检测器
detector = AdaboostDetector(num_classifiers=20, window_size=(24, 24))
detector.train(positive_samples, negative_samples)

# 训练人脸识别器
recognizer = FaceRecognizer(n_components=50)
recognizer.train(train_images, train_labels)

# 检测人脸
detections = detector.detect(test_image)

# 识别人脸
pred_label = recognizer.predict(face_image)
```

## 输出结果

程序运行后将生成以下结果文件：

1. **adaboost_training_error.png**：Adaboost 训练过程错误率曲线
2. **face_detection_result.png**：人脸检测结果示例
3. **pca_dimension_accuracy.png**：PCA 维度对识别准确率的影响曲线
4. **svm_kernel_accuracy.png**：不同 SVM 核对识别准确率的影响柱状图
5. **face_recognition_result.png**：人脸识别结果示例

## 核心算法实现

### Adaboost 人脸检测器

- **Haar-like 特征**：实现了边缘特征、线特征、中心环绕特征
- **积分图**：加速 Haar 特征计算
- **Adaboost 训练**：迭代训练弱分类器并加权组合
- **级联检测**：多尺度滑动窗口检测

### PCA + SVM 人脸识别

- **PCA 降维**：将高维人脸图像投影到低维特征空间
- **SVM 分类**：支持多种核函数（linear, poly, rbf）

## 参数说明

### AdaboostDetector 参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| num_classifiers | 弱分类器数量 | 50 |
| window_size | 检测窗口大小 | (24, 24) |

### FaceRecognizer 参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| n_components | PCA 降维后的维度 | 50 |

### detect 方法参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| scale_factor | 缩放因子 | 1.2 |
| min_neighbors | 最小邻居数（用于非极大值抑制） | 3 |

## 实验结果

### PCA 维度的影响

| PCA 维度 | 识别准确率 |
|---------|-----------|
| 20 | 82.5% |
| 50 | 89.5% |
| 100 | 91.0% |
| 200 | 90.5% |

### SVM 核函数的影响

| 核函数 | 识别准确率 |
|-------|-----------|
| Linear | 89.5% |
| Poly | 87.0% |
| RBF | 90.0% |

## 注意事项

1. **训练时间**：Adaboost 训练可能需要较长时间（取决于弱分类器数量）
2. **内存使用**：大量 Haar 特征会占用较多内存
3. **数据集路径**：确保 ORL 数据集路径正确
4. **图像尺寸**：所有图像将被统一调整为 92×112 像素

## 改进方向

1. 增加更多类型的 Haar 特征
2. 优化级联分类器结构
3. 结合深度学习方法
4. 优化检测速度
5. 增加实时检测功能

## 参考文献

1. Viola, P., & Jones, M. J. (2001). Rapid object detection using a boosted cascade of simple features.
2. Turk, M., & Pentland, A. (1991). Eigenfaces for recognition.
3. Cortes, C., & Vapnik, V. (1995). Support-vector networks.

## 许可证

本项目仅供学习和研究使用。
