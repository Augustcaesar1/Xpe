# 基于 Adaboost 及 SVM 的人脸识别算法设计实现

## 项目概述

本项目完整实现了基于 Adaboost 人脸检测和 PCA+SVM 人脸识别的完整流水线。核心特点是 Adaboost 和 Haar-like 特征部分完全手写实现，展示了底层算法逻辑。

## 核心功能

### 1. Adaboost 人脸检测（手写实现）
- **积分图计算**：快速计算矩形区域像素和，加速 Haar-like 特征计算
- **Haar-like 特征**：实现 4 种基本特征模版（水平双边、垂直双边、水平三边、垂直三边）
- **Adaboost 训练**：完整实现权重初始化、归一化、弱分类器选择、alpha 计算、权重更新
- **滑动窗口检测**：多尺度滑动窗口检测人脸

### 2. 人脸识别（PCA + SVM）
- **PCA 降维**：Eigenface 算法，计算平均脸、协方差矩阵、特征值分解
- **SVM 分类**：支持 Linear、Polynomial、RBF 三种核函数

### 3. 实验分析
- PCA 维度影响分析（20, 50, 100, 200 维）
- SVM 核函数影响对比
- 特征脸和平均脸可视化
- Adaboost 训练错误率曲线

## 文件结构

```
.
├── face_recognition_system.py  # 主程序（包含所有算法实现）
├── README.md                   # 本文件
├── requirements.txt            # 依赖项
└── orl_faces/                  # ORL 数据集目录（可选）
    ├── s1/
    │   ├── 1.pgm
    │   ├── 2.pgm
    │   └── ...
    ├── s2/
    └── ...
```

## 环境要求

### Python 版本
Python 3.7+

### 依赖项
```bash
numpy
opencv-python
matplotlib
scikit-learn
tqdm
```

## 安装步骤

1. 克隆或下载本项目
2. 安装依赖项：
```bash
pip install -r requirements.txt
```

3. 准备数据集（可选）：
   - 下载 ORL 人脸数据集
   - 将数据集放在 `orl_faces/` 目录下
   - 目录结构应为：`orl_faces/s{i}/{j}.pgm`，其中 i=1..40（人），j=1..10（图像）
   - 如果没有数据集，程序会自动生成模拟数据进行演示

## 使用方法

### 快速开始

直接运行主程序：

```bash
python face_recognition_system.py
```

程序将自动完成以下步骤：
1. 加载 ORL 数据集（或生成模拟数据）
2. 运行 PCA+SVM 人脸识别实验
3. 训练 Adaboost 检测器
4. 生成分析图表和报告

### 模块化使用

#### 1. 数据加载

```python
from face_recognition_system import ORLDataset

# 加载数据集
images, labels = ORLDataset.load_orl_dataset('./orl_faces')

# 划分训练集和测试集
X_train, X_test, y_train, y_test = ORLDataset.split_train_test(images, labels)
```

#### 2. 人脸识别（PCA + SVM）

```python
from face_recognition_system import FaceRecognizer

# 展平图像
X_train_flat = X_train.reshape(len(X_train), -1)
X_test_flat = X_test.reshape(len(X_test), -1)

# 创建识别器并训练
recognizer = FaceRecognizer(n_components=50)
recognizer.train(X_train_flat, y_train)

# 预测
y_pred, y_proba = recognizer.predict(X_test_flat)

# 获取特征脸
eigenfaces, mean_face = recognizer.get_eigenfaces()
```

#### 3. Adaboost 人脸检测

```python
from face_recognition_system import AdaboostDetector
import numpy as np

# 准备训练数据
positive_images = X_train[:100]  # 人脸图像
negative_images = [np.random.randint(0, 256, (24, 24), dtype=np.uint8) for _ in range(100)]

# 训练检测器
detector = AdaboostDetector(T=50, window_size=(24, 24))
detector.train(positive_images, negative_images)

# 保存模型
detector.save('adaboost_detector.pkl')

# 加载模型
detector.load('adaboost_detector.pkl')

# 检测人脸
test_image = X_test[0]
faces = detector.sliding_window_detect(test_image)
print(f"检测到 {len(faces)} 个人脸区域")
```

## 输出文件

运行程序后，会生成以下文件：

1. **pca_dimension_analysis.png** - PCA 维度对识别准确率的影响曲线
2. **svm_kernel_analysis.png** - SVM 核函数对识别准确率的影响柱状图
3. **eigenfaces_visualization.png** - 特征脸和平均脸的可视化
4. **adaboost_training_curve.png** - Adaboost 训练过程中的错误率变化曲线
5. **adaboost_detector.pkl** - 训练好的 Adaboost 检测器模型

## 核心算法说明

### Adaboost 训练流程

1. **初始化权重**：
   - 正样本权重：`w_i = 1/(2m)`
   - 负样本权重：`w_i = 1/(2l)`

2. **迭代训练 T 次**：
   - 归一化权重：`w_t = w_t / sum(w_t)`
   - 寻找最佳弱分类器（最小化加权误差 ε_t）
   - 计算分类器权重：`α_t = 0.5 * ln((1-ε_t)/ε_t)`
   - 更新样本权重：`w_{t+1} = w_t * exp(-α_t * y_i * h_t(x_i))`

3. **强分类器**：
   - `H(x) = sign(Σ α_t * h_t(x))`

### PCA 降维流程

1. 计算平均脸：`mean = (1/n) * Σ x_i`
2. 中心化数据：`x_centered = x - mean`
3. 计算协方差矩阵：`C = (1/n) * X_centered * X_centered^T`
4. 特征值分解：`C * v = λ * v`
5. 选择前 K 个特征向量作为特征脸
6. 投影到低维空间：`X_pca = X_centered * eigenfaces`

## 实验结果分析

### PCA 维度影响

- **低维度（20）**：可能丢失重要的人脸特征信息
- **中维度（50-100）**：在保留关键特征和减少噪声之间达到平衡
- **高维度（200）**：可能引入噪声，导致过拟合

### SVM 核函数影响

- **Linear**：适用于线性可分数据，计算效率高
- **Polynomial**：可以拟合更复杂的边界，但可能过拟合
- **RBF**：在处理非线性边界时表现优异，通常能取得最佳效果

## 注意事项

1. **数据集**：如果没有 ORL 数据集，程序会使用模拟数据演示，但识别准确率会很低
2. **训练时间**：Adaboost 训练可能较慢，建议使用较小的 T 值（如 10-20）进行演示
3. **内存使用**：Haar-like 特征数量较多（24x24 窗口约 10 万个特征），注意内存使用
4. **中文显示**：可视化图表使用中文标签，如果在某些系统上显示异常，可修改字体设置

## 扩展建议

1. **优化 Adaboost 训练**：
   - 使用特征预计算缓存
   - 实现级联分类器（Cascade Classifier）
   - 添加非极大值抑制（NMS）

2. **提升识别准确率**：
   - 尝试不同的 PCA 维度
   - 使用 SVM 的网格搜索调参
   - 尝试其他核函数（如 sigmoid）
   - 考虑使用深度学习方法（如 CNN）

3. **数据增强**：
   - 添加图像旋转、缩放、翻转
   - 增加光照变化
   - 添加噪声

## 参考文献

1. Viola, P., & Jones, M. (2001). Rapid object detection using a boosted cascade of simple features. CVPR.
2. Turk, M., & Pentland, A. (1991). Eigenfaces for recognition. Journal of cognitive neuroscience.
3. Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine learning.

## 许可证

本项目仅用于学习和研究目的。

## 作者

基于实验指导书要求实现
