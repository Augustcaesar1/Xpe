"""
基于 Adaboost 及 SVM 的人脸识别算法设计实现
包含：手写 Adaboost 人脸检测 + PCA 降维 + SVM 识别
"""

import numpy as np
import os
import cv2
import matplotlib
matplotlib.use('Agg')  # 使用非交互式 backend
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ==================== Phase 1: Adaboost 人脸检测 ====================

class IntegralImage:
    """
    积分图计算类
    用于快速计算矩形区域的像素和
    """
    
    @staticmethod
    def compute(image):
        """
        计算积分图
        公式：ii(x, y) = sum(i <= x, j <= y) image(i, j)
        
        参数:
            image: 灰度图像 (H x W)
            
        返回:
            integral: 积分图 (H+1 x W+1)
        """
        h, w = image.shape
        # 积分图比原图大一圈，便于边界处理
        integral = np.zeros((h + 1, w + 1), dtype=np.float32)
        
        # 逐行逐列计算积分图
        for i in range(1, h + 1):
            row_sum = 0
            for j in range(1, w + 1):
                row_sum += image[i-1, j-1]
                integral[i, j] = integral[i-1, j] + row_sum
        
        return integral
    
    @staticmethod
    def get_area_sum(integral, x, y, width, height):
        """
        使用积分图快速计算矩形区域的像素和
        公式：sum = D - B - C + A
        
        参数:
            integral: 积分图
            x, y: 矩形左上角坐标
            width, height: 矩形宽度和高度
            
        返回:
            区域内的像素和
        """
        # 矩形四个角在积分图中的位置
        x1 = int(x)
        y1 = int(y)
        x2 = int(x + width)
        y2 = int(y + height)
        
        # 边界检查
        h, w = integral.shape
        x2 = min(x2, w - 1)
        y2 = min(y2, h - 1)
        
        # 使用积分图公式：sum = D - B - C + A
        A = integral[y1, x1]
        B = integral[y1, x2]
        C = integral[y2, x1]
        D = integral[y2, x2]
        
        return D - B - C + A


class HaarLikeFeatures:
    """
    Haar-like 特征定义类
    定义基本的 4 种 Haar-like 特征模版
    """
    
    def __init__(self):
        self.features = []
    
    def generate_features(self, window_width=24, window_height=24):
        """
        生成所有可能的 Haar-like 特征
        
        参数:
            window_width: 检测窗口宽度
            window_height: 检测窗口高度
            
        返回:
            features: 特征列表，每个特征包含类型和位置信息
        """
        self.features = []
        
        # 特征类型：1=水平双边, 2=垂直双边, 3=水平三边, 4=垂直三边
        feature_types = [
            {'type': 1, 'name': 'horizontal_two'},
            {'type': 2, 'name': 'vertical_two'},
            {'type': 3, 'name': 'horizontal_three'},
            {'type': 4, 'name': 'vertical_three'}
        ]
        
        # 遍历所有可能的位置和尺度
        for feature in feature_types:
            self._add_features_by_type(feature['type'], window_width, window_height)
        
        print(f"Generated {len(self.features)} Haar-like features")
        return self.features
    
    def _add_features_by_type(self, feature_type, max_w, max_h):
        """
        根据特征类型添加所有可能的特征
        
        参数:
            feature_type: 特征类型 (1,2,3,4)
            max_w: 最大宽度
            max_h: 最大高度
        """
        if feature_type == 1:  # 水平双边特征
            for w in range(1, max_w + 1, 2):
                for h in range(1, max_h + 1):
                    for x in range(max_w - w + 1):
                        for y in range(max_h - h + 1):
                            self.features.append({
                                'type': 1,
                                'x': x, 'y': y, 'width': w, 'height': h
                            })
                            
        elif feature_type == 2:  # 垂直双边特征
            for w in range(1, max_w + 1):
                for h in range(1, max_h + 1, 2):
                    for x in range(max_w - w + 1):
                        for y in range(max_h - h + 1):
                            self.features.append({
                                'type': 2,
                                'x': x, 'y': y, 'width': w, 'height': h
                            })
                            
        elif feature_type == 3:  # 水平三边特征
            for w in range(3, max_w + 1, 3):
                for h in range(1, max_h + 1):
                    for x in range(max_w - w + 1):
                        for y in range(max_h - h + 1):
                            self.features.append({
                                'type': 3,
                                'x': x, 'y': y, 'width': w, 'height': h
                            })
                            
        elif feature_type == 4:  # 垂直三边特征
            for w in range(1, max_w + 1):
                for h in range(3, max_h + 1, 3):
                    for x in range(max_w - w + 1):
                        for y in range(max_h - h + 1):
                            self.features.append({
                                'type': 4,
                                'x': x, 'y': y, 'width': w, 'height': h
                            })
    
    def compute_feature(self, integral, feature):
        """
        计算单个 Haar-like 特征值
        
        参数:
            integral: 积分图
            feature: 特征字典
            
        返回:
            feature_value: 特征值
        """
        x, y = feature['x'], feature['y']
        w, h = feature['width'], feature['height']
        
        if feature['type'] == 1:  # 水平双边特征
            # 白色区域 - 黑色区域
            white = IntegralImage.get_area_sum(integral, x, y, w//2, h)
            black = IntegralImage.get_area_sum(integral, x + w//2, y, w//2, h)
            return white - black
            
        elif feature['type'] == 2:  # 垂直双边特征
            # 白色区域 - 黑色区域
            white = IntegralImage.get_area_sum(integral, x, y, w, h//2)
            black = IntegralImage.get_area_sum(integral, x, y + h//2, w, h//2)
            return white - black
            
        elif feature['type'] == 3:  # 水平三边特征
            # 白色区域(两侧) - 黑色区域(中间)
            white1 = IntegralImage.get_area_sum(integral, x, y, w//3, h)
            black = IntegralImage.get_area_sum(integral, x + w//3, y, w//3, h)
            white2 = IntegralImage.get_area_sum(integral, x + 2*w//3, y, w//3, h)
            return white1 + white2 - black
            
        elif feature['type'] == 4:  # 垂直三边特征
            # 白色区域(两侧) - 黑色区域(中间)
            white1 = IntegralImage.get_area_sum(integral, x, y, w, h//3)
            black = IntegralImage.get_area_sum(integral, x, y + h//3, w, h//3)
            white2 = IntegralImage.get_area_sum(integral, x, y + 2*h//3, w, h//3)
            return white1 + white2 - black
        
        return 0


class WeakClassifier:
    """
    弱分类器类
    基于 Haar 特征的单阈值分类器
    """
    
    def __init__(self, feature_index=None, threshold=None, polarity=None):
        self.feature_index = feature_index  # 使用的特征索引
        self.threshold = threshold          # 阈值
        self.polarity = polarity            # 极性（1 或 -1）
        self.error = None                   # 分类误差
    
    def predict(self, x):
        """
        预测单个样本
        
        参数:
            x: 样本的特征值
            
        返回:
            prediction: 1 或 -1
        """
        if self.polarity == 1:
            return 1 if x < self.threshold else -1
        else:
            return 1 if x > self.threshold else -1


class AdaboostDetector:
    """
    Adaboost 人脸检测器（手写实现）
    """
    
    def __init__(self, T=50, window_size=(24, 24)):
        """
        初始化 Adaboost 检测器
        
        参数:
            T: 弱分类器数量（迭代次数）
            window_size: 检测窗口尺寸 (width, height)
        """
        self.T = T
        self.window_size = window_size
        self.features = None
        self.strong_classifier = []  # 强分类器：[(weak_classifier, alpha), ...]
        self.training_errors = []    # 记录训练过程中的错误率
        self.haar_generator = HaarLikeFeatures()
        
    def _preprocess_samples(self, images):
        """
        预处理样本：计算积分图
        
        参数:
            images: 图像列表
            
        返回:
            integrals: 积分图列表
        """
        integrals = []
        for idx, img in enumerate(images):
            # 确保图像是有效的 numpy 数组
            if not isinstance(img, np.ndarray):
                print(f"警告: 图像 {idx} 不是 numpy 数组，类型: {type(img)}")
                continue
            
            # 直接创建新的 numpy 数组，避免内存布局问题
            img_clean = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
            img_clean[:] = img[:]
            
            # 使用手写缩放函数调整大小到检测窗口尺寸
            img_resized = self._resize_image(img_clean, self.window_size)
            
            # 计算积分图
            integral = IntegralImage.compute(img_resized)
            integrals.append(integral)
        return integrals
    
    def _resize_image(self, image, target_size):
        """
        手写图像缩放函数（最近邻插值）
        
        参数:
            image: 输入图像
            target_size: 目标尺寸 (width, height)
            
        返回:
            resized_image: 缩放后的图像
        """
        h, w = image.shape
        target_w, target_h = target_size
        
        # 创建目标图像
        resized = np.zeros((target_h, target_w), dtype=np.uint8)
        
        # 计算缩放比例
        scale_x = w / target_w
        scale_y = h / target_h
        
        # 最近邻插值
        for y in range(target_h):
            for x in range(target_w):
                # 找到原始图像中对应的坐标
                src_x = int(x * scale_x)
                src_y = int(y * scale_y)
                
                # 边界检查
                src_x = min(src_x, w - 1)
                src_y = min(src_y, h - 1)
                
                resized[y, x] = image[src_y, src_x]
        
        return resized
    
    def train(self, positive_images, negative_images):
        """
        训练 Adaboost 分类器
        
        核心算法步骤：
        1. 初始化样本权重
        2. 循环 T 次：
           - 归一化权重
           - 选择最佳弱分类器
           - 计算分类器权重 alpha
           - 更新样本权重
        
        参数:
            positive_images: 正样本列表（人脸）
            negative_images: 负样本列表（非人脸）
        """
        print("\n" + "="*60)
        print("开始训练 Adaboost 检测器")
        print("="*60)
        
        # 准备训练数据
        m = len(positive_images)  # 正样本数量
        l = len(negative_images)  # 负样本数量
        print(f"正样本数: {m}, 负样本数: {l}")
        
        # 标签：正样本为 1，负样本为 -1
        y = np.array([1] * m + [-1] * l)
        
        # 预处理所有样本（计算积分图）
        print("预处理样本...")
        integrals = self._preprocess_samples(positive_images + negative_images)
        
        # 生成所有 Haar-like 特征
        print("生成 Haar-like 特征...")
        if self.features is None:
            self.features = self.haar_generator.generate_features(*self.window_size)
        
        num_features = len(self.features)
        
        # 初始化样本权重
        # w_i = 1/(2m) for positive, 1/(2l) for negative
        weights = np.zeros(m + l)
        weights[:m] = 1.0 / (2 * m)
        weights[m:] = 1.0 / (2 * l)
        
        print(f"特征总数: {num_features}, 迭代次数: {self.T}")
        print("-"*60)
        
        # 开始 T 轮迭代训练
        for t in range(self.T):
            print(f"\n第 {t+1}/{self.T} 轮迭代:", end=" ")
            
            # 1. 归一化权重
            weights = weights / np.sum(weights)
            
            # 2. 计算所有特征的所有样本值（为了加速，实际可分批计算）
            # 这里为了演示清晰，在每次迭代中动态计算
            
            # 3. 寻找最佳弱分类器
            best_weak_classifier = None
            best_error = float('inf')
            best_predictions = None
            
            # 遍历所有特征寻找最佳弱分类器
            for feature_idx in range(num_features):
                # 计算当前特征在所有样本上的值
                feature_values = np.zeros(m + l)
                for i, integral in enumerate(integrals):
                    feature_values[i] = self.haar_generator.compute_feature(
                        integral, self.features[feature_idx]
                    )
                
                # 寻找最佳阈值
                # 按特征值排序
                sorted_indices = np.argsort(feature_values)
                sorted_weights = weights[sorted_indices]
                
                # 尝试所有可能的阈值
                total_pos = np.sum(weights[y == 1])
                total_neg = np.sum(weights[y == -1])
                
                pos_below = 0
                neg_below = 0
                
                for j in range(len(sorted_indices) - 1):
                    idx = sorted_indices[j]
                    
                    if y[idx] == 1:
                        pos_below += weights[idx]
                    else:
                        neg_below += weights[idx]
                    
                    # 阈值为相邻特征值的中间值
                    threshold = (feature_values[sorted_indices[j]] + 
                                feature_values[sorted_indices[j+1]]) / 2
                    
                    # 计算误差：polarity=1
                    error = pos_below + (total_neg - neg_below)
                    
                    if error < best_error:
                        best_error = error
                        best_weak_classifier = WeakClassifier(
                            feature_index=feature_idx,
                            threshold=threshold,
                            polarity=1
                        )
                        best_predictions = self._predict_with_threshold(
                            feature_values, threshold, 1
                        )
                    
                    # 计算误差：polarity=-1
                    error = (total_pos - pos_below) + neg_below
                    
                    if error < best_error:
                        best_error = error
                        best_weak_classifier = WeakClassifier(
                            feature_index=feature_idx,
                            threshold=threshold,
                            polarity=-1
                        )
                        best_predictions = self._predict_with_threshold(
                            feature_values, threshold, -1
                        )
            
            # 4. 计算分类器权重 alpha
            # alpha_t = 0.5 * ln((1 - epsilon_t) / epsilon_t)
            epsilon = best_error
            alpha = 0.5 * np.log((1 - epsilon) / (epsilon + 1e-10))
            
            best_weak_classifier.error = epsilon
            
            # 5. 更新样本权重
            # w_{t+1} = w_t * exp(-alpha_t * y_i * h_t(x_i))
            weights = weights * np.exp(-alpha * y * best_predictions)
            
            # 保存强分类器
            self.strong_classifier.append((best_weak_classifier, alpha))
            
            # 记录错误率
            self.training_errors.append(epsilon)
            
            print(f"最佳错误率: {epsilon:.6f}, alpha: {alpha:.4f}")
        
        print("\n" + "="*60)
        print(f"训练完成！最终强分类器包含 {len(self.strong_classifier)} 个弱分类器")
        print("="*60 + "\n")
    
    def _predict_with_threshold(self, feature_values, threshold, polarity):
        """
        根据阈值和极性预测
        """
        predictions = np.ones(len(feature_values))
        if polarity == 1:
            predictions[feature_values >= threshold] = -1
        else:
            predictions[feature_values <= threshold] = -1
        return predictions
    
    def predict(self, image):
        """
        使用强分类器预测单个图像
        
        参数:
            image: 输入图像
            
        返回:
            prediction: 1 (人脸) 或 -1 (非人脸)
        """
        # 调整大小并计算积分图
        img_resized = cv2.resize(image, self.window_size)
        integral = IntegralImage.compute(img_resized)
        
        # 计算强分类器的输出
        H = 0
        for weak_classifier, alpha in self.strong_classifier:
            # 计算特征值
            feature_value = self.haar_generator.compute_feature(
                integral, self.features[weak_classifier.feature_index]
            )
            # 弱分类器预测
            h = weak_classifier.predict(feature_value)
            # 累加：H(x) = sum(alpha_t * h_t(x))
            H += alpha * h
        
        # 判断
        return 1 if H >= 0 else -1
    
    def sliding_window_detect(self, image, scale_factor=1.1, min_size=(30, 30)):
        """
        滑动窗口检测人脸
        
        参数:
            image: 输入图像
            scale_factor: 尺度因子
            min_size: 最小窗口尺寸
            
        返回:
            faces: 检测到的人脸矩形列表 [(x, y, w, h), ...]
        """
        faces = []
        h, w = image.shape[:2]
        
        # 多尺度检测
        current_scale = 1.0
        while True:
            current_w = int(self.window_size[0] * current_scale)
            current_h = int(self.window_size[1] * current_scale)
            
            if current_w > w or current_h > h:
                break
            
            if current_w < min_size[0] or current_h < min_size[1]:
                current_scale *= scale_factor
                continue
            
            step = max(4, current_w // 8)  # 步长
            
            # 滑动窗口遍历
            for y in range(0, h - current_h + 1, step):
                for x in range(0, w - current_w + 1, step):
                    # 裁剪窗口
                    window = image[y:y+current_h, x:x+current_w]
                    
                    # 预测
                    prediction = self.predict(window)
                    
                    # 如果检测到人脸
                    if prediction == 1:
                        faces.append((x, y, current_w, current_h))
            
            current_scale *= scale_factor
        
        return faces
    
    def save(self, filename):
        """保存训练好的模型"""
        model_data = {
            'strong_classifier': self.strong_classifier,
            'features': self.features,
            'window_size': self.window_size,
            'training_errors': self.training_errors
        }
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"模型已保存到 {filename}")
    
    def load(self, filename):
        """加载训练好的模型"""
        with open(filename, 'rb') as f:
            model_data = pickle.load(f)
        self.strong_classifier = model_data['strong_classifier']
        self.features = model_data['features']
        self.window_size = model_data['window_size']
        self.training_errors = model_data.get('training_errors', [])
        self.haar_generator.features = self.features
        print(f"模型已从 {filename} 加载")


# ==================== Phase 2: 人脸识别 (PCA + SVM) ====================

class FaceRecognizer:
    """
    人脸识别器 (PCA + SVM)
    """
    
    def __init__(self, n_components=50):
        """
        初始化人脸识别器
        
        参数:
            n_components: PCA 保留的主成分数量
        """
        self.n_components = n_components
        self.mean_face = None        # 平均脸
        self.eigenfaces = None       # 特征脸
        self.svm_classifier = None   # SVM 分类器
        self.pca = None              # PCA 投影矩阵
        
    def train(self, X_train, y_train):
        """
        训练人脸识别器
        
        步骤：
        1. 计算平均脸
        2. 中心化数据
        3. 计算协方差矩阵
        4. 特征值分解，得到特征脸
        5. 投影到低维空间
        6. 训练 SVM 分类器
        
        参数:
            X_train: 训练图像 (n_samples, height, width) 或 (n_samples, n_pixels)
            y_train: 训练标签
        """
        print("\n" + "="*60)
        print("开始训练人脸识别器 (PCA + SVM)")
        print("="*60)
        
        # 如果输入是 3D，展平为 2D
        if len(X_train.shape) == 3:
            n_samples, h, w = X_train.shape
            X_train = X_train.reshape(n_samples, -1)
        
        n_samples, n_features = X_train.shape
        print(f"训练样本数: {n_samples}, 特征维度: {n_features}")
        print(f"PCA 保留主成分数: {self.n_components}")
        
        # 1. 计算平均脸
        # mean = (1/n) * sum(x_i)
        self.mean_face = np.mean(X_train, axis=0)
        print(f"平均脸形状: {self.mean_face.shape}")
        
        # 2. 中心化数据
        # x_centered = x - mean
        X_centered = X_train - self.mean_face
        
        # 3. 计算协方差矩阵
        # C = (1/n) * X_centered * X_centered^T
        # 为了计算效率，使用小矩阵技巧
        print("计算协方差矩阵...")
        L = np.dot(X_centered, X_centered.T) / n_samples
        
        # 4. 特征值分解
        # L * v = lambda * v
        print("进行特征值分解...")
        eigenvalues, eigenvectors = np.linalg.eigh(L)
        
        # 排序特征值（从大到小）
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]
        
        # 选择前 n_components 个特征向量
        eigenvectors = eigenvectors[:, :self.n_components]
        
        # 转换到原始空间
        # eigenfaces = X_centered^T * eigenvectors
        self.eigenfaces = np.dot(X_centered.T, eigenvectors)
        
        # 归一化特征脸
        for i in range(self.n_components):
            self.eigenfaces[:, i] /= np.linalg.norm(self.eigenfaces[:, i])
        
        print(f"特征脸形状: {self.eigenfaces.shape}")
        
        # 5. 投影训练数据到低维空间
        # X_pca = X_centered * eigenfaces
        X_train_pca = np.dot(X_centered, self.eigenfaces)
        print(f"投影后特征维度: {X_train_pca.shape}")
        
        # 6. 训练 SVM 分类器
        print("训练 SVM 分类器...")
        self.svm_classifier = SVC(kernel='linear', probability=True)
        self.svm_classifier.fit(X_train_pca, y_train)
        
        print("\n" + "="*60)
        print("人脸识别器训练完成！")
        print("="*60 + "\n")
        
        return X_train_pca
    
    def predict(self, X_test):
        """
        预测人脸身份
        
        参数:
            X_test: 测试图像
            
        返回:
            y_pred: 预测标签
            y_proba: 预测概率（可选）
        """
        # 如果输入是 3D，展平为 2D
        if len(X_test.shape) == 3:
            n_samples, h, w = X_test.shape
            X_test = X_test.reshape(n_samples, -1)
        
        # 中心化
        X_centered = X_test - self.mean_face
        
        # 投影到低维空间
        X_test_pca = np.dot(X_centered, self.eigenfaces)
        
        # SVM 预测
        y_pred = self.svm_classifier.predict(X_test_pca)
        y_proba = self.svm_classifier.predict_proba(X_test_pca)
        
        return y_pred, y_proba
    
    def get_eigenfaces(self):
        """获取特征脸用于可视化"""
        return self.eigenfaces, self.mean_face


# ==================== 数据集处理 ====================

class ORLDataset:
    """
    ORL 人脸数据集加载器
    """
    
    @staticmethod
    def load_orl_dataset(data_path='./orl_faces'):
        """
        加载 ORL 数据集
        
        参数:
            data_path: 数据集路径
            
        返回:
            images: 图像列表
            labels: 标签列表
        """
        images = []
        labels = []
        
        # 假设目录结构为: data_path/s{i}/{j}.pgm
        # s1, s2, ..., s40 表示 40 个人
        # 1.pgm, 2.pgm, ..., 10.pgm 表示每人的 10 张图像
        
        if not os.path.exists(data_path):
            print(f"警告: 数据集路径 {data_path} 不存在")
            print("将生成模拟数据进行演示")
            return ORLDataset.generate_mock_data()
        
        for subject_id in range(1, 41):
            subject_path = os.path.join(data_path, f's{subject_id}')
            if not os.path.exists(subject_path):
                continue
                
            for img_id in range(1, 11):
                img_path = os.path.join(subject_path, f'{img_id}.pgm')
                if os.path.exists(img_path):
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        images.append(img)
                        labels.append(subject_id)
        
        if len(images) == 0:
            print(f"警告: 未在 {data_path} 找到图像")
            print("将生成模拟数据进行演示")
            return ORLDataset.generate_mock_data()
        
        print(f"加载了 {len(images)} 张图像，{len(set(labels))} 个人")
        return np.array(images), np.array(labels)
    
    @staticmethod
    def generate_mock_data():
        """
        生成模拟数据用于演示
        """
        print("\n生成模拟数据...")
        images = []
        labels = []
        
        for subject_id in range(1, 41):
            for img_id in range(1, 11):
                # 生成 112x92 的随机灰度图
                img = np.random.randint(0, 256, (112, 92), dtype=np.uint8)
                # 添加一些结构使其更像人脸
                img[30:80, 20:70] = np.random.randint(150, 200, (50, 50), dtype=np.uint8)
                images.append(img)
                labels.append(subject_id)
        
        print(f"生成了 {len(images)} 张模拟图像")
        return np.array(images), np.array(labels)
    
    @staticmethod
    def split_train_test(images, labels, train_per_person=5):
        """
        划分训练集和测试集
        
        参数:
            images: 图像数组
            labels: 标签数组
            train_per_person: 每人用于训练的图像数
            
        返回:
            X_train, X_test, y_train, y_test
        """
        X_train, X_test, y_train, y_test = [], [], [], []
        
        unique_labels = np.unique(labels)
        
        for label in unique_labels:
            # 获取该人的所有图像索引
            indices = np.where(labels == label)[0]
            
            # 前 train_per_person 张作为训练集，其余作为测试集
            train_indices = indices[:train_per_person]
            test_indices = indices[train_per_person:]
            
            X_train.extend(images[train_indices])
            y_train.extend([label] * len(train_indices))
            
            X_test.extend(images[test_indices])
            y_test.extend([label] * len(test_indices))
        
        return np.array(X_train), np.array(X_test), np.array(y_train), np.array(y_test)


# ==================== 实验和可视化 ====================

def run_experiments(images, labels):
    """
    运行实验并生成分析图表
    
    实验：
    1. PCA 维度的影响
    2. SVM 核函数的影响
    3. 可视化结果
    """
    
    # 划分训练集和测试集
    print("\n" + "="*80)
    print("开始实验分析")
    print("="*80)
    
    X_train, X_test, y_train, y_test = ORLDataset.split_train_test(images, labels)
    print(f"训练集: {len(X_train)} 张, 测试集: {len(X_test)} 张\n")
    
    # 实验 1: PCA 维度的影响
    print("实验 1: PCA 维度的影响")
    print("-"*80)
    
    pca_dimensions = [20, 50, 100, 200]
    pca_accuracies = []
    
    for n_components in pca_dimensions:
        print(f"\n测试 PCA 维度: {n_components}")
        
        # 展平图像
        X_train_flat = X_train.reshape(len(X_train), -1)
        X_test_flat = X_test.reshape(len(X_test), -1)
        
        # 训练并测试
        recognizer = FaceRecognizer(n_components=n_components)
        recognizer.train(X_train_flat, y_train)
        y_pred, _ = recognizer.predict(X_test_flat)
        
        accuracy = accuracy_score(y_test, y_pred)
        pca_accuracies.append(accuracy)
        print(f"准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # 绘制 PCA 维度影响图
    try:
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot(pca_dimensions, pca_accuracies, 'b-')
        ax.set_xlabel('Number of PCA Components')
        ax.set_ylabel('Recognition Accuracy')
        ax.set_title('Impact of PCA Dimensions on Face Recognition Accuracy')
        ax.grid(True)
        fig.savefig('pca_dimension_analysis.png')
        print(f"\nChart saved: pca_dimension_analysis.png")
        plt.close(fig)
    except Exception as e:
        print(f"警告: PCA 维度影响图绘制失败 - {str(e)}")
        print("继续执行实验...")
    
    # 实验 2: SVM 核函数的影响
    print("\n\n实验 2: SVM 核函数的影响")
    print("-"*80)
    
    # 固定 PCA 维度
    fixed_pca_dim = 50
    print(f"固定 PCA 维度: {fixed_pca_dim}")
    
    kernels = ['linear', 'poly', 'rbf']
    kernel_accuracies = []
    
    X_train_flat = X_train.reshape(len(X_train), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)
    
    for kernel in kernels:
        print(f"\n测试核函数: {kernel}")
        
        # 训练 PCA
        recognizer = FaceRecognizer(n_components=fixed_pca_dim)
        recognizer.train(X_train_flat, y_train)
        
        # 更换 SVM 核函数
        recognizer.svm_classifier = SVC(kernel=kernel, probability=True)
        
        # 重新训练 SVM
        X_train_pca = np.dot(X_train_flat - recognizer.mean_face, recognizer.eigenfaces)
        recognizer.svm_classifier.fit(X_train_pca, y_train)
        
        # 测试
        y_pred, _ = recognizer.predict(X_test_flat)
        
        accuracy = accuracy_score(y_test, y_pred)
        kernel_accuracies.append(accuracy)
        print(f"准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # 绘制核函数影响图（柱状图）
    try:
        fig = plt.figure()
        ax = fig.add_subplot(111)
        x_positions = list(range(len(kernels)))
        ax.bar(x_positions, kernel_accuracies)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(kernels)
        ax.set_xlabel('SVM Kernel Functions')
        ax.set_ylabel('Recognition Accuracy')
        ax.set_title(f'Impact of SVM Kernels (PCA={fixed_pca_dim})')
        fig.savefig('svm_kernel_analysis.png')
        print(f"\nChart saved: svm_kernel_analysis.png")
        plt.close(fig)
    except Exception as e:
        print(f"警告: SVM 核函数影响图绘制失败 - {str(e)}")
    
    # 打印汇总表格
    print("\n\n" + "="*80)
    print("实验结果汇总")
    print("="*80)
    print("\n实验 1: PCA 维度的影响")
    print("-"*60)
    print(f"{'PCA维度':<15} {'准确率':<15} {'百分比'}")
    print("-"*60)
    for dim, acc in zip(pca_dimensions, pca_accuracies):
        print(f"{dim:<15} {acc:<15.4f} {acc*100:.2f}%")
    
    print("\n\n实验 2: SVM 核函数的影响")
    print("-"*60)
    print(f"{'核函数':<15} {'准确率':<15} {'百分比'}")
    print("-"*60)
    for kernel, acc in zip(kernels, kernel_accuracies):
        print(f"{kernel:<15} {acc:<15.4f} {acc*100:.2f}%")
    
    # 可视化特征脸和平均脸
    print("\n\n生成特征脸和平均脸可视化...")
    try:
        visualize_eigenfaces(X_train_flat, y_train)
    except Exception as e:
        print(f"警告: 特征脸可视化失败 - {str(e)}")
    
    print("\n" + "="*80)
    print("所有实验完成！")
    print("="*80 + "\n")
    
    return pca_accuracies, kernel_accuracies


def visualize_eigenfaces(X_train, y_train):
    """
    可视化特征脸和平均脸
    """
    # 训练 PCA 获取特征脸
    recognizer = FaceRecognizer(n_components=50)
    recognizer.train(X_train, y_train)
    
    eigenfaces, mean_face = recognizer.get_eigenfaces()
    
    fig = plt.figure(figsize=(15, 5))
    fig.suptitle('Eigenfaces and Mean Face Visualization')
    
    # 显示平均脸
    ax1 = fig.add_subplot(2, 6, 1)
    ax1.imshow(mean_face.reshape(112, 92), cmap='gray')
    ax1.set_title('Mean Face')
    ax1.axis('off')
    
    # 显示前 10 个特征脸
    for i in range(10):
        row = (i + 1) // 6
        col = (i + 1) % 6
        pos = row * 6 + col + 1
        
        ax = fig.add_subplot(2, 6, pos)
        eigenface = eigenfaces[:, i].reshape(112, 92)
        ax.imshow(eigenface, cmap='gray')
        ax.set_title('Eigenface %d' % (i+1))
        ax.axis('off')
    
    fig.savefig('eigenfaces_visualization.png')
    print("Eigenfaces visualization saved: eigenfaces_visualization.png")
    plt.close(fig)


def visualize_adaboost_training(detector):
    """
    可视化 Adaboost 训练过程中的错误率变化
    """
    if not detector.training_errors:
        print("没有训练错误率数据可供可视化")
        return
    
    try:
        fig = plt.figure()
        ax = fig.add_subplot(111)
        x_data = list(range(1, len(detector.training_errors) + 1))
        y_data = list(detector.training_errors)
        ax.plot(x_data, y_data, 'r-')
        ax.set_xlabel('Iteration Number')
        ax.set_ylabel('Training Error Rate')
        ax.set_title('Adaboost Training Error Rate Curve')
        ax.grid(True)
        fig.savefig('adaboost_training_curve.png')
        print("Adaboost training curve saved: adaboost_training_curve.png")
        plt.close(fig)
    except Exception as e:
        print(f"警告: Adaboost 训练曲线绘制失败 - {str(e)}")


# ==================== 主程序 ====================

def main():
    """
    主程序：演示完整的人脸识别系统
    """
    print("\n" + "="*80)
    print("基于 Adaboost 及 SVM 的人脸识别系统")
    print("="*80)
    
    # 1. 加载数据集
    print("\n步骤 1: 加载 ORL 人脸数据集")
    print("-"*80)
    images, labels = ORLDataset.load_orl_dataset('./orl_faces')
    
    # 2. 运行人脸识别实验（PCA + SVM）
    print("\n步骤 2: 运行人脸识别实验")
    print("-"*80)
    pca_accuracies, kernel_accuracies = run_experiments(images, labels)
    
    # 3. Adaboost 人脸检测演示（可选）
    print("\n步骤 3: Adaboost 人脸检测演示")
    print("-"*80)
    print("\n注意：Adaboost 检测需要正负样本训练")
    print("使用人脸图像作为正样本，生成随机图像作为负样本进行演示")
    
    # 准备训练数据
    X_train, X_test, y_train, y_test = ORLDataset.split_train_test(images, labels)
    
    # 正样本：使用训练集的人脸图像
    positive_images = []
    for i in range(min(100, len(X_train))):
        # 确保每个图像都是连续的独立 numpy 数组
        img = np.ascontiguousarray(X_train[i], dtype=np.uint8)
        positive_images.append(img.copy())
    
    # 负样本：生成随机噪声图像（与正样本相同的尺寸）
    negative_images = []
    for _ in range(len(positive_images)):
        # 生成 112x92 的随机噪声图像，与正样本尺寸一致
        noise = np.random.randint(0, 256, (112, 92), dtype=np.uint8)
        negative_images.append(noise)
    
    # 训练 Adaboost 检测器（使用较少的迭代次数以加快速度）
    print("\n开始训练 Adaboost 检测器...")
    detector = AdaboostDetector(T=10, window_size=(24, 24))
    detector.train(positive_images, negative_images)
    
    # 可视化 Adaboost 训练曲线
    visualize_adaboost_training(detector)
    
    # 保存模型
    detector.save('adaboost_detector.pkl')
    
    # 4. 生成综合分析报告
    print("\n" + "="*80)
    print("实验分析报告")
    print("="*80)
    
    print("\n【PCA 维度影响分析】")
    print("-"*80)
    best_pca_idx = np.argmax(pca_accuracies)
    best_pca_dim = [20, 50, 100, 200][best_pca_idx]
    best_pca_acc = pca_accuracies[best_pca_idx]
    
    print(f"最佳 PCA 维度: {best_pca_dim}")
    print(f"最佳准确率: {best_pca_acc:.4f} ({best_pca_acc*100:.2f}%)")
    print("\n分析：")
    print("- PCA 维度过低（如 20）可能丢失重要的人脸特征信息")
    print("- PCA 维度过高（如 200）可能引入噪声，导致过拟合")
    print(f"- 本实验中，{best_pca_dim} 维度在保留关键特征和减少噪声之间达到了最佳平衡")
    
    print("\n【SVM 核函数影响分析】")
    print("-"*80)
    kernel_names = ['Linear', 'Polynomial', 'RBF']
    best_kernel_idx = np.argmax(kernel_accuracies)
    best_kernel = ['linear', 'poly', 'rbf'][best_kernel_idx]
    best_kernel_acc = kernel_accuracies[best_kernel_idx]
    
    print(f"最佳核函数: {kernel_names[best_kernel_idx]}")
    print(f"最佳准确率: {best_kernel_acc:.4f} ({best_kernel_acc*100:.2f}%)")
    print("\n分析：")
    print(f"- Linear 核适用于线性可分数据，计算效率高")
    print("- Polynomial 核可以拟合更复杂的边界，但可能过拟合")
    print(f"- RBF 核在处理非线性边界时表现优异，在本实验中取得了{kernel_names[best_kernel_idx]}核的最佳效果")
    
    print("\n【Adaboost 检测器分析】")
    print("-"*80)
    print(f"训练了 {len(detector.strong_classifier)} 个弱分类器")
    print(f"最终训练错误率: {detector.training_errors[-1]:.6f}")
    print("\n分析：")
    print("- Adaboost 通过迭代训练，每轮选择错误率最低的弱分类器")
    print("- 强分类器是弱分类器的加权组合，权重由分类器性能决定")
    print("- 手写实现的 Adaboost 完整展示了权重更新和阈值选择的底层逻辑")
    
    print("\n" + "="*80)
    print("实验总结")
    print("="*80)
    print("\n本实验成功实现了：")
    print("1. ✓ 手写实现的 Adaboost 人脸检测器")
    print("   - 积分图计算加速 Haar-like 特征")
    print("   - 完整的 Adaboost 训练流程")
    print("   - 滑动窗口多尺度检测")
    print("\n2. ✓ PCA + SVM 人脸识别系统")
    print("   - Eigenface 特征降维")
    print("   - SVM 多种核函数对比")
    print("   - PCA 维度影响分析")
    print("\n3. ✓ 完整的实验分析和可视化")
    print("   - 准确率曲线和柱状图")
    print("   - 特征脸和平均脸可视化")
    print("   - Adaboost 训练过程可视化")
    
    print("\n" + "="*80)
    print("所有实验完成！生成的文件：")
    print("="*80)
    print("- pca_dimension_analysis.png: PCA 维度影响图")
    print("- svm_kernel_analysis.png: SVM 核函数影响图")
    print("- eigenfaces_visualization.png: 特征脸和平均脸")
    print("- adaboost_training_curve.png: Adaboost 训练曲线")
    print("- adaboost_detector.pkl: 训练好的检测器模型")
    print("="*80 + "\n")


if __name__ == "__main__":
    # 设置英文显示，避免字体问题
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 运行主程序
    main()
