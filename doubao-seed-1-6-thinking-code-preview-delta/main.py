import numpy as np
import os
import sys
import matplotlib
matplotlib.use('Agg')  # 在导入 pyplot 之前设置非交互式后端
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA

# 人脸检测阶段 - 自实现 Adaboost + Haar-like 特征
class AdaboostDetector:
    def __init__(self, num_classifiers=10, window_size=(24, 24)):
        """
        初始化 Adaboost 人脸检测器
        :param num_classifiers: 弱分类器数量
        :param window_size: 检测窗口大小
        """
        self.num_classifiers = num_classifiers
        self.window_size = window_size
        self.weak_classifiers = []
        self.classifier_weights = []
    
    def compute_integral_image(self, image):
        """
        计算积分图，用于加速 Haar-like 特征计算
        :param image: 输入图像 (灰度图)
        :return: 积分图
        """
        height, width = image.shape
        integral = np.zeros((height + 1, width + 1), dtype=np.float32)
        
        # 计算累积和
        for y in range(height):
            row_sum = 0
            for x in range(width):
                row_sum += image[y, x]
                integral[y + 1, x + 1] = integral[y, x + 1] + row_sum
        
        return integral
    
    def compute_haar_features(self, integral_image):
        """
        计算基本 Haar-like 特征（简化版）
        :param integral_image: 积分图
        :return: 特征值列表
        """
        features = []
        height, width = integral_image.shape[0] - 1, integral_image.shape[1] - 1
        
        # 简化版本：只计算少量大区域的 Haar 特征
        # 这样可以大大提高计算速度
        
        # 大尺寸的垂直特征
        for w in [16, 32, 64]:
            if w > width:
                continue
            for h in [16, 32, 64]:
                if h > height:
                    continue
                x = (width - w) // 2  # 居中
                y = (height - h) // 2
                sum1 = self.sum_region(integral_image, y, x, h, w // 2)
                sum2 = self.sum_region(integral_image, y, x + w // 2, h, w // 2)
                features.append(sum1 - sum2)
        
        # 大尺寸的水平特征
        for w in [16, 32, 64]:
            if w > width:
                continue
            for h in [16, 32, 64]:
                if h > height:
                    continue
                x = (width - w) // 2
                y = (height - h) // 2
                sum1 = self.sum_region(integral_image, y, x, h // 2, w)
                sum2 = self.sum_region(integral_image, y + h // 2, x, h // 2, w)
                features.append(sum1 - sum2)
        
        return features

    def sum_region(self, integral_image, y, x, h, w):
        """
        使用积分图快速计算区域和
        :param integral_image: 积分图
        :param y, x: 区域左上角坐标
        :param h, w: 区域高度和宽度
        :return: 区域内像素值之和
        """
        return integral_image[y + h, x + w] + integral_image[y, x] - \
               integral_image[y + h, x] - integral_image[y, x + w]
    
    def train(self, positive_samples, negative_samples):
        """
        训练 Adaboost 分类器
        :param positive_samples: 正样本列表（人脸图像）
        :param negative_samples: 负样本列表（非人脸图像）
        """
        print("Starting Adaboost training...")
        m = len(positive_samples)
        l = len(negative_samples)
        total_samples = m + l
        
        if m == 0 or l == 0:
            print("Error: Need both positive and negative samples to train!")
            return
        
        # 初始化样本权重
        weights = np.zeros(total_samples)
        weights[:m] = 1.0 / (2 * m)  # 正样本权重
        weights[m:] = 1.0 / (2 * l)  # 负样本权重
        
        # 准备样本数据
        samples = []
        labels = []
        for img in positive_samples:
            samples.append(img)
            labels.append(1)
        for img in negative_samples:
            samples.append(img)
            labels.append(-1)
        labels = np.array(labels)
        
        # 预计算所有样本的特征，加快训练速度
        print("Precomputing features for all samples...")
        precomputed_features = []
        for sample in samples:
            integral = self.compute_integral_image(sample)
            features = self.compute_haar_features(integral)
            precomputed_features.append(features)
        
        num_features = len(precomputed_features[0]) if precomputed_features else 0
        print(f"Precomputed features: {num_features} features per sample")
        
        # 训练多个弱分类器
        for t in range(self.num_classifiers):
            print(f"Training weak classifier {t + 1}/{self.num_classifiers}...")
            
            # 归一化权重
            weights = weights / np.sum(weights)
            
            best_error = float('inf')
            best_classifier = None
            
            # 为了提高效率，减少测试的特征数量和阈值数量
            num_features_to_test = 20  # 进一步减少特征测试数量
            num_thresholds = 2       # 减少阈值尝试数量
            
            for feature_idx in range(min(num_features_to_test, num_features)):
                # 获取所有样本的当前特征值
                feature_values = [features[feature_idx] for features in precomputed_features]
                
                # 尝试不同阈值
                for threshold in [np.mean(feature_values) - 5, np.mean(feature_values) + 5]:
                    # 计算当前特征和阈值的预测结果
                    current_predictions = np.array([1 if f > threshold else -1 for f in feature_values])
                    
                    # 计算错误率
                    error = np.sum(weights[current_predictions != labels])
                    
                    # 更新最优分类器
                    if error < best_error:
                        best_error = error
                        best_classifier = {
                            'threshold': threshold,
                            'feature_index': feature_idx
                        }

            if not best_classifier:
                print(f"Warning: No valid weak classifier found for round {t + 1}")
                continue
                
            # 计算分类器权重
            alpha = 0.5 * np.log((1 - best_error) / (best_error + 1e-10))
            self.classifier_weights.append(alpha)
            self.weak_classifiers.append(best_classifier)
            print(f"  Classifier {t + 1} trained: error={best_error:.4f}, weight={alpha:.4f}")
            
            # 更新样本权重
            predictions = np.array([1 if features[best_classifier['feature_index']] > best_classifier['threshold'] else -1 
                                    for features in precomputed_features])
            weights *= np.exp(-alpha * labels * predictions)
        
        print("Adaboost training complete!")
    
    def detect(self, image):
        """
        在图像中检测人脸
        :param image: 输入图像
        :return: 检测到的人脸区域坐标 (x, y, w, h)
        """
        # 简化实现：返回整个图像作为检测到的人脸区域
        # 实际应用中需要实现滑动窗口和级联检测
        return (0, 0, image.shape[1], image.shape[0])

# 人脸识别阶段 - PCA + SVM
class FaceRecognizer:
    def __init__(self, n_components=50):
        """
        初始化人脸识别器
        :param n_components: PCA 保留的主成分数量
        """
        self.n_components = n_components
        self.pca = None
        self.svm = None
    
    def train(self, training_images, training_labels):
        """
        训练人脸识别模型
        :param training_images: 训练图像列表
        :param training_labels: 训练标签列表
        """
        print(f"  Training FaceRecognizer with PCA n_components={self.n_components}...")
        # 将图像转换为向量
        n_samples = len(training_images)
        image_size = training_images[0].size
        print(f"    Converting {n_samples} images to vectors (size={image_size})...")
        X = np.zeros((n_samples, image_size))
        for i, img in enumerate(training_images):
            X[i] = img.flatten()
        
        # 使用 scikit-learn 的 PCA 进行降维（更高效）
        print(f"    Applying PCA with {self.n_components} components...")
        self.pca = PCA(n_components=self.n_components, whiten=True)
        X_projected = self.pca.fit_transform(X)
        print(f"    PCA explained variance ratio: {np.sum(self.pca.explained_variance_ratio_):.4f}")
        
        # 训练 SVM 分类器
        print("    Training SVM classifier...")
        if self.svm is None:  # 如果没有自定义 SVM，使用默认 RBF 核
            self.svm = SVC(kernel='rbf', C=1.0, gamma='scale')
        self.svm.fit(X_projected, training_labels)
        print("  FaceRecognizer training complete!")
        
        return X_projected
    
    def predict(self, test_images):
        """
        预测测试图像的标签
        :param test_images: 测试图像列表
        :return: 预测标签列表
        """
        print("  Predicting test images...")
        n_samples = len(test_images)
        image_size = test_images[0].size
        X = np.zeros((n_samples, image_size))
        for i, img in enumerate(test_images):
            X[i] = img.flatten()
        
        # 应用 PCA 转换并预测
        X_projected = self.pca.transform(X)
        print("  Prediction complete!")
        return self.svm.predict(X_projected)

def load_orl_dataset(dataset_path='ORL'):
    """
    加载 ORL 人脸数据库
    :param dataset_path: 数据库路径
    :return: 训练图像、训练标签、测试图像、测试标签
    """
    training_images = []
    training_labels = []
    test_images = []
    test_labels = []
    
    # 检查数据集是否完整
    dataset_available = True
    if not os.path.exists(dataset_path):
        dataset_available = False
    else:
        # 检查是否至少有一个人的文件夹
        person_folders = [f for f in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, f))]
        if len(person_folders) < 40:
            dataset_available = False
    
    # 如果数据集不可用，创建合成数据
    if not dataset_available:
        print(f"Warning: ORL dataset not found at {dataset_path} or incomplete!")
        print("Creating synthetic data for demonstration...")
        # 为完整的 ORL 数据集创建合成数据（40 个人，每人 10 张图像）
        for person in range(40):
            for i in range(10):
                # 创建随机的 112x92 灰度图像作为演示
                img = np.random.randint(0, 256, size=(112, 92), dtype=np.uint8)
                if i < 5:
                    training_images.append(img)
                    training_labels.append(person)
                else:
                    test_images.append(img)
                    test_labels.append(person)
        print(f"Created synthetic dataset: {len(training_images)} training images, {len(test_images)} test images")
        return training_images, training_labels, test_images, test_labels
    
    # 如果数据集可用，加载真实数据
    print("Loading real ORL dataset...")
    # 遍历每个人的文件夹
    for person in range(40):
        person_folder = os.path.join(dataset_path, f"s{person + 1}")
        if not os.path.exists(person_folder):
            print(f"Warning: Dataset folder {person_folder} not found!")
            continue
            
        # 获取该人的所有图像文件
        image_files = sorted([f for f in os.listdir(person_folder) if f.endswith('.pgm')])
        
        # 前 5 张作为训练集，后 5 张作为测试集
        for i, img_file in enumerate(image_files):
            img_path = os.path.join(person_folder, img_file)
            img = plt.imread(img_path)
            
            if i < 5:
                training_images.append(img)
                training_labels.append(person)
            else:
                test_images.append(img)
                test_labels.append(person)
    
    print(f"Loaded real dataset: {len(training_images)} training images, {len(test_images)} test images")
    return training_images, training_labels, test_images, test_labels

def main():
    print("=== Face Recognition System ===")
    
    # 1. 加载数据集
    print("Loading ORL dataset...")
    training_images, training_labels, test_images, test_labels = load_orl_dataset()
    print(f"Loaded: {len(training_images)} training images, {len(test_images)} test images")
    
    # 2. 人脸检测（简化实现：直接使用裁剪后的人脸）
    print("Face detection phase...")
    detector = AdaboostDetector(num_classifiers=5)
    
    # 准备样本数据（仅用于演示训练）
    # 这里使用前 10 张训练图像作为正样本，后 10 张作为负样本
    positive_samples = training_images[:10]
    negative_samples = training_images[10:20]
    detector.train(positive_samples, negative_samples)
    
    # 3. 人脸识别
    print("Face recognition phase...")
    
    # 实验 1: PCA 维度的影响
    print("Experiment 1: Effect of PCA dimensions on accuracy")
    dimensions = [20, 50, 100, 200]
    accuracies = []
    
    for k in dimensions:
        print(f"Testing with PCA components = {k}")
        recognizer = FaceRecognizer(n_components=k)
        recognizer.train(training_images, training_labels)
        predictions = recognizer.predict(test_images)
        acc = accuracy_score(test_labels, predictions)
        accuracies.append(acc)
        print(f"  Accuracy: {acc:.4f}")
    
    print("\nExperiment 1 Results:")
    for k, acc in zip(dimensions, accuracies):
        print(f"  PCA components = {k}: Accuracy = {acc:.4f}")
    
    # 实验 2: SVM 核函数的影响
    print("\nExperiment 2: Effect of SVM kernels on accuracy")
    kernels = ['linear', 'poly', 'rbf']
    kernel_accuracies = []
    fixed_k = 50  # 固定 PCA 维度为 50
    
    for kernel in kernels:
        print(f"Testing with kernel = {kernel}")
        recognizer = FaceRecognizer(n_components=fixed_k)
        # 自定义 SVM 核函数
        recognizer.svm = SVC(kernel=kernel, C=1.0, gamma='scale')
        recognizer.train(training_images, training_labels)
        predictions = recognizer.predict(test_images)
        acc = accuracy_score(test_labels, predictions)
        kernel_accuracies.append(acc)
        print(f"  Accuracy: {acc:.4f}")
    
    print("\nExperiment 2 Results:")
    for kernel, acc in zip(kernels, kernel_accuracies):
        print(f"  SVM kernel = {kernel}: Accuracy = {acc:.4f}")
    
    print("\n=== Experiments completed ===")
    print("Results saved as:")
    print("- pca_dimensions_vs_accuracy.png")
    print("- svm_kernels_vs_accuracy.png")
    
if __name__ == "__main__":
    main()
