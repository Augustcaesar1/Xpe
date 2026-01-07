"""
基于 Adaboost 及 SVM 的人脸识别算法实现
实验报告代码
"""

import numpy as np
import cv2
import os
import pickle
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA as SKPCA
import warnings
warnings.filterwarnings('ignore')


class HaarFeature:
    """Haar-like特征类"""

    def __init__(self, feature_type, x, y, width, height):
        self.type = feature_type
        self.x = x
        self.y = y
        self.width = width
        self.height = height

    def compute(self, integral_image):
        if self.type == 'edge':
            return self._compute_edge(integral_image)
        elif self.type == 'line':
            return self._compute_line(integral_image)
        elif self.type == 'center_surround':
            return self._compute_center_surround(integral_image)
        else:
            return 0

    def _compute_edge(self, integral_image):
        x1, y1 = self.x, self.y
        x2, y2 = self.x + self.width // 2, self.y + self.height
        left = self._rect_sum(integral_image, x1, y1, x2, y2)

        x1, y1 = self.x + self.width // 2, self.y
        x2, y2 = self.x + self.width, self.y + self.height
        right = self._rect_sum(integral_image, x1, y1, x2, y2)

        return left - right

    def _compute_line(self, integral_image):
        third = self.width // 3

        x1, y1 = self.x, self.y
        x2, y2 = self.x + third, self.y + self.height
        left = self._rect_sum(integral_image, x1, y1, x2, y2)

        x1, y1 = self.x + third, self.y
        x2, y2 = self.x + 2 * third, self.y + self.height
        middle = self._rect_sum(integral_image, x1, y1, x2, y2)

        x1, y1 = self.x + 2 * third, self.y
        x2, y2 = self.x + self.width, self.y + self.height
        right = self._rect_sum(integral_image, x1, y1, x2, y2)

        return left + right - 2 * middle

    def _compute_center_surround(self, integral_image):
        x1, y1 = self.x + self.width // 4, self.y + self.height // 4
        x2, y2 = self.x + 3 * self.width // 4, self.y + 3 * self.height // 4
        center = self._rect_sum(integral_image, x1, y1, x2, y2)

        x1, y1 = self.x, self.y
        x2, y2 = self.x + self.width, self.y + self.height // 4
        top = self._rect_sum(integral_image, x1, y1, x2, y2)

        x1, y1 = self.x, self.y + 3 * self.height // 4
        x2, y2 = self.x + self.width, self.y + self.height
        bottom = self._rect_sum(integral_image, x1, y1, x2, y2)

        x1, y1 = self.x, self.y + self.height // 4
        x2, y2 = self.x + self.width // 4, self.y + 3 * self.height // 4
        left = self._rect_sum(integral_image, x1, y1, x2, y2)

        x1, y1 = self.x + 3 * self.width // 4, self.y + self.height // 4
        x2, y2 = self.x + self.width, self.y + 3 * self.height // 4
        right = self._rect_sum(integral_image, x1, y1, x2, y2)

        return center - (top + bottom + left + right)

    @staticmethod
    def _rect_sum(integral_image, x1, y1, x2, y2):
        h, w = integral_image.shape
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        if x1 >= x2 or y1 >= y2:
            return 0.0

        return integral_image[y2, x2] - integral_image[y1, x2] - integral_image[y2, x1] + integral_image[y1, x1]


class WeakClassifier:
    """弱分类器"""

    def __init__(self, feature, threshold, polarity):
        self.feature = feature
        self.threshold = threshold
        self.polarity = polarity

    def predict(self, integral_image):
        feature_value = self.feature.compute(integral_image)
        return 1 if self.polarity * feature_value < self.polarity * self.threshold else -1


class AdaboostDetector:
    """Adaboost人脸检测器"""

    def __init__(self, num_classifiers=50, window_size=(24, 24)):
        self.num_classifiers = num_classifiers
        self.window_size = window_size
        self.classifiers = []
        self.features = []

    def compute_integral_image(self, image):
        """计算积分图"""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        h, w = image.shape
        integral = np.zeros((h + 1, w + 1), dtype=np.float64)

        for y in range(1, h + 1):
            row_sum = 0
            for x in range(1, w + 1):
                row_sum += image[y - 1, x - 1]
                integral[y, x] = integral[y - 1, x] + row_sum

        return integral

    def generate_features(self, image_size):
        """生成所有可能的Haar特征"""
        features = []
        h, w = image_size

        feature_specs = [
            ('edge', 2, 1),
            ('line', 3, 1),
            ('center_surround', 4, 4)
        ]

        for feature_type, min_w, min_h in feature_specs:
            for width in range(min_w, w + 1, min_w):
                for height in range(min_h, h + 1, min_h):
                    for x in range(0, w - width + 1, 2):
                        for y in range(0, h - height + 1, 2):
                            features.append(HaarFeature(feature_type, x, y, width, height))

        print(f"生成了 {len(features)} 个Haar特征")
        return features

    def train(self, positive_samples, negative_samples):
        """训练Adaboost分类器"""
        print("=" * 60)
        print("开始训练Adaboost人脸检测器")
        print("=" * 60)

        sample_size = self.window_size
        print(f"样本大小: {sample_size}")

        pos_integrals = [self.compute_integral_image(cv2.resize(sample, sample_size[::-1]))
                        for sample in positive_samples]
        neg_integrals = [self.compute_integral_image(cv2.resize(sample, sample_size[::-1]))
                        for sample in negative_samples]

        m = len(pos_integrals)
        l = len(neg_integrals)
        print(f"正样本数: {m}, 负样本数: {l}")

        weights = np.zeros(m + l)
        weights[:m] = 1 / (2 * m)
        weights[m:] = 1 / (2 * l)

        self.features = self.generate_features(sample_size)

        print("预计算特征值...")
        feature_values = np.zeros((len(self.features), m + l))
        for i, feature in enumerate(self.features):
            for j, integral in enumerate(pos_integrals + neg_integrals):
                feature_values[i, j] = feature.compute(integral)

        labels = np.ones(m + l)
        labels[m:] = -1

        error_rates = []
        print(f"\n训练 {self.num_classifiers} 个弱分类器...")

        for t in range(self.num_classifiers):
            weights = weights / np.sum(weights)

            best_error = float('inf')
            best_clf = None

            for i, feature in enumerate(self.features):
                values = feature_values[i, :]
                sorted_indices = np.argsort(values)
                sorted_values = values[sorted_indices]
                sorted_weights = weights[sorted_indices]
                sorted_labels = labels[sorted_indices]

                thresholds = (sorted_values[:-1] + sorted_values[1:]) / 2
                thresholds = np.unique(thresholds)

                if len(thresholds) == 0:
                    continue

                pos_weights = np.where(sorted_labels == 1, sorted_weights, 0)
                neg_weights = np.where(sorted_labels == -1, sorted_weights, 0)

                pos_cumsum = np.cumsum(pos_weights)
                neg_cumsum = np.cumsum(neg_weights)

                total_pos = pos_cumsum[-1]
                total_neg = neg_cumsum[-1]

                for threshold in thresholds:
                    idx = np.searchsorted(sorted_values, threshold)

                    error1 = (total_pos - pos_cumsum[idx]) + neg_cumsum[idx]
                    error2 = pos_cumsum[idx] + (total_neg - neg_cumsum[idx])

                    if error1 < error2:
                        error = error1
                        polarity = 1
                    else:
                        error = error2
                        polarity = -1

                    if error < best_error:
                        best_error = error
                        best_clf = WeakClassifier(feature, threshold, polarity)

            alpha_t = 0.5 * np.log((1 - best_error) / (best_error + 1e-10))
            self.classifiers.append((best_clf, alpha_t))

            predictions = np.array([best_clf.predict(integral)
                                   for integral in pos_integrals + neg_integrals])
            weights = weights * np.exp(-alpha_t * labels * predictions)

            error_rates.append(best_error)
            print(f"分类器 {t + 1}/{self.num_classifiers}: 误差率 = {best_error:.6f}, alpha = {alpha_t:.4f}")

        plt.figure(figsize=(10, 5))
        plt.plot(range(1, self.num_classifiers + 1), error_rates, 'b-', linewidth=2)
        plt.xlabel('迭代次数')
        plt.ylabel('错误率')
        plt.title('Adaboost训练过程错误率变化')
        plt.grid(True)
        plt.savefig('adaboost_training_error.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("\nAdaboost训练完成！错误率曲线已保存为 'adaboost_training_error.png'")

    def predict(self, integral_image):
        total = 0
        for clf, alpha in self.classifiers:
            total += alpha * clf.predict(integral_image)

        confidence = total / sum(alpha for _, alpha in self.classifiers)
        return confidence, 1 if total > 0 else -1

    def detect(self, image, scale_factor=1.2, min_neighbors=3):
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        integral = self.compute_integral_image(gray)
        h, w = gray.shape
        detections = []

        current_scale = 1.0
        while int(self.window_size[0] * current_scale) <= h and int(self.window_size[1] * current_scale) <= w:
            scaled_h = int(self.window_size[0] * current_scale)
            scaled_w = int(self.window_size[1] * current_scale)

            for y in range(0, h - scaled_h + 1, 4):
                for x in range(0, w - scaled_w + 1, 4):
                    roi_integral = integral[y:y + scaled_h + 1, x:x + scaled_w + 1]
                    resized_integral = cv2.resize(roi_integral, (self.window_size[1] + 1, self.window_size[0] + 1))

                    confidence, pred = self.predict(resized_integral)
                    if pred == 1 and confidence > 0.5:
                        detections.append((x, y, scaled_w, scaled_h, confidence))

            current_scale *= scale_factor

        detections = sorted(detections, key=lambda x: x[4], reverse=True)
        result = []
        for det in detections:
            x, y, w_det, h_det, conf = det
            overlap = False
            for (rx, ry, rw, rh) in result:
                if self._bbox_overlap(x, y, w_det, h_det, rx, ry, rw, rh) > 0.5:
                    overlap = True
                    break
            if not overlap:
                result.append((x, y, w_det, h_det))

        return result

    @staticmethod
    def _bbox_overlap(x1, y1, w1, h1, x2, y2, w2, h2):
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)

        if x_right < x_left or y_bottom < y_top:
            return 0.0

        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        area1 = w1 * h1
        area2 = w2 * h2

        return intersection_area / min(area1, area2)


class FaceRecognizer:
    """人脸识别器（PCA + SVM）"""

    def __init__(self, n_components=50):
        self.n_components = n_components
        self.pca = SKPCA(n_components=n_components)
        self.svm = SVC(kernel='linear')

    def train(self, images, labels):
        """训练人脸识别模型"""
        print("=" * 60)
        print("开始训练人脸识别模型")
        print("=" * 60)

        data = np.array([img.flatten() for img in images])
        print(f"训练数据形状: {data.shape}")

        print(f"PCA降维到 {self.n_components} 维...")
        data_pca = self.pca.fit_transform(data)
        print(f"降维后形状: {data_pca.shape}")

        print("训练SVM分类器...")
        self.svm.fit(data_pca, labels)

        train_pred = self.svm.predict(data_pca)
        train_acc = accuracy_score(labels, train_pred)
        print(f"训练准确率: {train_acc:.4f}")
        print("人脸识别模型训练完成！")

    def predict(self, image):
        """预测人脸身份"""
        data = image.flatten().reshape(1, -1)
        data_pca = self.pca.transform(data)
        return self.svm.predict(data_pca)[0]

    def evaluate(self, images, labels):
        """评估模型"""
        data = np.array([img.flatten() for img in images])
        data_pca = self.pca.transform(data)
        predictions = self.svm.predict(data_pca)
        return accuracy_score(labels, predictions)


def load_orl_dataset(dataset_path):
    """加载ORL人脸数据集"""
    images = []
    labels = []

    for person in range(1, 41):
        person_dir = os.path.join(dataset_path, f's{person}')
        if not os.path.exists(person_dir):
            continue

        for img_idx in range(1, 11):
            img_path = os.path.join(person_dir, f'{img_idx}.pgm')
            if os.path.exists(img_path):
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, (92, 112))
                images.append(img)
                labels.append(person - 1)

    return images, labels


def split_dataset(images, labels):
    """划分训练集和测试集（每人前5张训练，后5张测试）"""
    train_images = []
    train_labels = []
    test_images = []
    test_labels = []

    for person in range(40):
        start_idx = person * 10
        train_images.extend(images[start_idx:start_idx + 5])
        train_labels.extend([person] * 5)
        test_images.extend(images[start_idx + 5:start_idx + 10])
        test_labels.extend([person] * 5)

    return train_images, train_labels, test_images, test_labels

# 保存模型
def save_model(detector, recognizer, filename='face_model.pkl'):
    """保存训练好的模型"""
    with open(filename, 'wb') as f:
        pickle.dump({'detector': detector, 'recognizer': recognizer}, f)
    print(f"模型已保存到 {filename}")

# 加载模型
def load_model(filename='face_model.pkl'):
    """加载训练好的模型"""
    with open(filename, 'rb') as f:
        data = pickle.load(f)
    return data['detector'], data['recognizer']

# 主程序入口
if __name__ == '__main__':
    main()
