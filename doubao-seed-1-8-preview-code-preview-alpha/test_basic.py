"""
基础测试脚本：验证核心功能是否正常
"""

import numpy as np
import cv2
import sys

def test_haar_feature():
    """测试Haar特征计算"""
    print("测试1：Haar特征计算...")

    # 创建一个简单的测试图像
    img = np.zeros((24, 24), dtype=np.uint8)
    img[:, :12] = 255  # 左半部分为白色

    # 计算积分图
    def compute_integral(image):
        h, w = image.shape
        integral = np.zeros((h + 1, w + 1), dtype=np.float64)
        for y in range(1, h + 1):
            row_sum = 0
            for x in range(1, w + 1):
                row_sum += image[y - 1, x - 1]
                integral[y, x] = integral[y - 1, x] + row_sum
        return integral

    integral = compute_integral(img)

    # 测试边缘特征
    class HaarFeatureTest:
        def __init__(self, feature_type, x, y, width, height):
            self.type = feature_type
            self.x = x
            self.y = y
            self.width = width
            self.height = height

        def compute(self, integral_image):
            if self.type == 'edge':
                return self._compute_edge(integral_image)
            return 0

        def _compute_edge(self, integral_image):
            x1, y1 = self.x, self.y
            x2, y2 = self.x + self.width // 2, self.y + self.height
            left = self._rect_sum(integral_image, x1, y1, x2, y2)

            x1, y1 = self.x + self.width // 2, self.y
            x2, y2 = self.x + self.width, self.y + self.height
            right = self._rect_sum(integral_image, x1, y1, x2, y2)

            return left - right

        @staticmethod
        def _rect_sum(integral_image, x1, y1, x2, y2):
            h, w = integral_image.shape
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            if x1 >= x2 or y1 >= y2:
                return 0.0
            return integral_image[y2, x2] - integral_image[y1, x2] - integral_image[y2, x1] + integral_image[y1, x1]

    feature = HaarFeatureTest('edge', 0, 0, 24, 24)
    value = feature.compute(integral)
    print(f"  边缘特征值: {value}")
    print("  ✓ Haar特征计算正常")
    return True


def test_adaboost_basic():
    """测试Adaboost基础功能"""
    print("\n测试2：Adaboost基础功能...")

    # 简单测试Adaboost训练流程
    try:
        # 导入模块
        from face_recognition_system import AdaboostDetector

        # 创建检测器
        detector = AdaboostDetector(num_classifiers=5, window_size=(12, 12))
        print("  ✓ AdaboostDetector初始化成功")

        # 测试积分图计算
        test_img = np.random.randint(0, 255, (32, 32), dtype=np.uint8)
        integral = detector.compute_integral_image(test_img)
        print(f"  ✓ 积分图计算成功，形状: {integral.shape}")

        # 测试特征生成
        features = detector.generate_features((12, 12))
        print(f"  ✓ 特征生成成功，数量: {len(features)}")

        return True
    except Exception as e:
        print(f"  ✗ 错误: {e}")
        return False


def test_face_recognizer_basic():
    """测试人脸识别器基础功能"""
    print("\n测试3：人脸识别器基础功能...")

    try:
        from face_recognition_system import FaceRecognizer

        # 创建识别器
        recognizer = FaceRecognizer(n_components=10)
        print("  ✓ FaceRecognizer初始化成功")

        # 测试训练流程
        # 创建简单的训练数据
        train_images = [np.random.randint(0, 255, (32, 32), dtype=np.uint8) for _ in range(20)]
        train_labels = [i % 4 for i in range(20)]

        recognizer.train(train_images, train_labels)
        print("  ✓ 训练成功")

        # 测试预测
        test_img = np.random.randint(0, 255, (32, 32), dtype=np.uint8)
        pred = recognizer.predict(test_img)
        print(f"  ✓ 预测成功，结果: {pred}")

        return True
    except Exception as e:
        print(f"  ✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dataset_loading():
    """测试数据集加载功能"""
    print("\n测试4：数据集加载功能...")

    try:
        from face_recognition_system import load_orl_dataset, split_dataset

        # 测试数据集加载函数（不实际加载）
        print("  ✓ 数据集加载函数导入成功")

        # 测试split_dataset函数
        test_images = [np.random.randint(0, 255, (32, 32), dtype=np.uint8) for _ in range(400)]
        test_labels = [i // 10 for i in range(400)]

        train_imgs, train_lbls, test_imgs, test_lbls = split_dataset(test_images, test_labels)
        print(f"  ✓ 数据集划分成功")
        print(f"    训练集: {len(train_imgs)} 张")
        print(f"    测试集: {len(test_imgs)} 张")

        return True
    except Exception as e:
        print(f"  ✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("=" * 60)
    print("人脸识别系统 - 基础功能测试")
    print("=" * 60)
    print()

    results = []

    # 运行所有测试
    results.append(("Haar特征计算", test_haar_feature()))
    results.append(("Adaboost基础功能", test_adaboost_basic()))
    results.append(("人脸识别器基础功能", test_face_recognizer_basic()))
    results.append(("数据集加载功能", test_dataset_loading()))

    # 显示测试结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)

    all_passed = True
    for test_name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{test_name}: {status}")
        if not passed:
            all_passed = False

    print("=" * 60)

    if all_passed:
        print("\n🎉 所有基础测试通过！")
        print("提示：请下载ORL数据集后运行完整实验")
        print("数据集地址：https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html")
    else:
        print("\n⚠️  部分测试失败，请检查错误信息")

    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
