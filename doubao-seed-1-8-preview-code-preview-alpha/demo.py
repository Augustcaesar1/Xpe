"""
演示脚本：展示如何使用人脸识别系统
"""

import numpy as np
import cv2
import os
from face_recognition_system import AdaboostDetector, FaceRecognizer, load_orl_dataset, split_dataset


def demo_face_detection():
    """演示人脸检测功能"""
    print("=" * 60)
    print("演示1：人脸检测")
    print("=" * 60)

    # 加载数据集
    print("加载数据集...")
    images, labels = load_orl_dataset('orl_faces')
    train_images, train_labels, test_images, test_labels = split_dataset(images, labels)

    # 准备训练样本
    positive_samples = train_images[:50]
    negative_samples = []
    for img in train_images[:50]:
        h, w = img.shape
        for _ in range(2):
            x = np.random.randint(0, max(1, w - 30))
            y = np.random.randint(0, max(1, h - 30))
            negative_samples.append(img[y:y + 24, x:x + 24])

    print(f"正样本数: {len(positive_samples)}")
    print(f"负样本数: {len(negative_samples)}")

    # 训练检测器
    print("训练Adaboost检测器...")
    detector = AdaboostDetector(num_classifiers=10, window_size=(24, 24))
    detector.train(positive_samples, negative_samples)

    # 测试检测
    print("测试人脸检测...")
    test_img = test_images[0]
    detections = detector.detect(test_img)

    print(f"检测到 {len(detections)} 个人脸")
    for (x, y, w, h) in detections:
        print(f"人脸位置: x={x}, y={y}, w={w}, h={h}")

    # 保存结果
    result_img = cv2.cvtColor(test_img, cv2.COLOR_GRAY2BGR)
    for (x, y, w, h) in detections:
        cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imwrite('demo_face_detection.png', result_img)
    print("检测结果已保存为 'demo_face_detection.png'")
    print()

    return detector


def demo_face_recognition():
    """演示人脸识别功能"""
    print("=" * 60)
    print("演示2：人脸识别")
    print("=" * 60)

    # 加载数据集
    print("加载数据集...")
    images, labels = load_orl_dataset('orl_faces')
    train_images, train_labels, test_images, test_labels = split_dataset(images, labels)

    # 训练识别器
    print("训练人脸识别器（PCA + SVM）...")
    recognizer = FaceRecognizer(n_components=50)
    recognizer.train(train_images, train_labels)

    # 测试识别
    print("测试人脸识别...")
    test_idx = 0
    test_img = test_images[test_idx]
    true_label = test_labels[test_idx]

    pred_label = recognizer.predict(test_img)
    print(f"测试图像索引: {test_idx}")
    print(f"真实标签: Person {true_label}")
    print(f"预测标签: Person {pred_label}")
    print(f"识别结果: {'正确' if true_label == pred_label else '错误'}")

    # 评估整体准确率
    accuracy = recognizer.evaluate(test_images, test_labels)
    print(f"\n整体识别准确率: {accuracy:.4f}")
    print()

    return recognizer


def demo_combined():
    """演示人脸检测 + 识别"""
    print("=" * 60)
    print("演示3：人脸检测 + 识别")
    print("=" * 60)

    # 加载数据集
    print("加载数据集...")
    images, labels = load_orl_dataset('orl_faces')
    train_images, train_labels, test_images, test_labels = split_dataset(images, labels)

    # 训练检测器
    print("训练Adaboost检测器...")
    positive_samples = train_images[:50]
    negative_samples = []
    for img in train_images[:50]:
        h, w = img.shape
        for _ in range(2):
            x = np.random.randint(0, max(1, w - 30))
            y = np.random.randint(0, max(1, h - 30))
            negative_samples.append(img[y:y + 24, x:x + 24])

    detector = AdaboostDetector(num_classifiers=10, window_size=(24, 24))
    detector.train(positive_samples, negative_samples)

    # 训练识别器
    print("训练人脸识别器...")
    recognizer = FaceRecognizer(n_components=50)
    recognizer.train(train_images, train_labels)

    # 综合测试
    print("综合测试...")
    test_idx = np.random.randint(0, len(test_images))
    test_img = test_images[test_idx]
    true_label = test_labels[test_idx]

    # 检测人脸
    detections = detector.detect(test_img)

    if detections:
        # 裁剪人脸区域
        x, y, w, h = detections[0]
        face_roi = test_img[y:y + h, x:x + w]
        face_roi = cv2.resize(face_roi, (92, 112))

        # 识别人脸
        pred_label = recognizer.predict(face_roi)

        print(f"测试图像索引: {test_idx}")
        print(f"真实标签: Person {true_label}")
        print(f"预测标签: Person {pred_label}")
        print(f"识别结果: {'正确' if true_label == pred_label else '错误'}")

        # 保存结果
        result_img = cv2.cvtColor(test_img, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(result_img, f'Person {pred_label}', (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imwrite('demo_combined.png', result_img)
        print("结果已保存为 'demo_combined.png'")
    else:
        print("未检测到人脸")

    print()


def main():
    print("=" * 80)
    print("人脸识别系统演示")
    print("=" * 80)
    print()

    # 检查数据集是否存在
    if not os.path.exists('orl_faces'):
        print("错误：未找到ORL数据集！")
        print("请下载ORL数据集并解压到当前目录")
        print("下载地址：https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html")
        return

    # 运行各个演示
    demo_face_detection()
    demo_face_recognition()
    demo_combined()

    print("=" * 80)
    print("演示完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()
