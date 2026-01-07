"""
主程序：基于 Adaboost 及 SVM 的人脸识别系统
"""

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from face_recognition_system import AdaboostDetector, FaceRecognizer, load_orl_dataset, split_dataset


def main():
    print("=" * 80)
    print("基于 Adaboost 及 SVM 的人脸识别系统")
    print("=" * 80)

    # 1. 加载数据集
    print("\n[1] 加载ORL人脸数据集...")
    dataset_path = 'orl_faces'  # 请修改为实际数据集路径
    if not os.path.exists(dataset_path):
        print(f"数据集路径不存在: {dataset_path}")
        print("请下载ORL数据集并解压到当前目录")
        print("下载地址: https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html")
        return

    images, labels = load_orl_dataset(dataset_path)
    print(f"数据集加载完成: {len(images)} 张图像, {len(set(labels))} 个人")

    # 2. 划分训练集和测试集
    print("\n[2] 划分训练集和测试集...")
    train_images, train_labels, test_images, test_labels = split_dataset(images, labels)
    print(f"训练集: {len(train_images)} 张图像")
    print(f"测试集: {len(test_images)} 张图像")

    # 3. 训练Adaboost人脸检测器
    print("\n[3] 训练Adaboost人脸检测器...")

    # 准备正样本（人脸）和负样本（非人脸）
    positive_samples = train_images[:100]  # 取前100张作为正样本

    # 生成负样本（从图像中随机裁剪非人脸区域）
    negative_samples = []
    for img in train_images:
        h, w = img.shape
        for _ in range(2):
            x = np.random.randint(0, max(1, w - 30))
            y = np.random.randint(0, max(1, h - 30))
            negative_samples.append(img[y:y + 24, x:x + 24])

    print(f"正样本数: {len(positive_samples)}")
    print(f"负样本数: {len(negative_samples)}")

    detector = AdaboostDetector(num_classifiers=20, window_size=(24, 24))
    detector.train(positive_samples, negative_samples)

    # 4. 测试人脸检测
    print("\n[4] 测试人脸检测...")
    test_img = test_images[0]
    detections = detector.detect(test_img)
    print(f"检测到 {len(detections)} 个人脸")

    # 绘制检测结果
    result_img = cv2.cvtColor(test_img, cv2.COLOR_GRAY2BGR)
    for (x, y, w, h) in detections:
        cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imwrite('face_detection_result.png', result_img)
    print("人脸检测结果已保存为 'face_detection_result.png'")

    # 5. 训练人脸识别模型（PCA + SVM）
    print("\n[5] 训练人脸识别模型（PCA + SVM）...")

    # 实验1：PCA维度的影响
    print("\n--- 实验1：PCA维度的影响 ---")
    k_values = [20, 50, 100, 200]
    accuracy_scores = []

    for k in k_values:
        recognizer = FaceRecognizer(n_components=k)
        recognizer.train(train_images, train_labels)
        acc = recognizer.evaluate(test_images, test_labels)
        accuracy_scores.append(acc)
        print(f"PCA维度 {k}: 准确率 = {acc:.4f}")

    # 绘制准确率曲线
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, accuracy_scores, 'b-o', linewidth=2, markersize=8)
    plt.xlabel('PCA维度 (K)')
    plt.ylabel('识别准确率')
    plt.title('PCA维度对人脸识别准确率的影响')
    plt.grid(True)
    plt.savefig('pca_dimension_accuracy.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("PCA维度影响曲线已保存为 'pca_dimension_accuracy.png'")

    # 实验2：SVM核函数的影响
    print("\n--- 实验2：SVM核函数的影响 ---")
    kernels = ['linear', 'poly', 'rbf']
    kernel_accuracies = []

    for kernel in kernels:
        from sklearn.svm import SVC
        from sklearn.decomposition import PCA

        # 使用PCA降维
        pca = PCA(n_components=50)
        train_data = np.array([img.flatten() for img in train_images])
        test_data = np.array([img.flatten() for img in test_images])

        train_pca = pca.fit_transform(train_data)
        test_pca = pca.transform(test_data)

        # 训练SVM
        svm = SVC(kernel=kernel)
        svm.fit(train_pca, train_labels)

        # 评估
        predictions = svm.predict(test_pca)
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(test_labels, predictions)
        kernel_accuracies.append(acc)
        print(f"核函数 {kernel}: 准确率 = {acc:.4f}")

    # 绘制柱状图
    plt.figure(figsize=(10, 6))
    plt.bar(kernels, kernel_accuracies, color=['blue', 'green', 'red'])
    plt.xlabel('SVM核函数')
    plt.ylabel('识别准确率')
    plt.title('不同SVM核对人脸识别准确率的影响')
    plt.ylim([0, 1])
    for i, v in enumerate(kernel_accuracies):
        plt.text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')
    plt.savefig('svm_kernel_accuracy.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("SVM核函数影响柱状图已保存为 'svm_kernel_accuracy.png'")

    # 6. 综合测试
    print("\n[6] 综合测试：人脸检测 + 识别...")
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

        # 使用最佳模型识别
        best_recognizer = FaceRecognizer(n_components=50)
        best_recognizer.train(train_images, train_labels)
        pred_label = best_recognizer.predict(face_roi)

        print(f"测试图像索引: {test_idx}")
        print(f"真实标签: {true_label}, 预测标签: {pred_label}")
        print(f"识别结果: {'正确' if true_label == pred_label else '错误'}")

        # 保存结果
        result_img = cv2.cvtColor(test_img, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(result_img, f'Person {pred_label}', (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imwrite('face_recognition_result.png', result_img)
        print("人脸识别结果已保存为 'face_recognition_result.png'")

    print("\n" + "=" * 80)
    print("实验完成！所有结果图像已保存。")
    print("=" * 80)


if __name__ == '__main__':
    main()
