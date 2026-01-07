"""
快速测试脚本
验证各个模块的基本功能
"""

import numpy as np
import sys

print("="*80)
print("快速测试脚本")
print("="*80)

# 测试 1: 导入所有模块
print("\n[测试 1] 导入模块...")
try:
    from face_recognition_system import (
        IntegralImage,
        HaarLikeFeatures,
        WeakClassifier,
        AdaboostDetector,
        FaceRecognizer,
        ORLDataset
    )
    print("✓ 所有模块导入成功")
except Exception as e:
    print(f"✗ 模块导入失败: {e}")
    sys.exit(1)

# 测试 2: 积分图计算
print("\n[测试 2] 积分图计算...")
try:
    # 创建测试图像
    test_img = np.random.randint(0, 256, (10, 10), dtype=np.uint8)
    
    # 计算积分图
    integral = IntegralImage.compute(test_img)
    
    # 验证积分图
    expected_sum = np.sum(test_img[:5, :5])
    computed_sum = IntegralImage.get_area_sum(integral, 0, 0, 5, 5)
    
    if expected_sum == computed_sum:
        print(f"✓ 积分图计算正确 (预期: {expected_sum}, 计算结果: {computed_sum})")
    else:
        print(f"✗ 积分图计算错误 (预期: {expected_sum}, 计算结果: {computed_sum})")
except Exception as e:
    print(f"✗ 积分图测试失败: {e}")

# 测试 3: Haar-like 特征
print("\n[测试 3] Haar-like 特征生成...")
try:
    haar = HaarLikeFeatures()
    features = haar.generate_features(window_width=10, window_height=10)
    
    if len(features) > 0:
        print(f"✓ 生成了 {len(features)} 个 Haar-like 特征")
        
        # 测试特征计算
        test_img = np.random.randint(0, 256, (10, 10), dtype=np.uint8)
        integral = IntegralImage.compute(test_img)
        feature_value = haar.compute_feature(integral, features[0])
        print(f"✓ 特征计算成功 (第一个特征值: {feature_value})")
    else:
        print("✗ 未生成任何特征")
except Exception as e:
    print(f"✗ Haar-like 特征测试失败: {e}")

# 测试 4: 弱分类器
print("\n[测试 4] 弱分类器...")
try:
    # 创建弱分类器
    weak_clf = WeakClassifier(feature_index=0, threshold=100, polarity=1)
    
    # 测试预测
    pred1 = weak_clf.predict(50)
    pred2 = weak_clf.predict(150)
    
    if pred1 == 1 and pred2 == -1:
        print(f"✓ 弱分类器预测正确 (50→{pred1}, 150→{pred2})")
    else:
        print(f"✗ 弱分类器预测错误 (50→{pred1}, 150→{pred2})")
except Exception as e:
    print(f"✗ 弱分类器测试失败: {e}")

# 测试 5: 数据集加载
print("\n[测试 5] 数据集加载...")
try:
    images, labels = ORLDataset.load_orl_dataset('./orl_faces')
    print(f"✓ 加载了 {len(images)} 张图像，{len(set(labels))} 个人")
    
    # 测试数据划分
    X_train, X_test, y_train, y_test = ORLDataset.split_train_test(images, labels)
    print(f"✓ 训练集: {len(X_train)} 张, 测试集: {len(X_test)} 张")
except Exception as e:
    print(f"✗ 数据集加载失败: {e}")

# 测试 6: PCA 降维
print("\n[测试 6] PCA 降维...")
try:
    # 使用少量数据快速测试
    images, labels = ORLDataset.load_orl_dataset('./orl_faces')
    X_train, X_test, y_train, y_test = ORLDataset.split_train_test(images, labels)
    
    # 只使用前 40 个样本加快测试
    X_train_small = X_train[:40].reshape(40, -1)
    y_train_small = y_train[:40]
    X_test_small = X_test[:20].reshape(20, -1)
    y_test_small = y_test[:20]
    
    # 训练识别器
    recognizer = FaceRecognizer(n_components=10)
    recognizer.train(X_train_small, y_train_small)
    
    # 预测
    y_pred, y_proba = recognizer.predict(X_test_small)
    accuracy = np.mean(y_pred == y_test_small)
    
    print(f"✓ PCA 训练和预测成功 (测试准确率: {accuracy:.4f})")
except Exception as e:
    print(f"✗ PCA 降维测试失败: {e}")

# 测试 7: Adaboost 检测器（简化版）
print("\n[测试 7] Adaboost 检测器（简化版）...")
try:
    # 创建少量正负样本
    positive_samples = [np.random.randint(0, 256, (24, 24), dtype=np.uint8) for _ in range(5)]
    negative_samples = [np.random.randint(0, 256, (24, 24), dtype=np.uint8) for _ in range(5)]
    
    # 训练（只训练 2 轮）
    detector = AdaboostDetector(T=2, window_size=(24, 24))
    detector.train(positive_samples, negative_samples)
    
    # 测试预测
    test_img = np.random.randint(0, 256, (24, 24), dtype=np.uint8)
    prediction = detector.predict(test_img)
    
    print(f"✓ Adaboost 训练和预测成功 (训练了 {len(detector.strong_classifier)} 个弱分类器)")
except Exception as e:
    print(f"✗ Adaboost 检测器测试失败: {e}")

# 总结
print("\n" + "="*80)
print("测试总结")
print("="*80)
print("所有基础功能测试完成！")
print("\n如需运行完整实验，请执行:")
print("  python face_recognition_system.py")
print("\n如需填写实验报告，请参考:")
print("  实验报告模板.md")
print("="*80 + "\n")
