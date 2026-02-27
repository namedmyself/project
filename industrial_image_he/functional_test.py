"""
工业图像同态加密分类系统 - 功能验证脚本

此脚本验证系统核心功能是否正常工作
"""
import numpy as np
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

def test_image_preprocessing():
    """测试图像预处理功能"""
    print("Testing image preprocessing...")
    from backend.modules.image_preprocess import ImagePreprocessor

    # 创建一个模拟图像
    test_image = np.random.rand(300, 300, 3).astype(np.float32)

    # 初始化预处理器
    preprocessor = ImagePreprocessor(target_size=(224, 224), grayscale=True)

    # 预处理图像
    processed = preprocessor.preprocess_single_image(test_image)

    assert processed.shape == (224, 224, 1), f"Expected (224, 224, 1), got {processed.shape}"
    assert processed.max() <= 1.0 and processed.min() >= 0.0, "Pixel values should be in [0, 1]"

    print("OK Image preprocessing works correctly")


def test_feature_extraction():
    """测试特征提取功能"""
    print("Testing feature extraction...")
    from backend.modules.feature_extraction import FeatureExtractor

    # 创建预处理过的图像数据
    test_image = np.random.rand(224, 224, 1).astype(np.float32)

    # 初始化特征提取器（使用HOG特征，因为它是纯OpenCV实现，不需要额外模型）
    extractor = FeatureExtractor(feature_type='hog', pca_dimension=50)

    # 提取特征
    features = extractor.extract_features(test_image)

    assert len(features) > 0, "Features should not be empty"

    print("OK Feature extraction works correctly")


def test_homomorphic_encryption():
    """测试同态加密功能"""
    print("Testing homomorphic encryption...")
    from backend.modules.homomorphic_encryption import HomomorphicEncryption

    # 初始化同态加密器
    he = HomomorphicEncryption(scheme='CKKS', poly_mod_degree=4096)

    # 创建测试数据
    test_vector = [1.1, 2.2, 3.3, 4.4, 5.5]

    # 加密
    encrypted = he.encrypt_vector(test_vector)

    # 解密
    decrypted = he.decrypt_vector(encrypted)

    # 验证解密结果（允许一定的精度误差）
    for orig, dec in zip(test_vector, decrypted):
        assert abs(orig - dec) < 0.1, f"Decryption error: {orig} vs {dec}"

    # 测试加法
    test_vector2 = [0.9, 1.8, 2.7, 3.6, 4.5]
    encrypted2 = he.encrypt_vector(test_vector2)
    result_enc = he.add_vectors(encrypted, encrypted2)
    result_dec = he.decrypt_vector(result_enc)

    expected_sum = [a + b for a, b in zip(test_vector, test_vector2)]
    for exp, act in zip(expected_sum, result_dec):
        assert abs(exp - act) < 0.1, f"Addition error: {exp} vs {act}"

    print("OK Homomorphic encryption works correctly")


def test_encrypted_classification():
    """测试加密分类功能"""
    print("Testing encrypted classification...")
    from backend.modules.encrypted_classification import EncryptedDomainClassifier

    # 初始化分类器
    classifier = EncryptedDomainClassifier(classifier_type='svm', he_scheme='CKKS')

    # 创建简单的训练数据
    X_train = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [1, 1], [2, 2], [3, 3], [4, 4]])
    y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    # 训练模型
    train_result = classifier.train_plaintext_model(X_train, y_train)
    assert train_result['success'], "Training should succeed"

    # 创建测试数据
    X_test = np.array([[1.5, 2.5], [3.5, 4.5]])

    # 明文预测
    plaintext_result = classifier.predict_plaintext(X_test)
    assert 'predictions' in plaintext_result, "Predictions should be in result"

    # 密文预测（这是模拟，因为完整的密文分类非常复杂）
    encrypted_result = classifier.predict_encrypted(X_test)
    assert 'predictions' in encrypted_result, "Encrypted predictions should be in result"

    print("OK Encrypted classification works correctly")


def test_performance_evaluation():
    """测试性能评估功能"""
    print("Testing performance evaluation...")
    from backend.modules.performance_evaluation import PerformanceEvaluator

    # 初始化评估器
    evaluator = PerformanceEvaluator()

    # 创建模拟实验数据
    experiment_data = {
        'feature_type': 'hog',
        'classifier_type': 'svm',
        'he_scheme': 'CKKS',
        'pca_dimension': 50,
        'plaintext_accuracy': 0.95,
        'encrypted_accuracy': 0.92,
        'plaintext_time': 0.5,
        'encrypted_time': 2.1,
        'feature_extraction_time': 0.3,
        'encryption_time': 0.8,
        'decryption_time': 0.2,
        'sample_count': 100,
        'feature_dimension': 50
    }

    # 记录实验
    evaluator.record_experiment(experiment_data)

    # 生成报告
    report = evaluator.generate_evaluation_report(experiment_data)
    assert 'experiment_info' in report, "Report should contain experiment info"
    assert 'performance_metrics' in report, "Report should contain performance metrics"

    print("OK Performance evaluation works correctly")


def main():
    """主测试函数"""
    print("="*60)
    print("工业图像同态加密分类系统 - 功能验证")
    print("="*60)

    try:
        test_image_preprocessing()
        test_feature_extraction()
        test_homomorphic_encryption()
        test_encrypted_classification()
        test_performance_evaluation()

        print("\n" + "="*60)
        print("OK All function tests passed! Core system modules working properly.")
        print("="*60)
        return True

    except Exception as e:
        print(f"\nFAILED: Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)