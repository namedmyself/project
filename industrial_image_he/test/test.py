import unittest
import numpy as np
import os
import sys
import tempfile
from unittest.mock import patch, MagicMock

# 添加项目路径以便导入模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from backend.modules.image_preprocess import ImagePreprocessor, batch_preprocess_from_folder
from backend.modules.feature_extraction import FeatureExtractor
from backend.modules.homomorphic_encryption import HomomorphicEncryption
from backend.modules.encrypted_classification import EncryptedDomainClassifier
from backend.modules.performance_evaluation import PerformanceEvaluator


class TestImagePreprocessor(unittest.TestCase):
    """测试图像预处理模块"""

    def setUp(self):
        """设置测试环境"""
        self.preprocessor = ImagePreprocessor(target_size=(224, 224), grayscale=True)

    def test_initialization(self):
        """测试初始化"""
        self.assertEqual(self.preprocessor.target_size, (224, 224))
        self.assertTrue(self.preprocessor.grayscale)

    def test_preprocess_single_image(self):
        """测试单张图像预处理"""
        # 创建一个随机图像
        image = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)

        processed = self.preprocessor.preprocess_single_image(image)

        # 验证输出尺寸
        self.assertEqual(processed.shape, (224, 224, 1))
        # 验证像素值范围
        self.assertTrue(np.all(processed >= 0) and np.all(processed <= 1))


class TestFeatureExtractor(unittest.TestCase):
    """测试特征提取模块"""

    def setUp(self):
        """设置测试环境"""
        self.hog_extractor = FeatureExtractor(feature_type='hog', pca_dimension=50)
        self.sift_extractor = FeatureExtractor(feature_type='sift', pca_dimension=50)
        self.mobilenet_extractor = FeatureExtractor(feature_type='mobilenet', pca_dimension=50)

    def test_initialization(self):
        """测试初始化"""
        self.assertEqual(self.hog_extractor.feature_type, 'hog')
        self.assertEqual(self.hog_extractor.pca_dimension, 50)

    def test_extract_hog_features(self):
        """测试HOG特征提取"""
        image = np.random.rand(224, 224, 1).astype(np.float32)
        features = self.hog_extractor.extract_hog_features(image)

        # HOG特征的维度取决于窗口大小等参数
        self.assertIsInstance(features, np.ndarray)
        self.assertGreater(len(features), 0)

    def test_extract_sift_features(self):
        """测试SIFT特征提取"""
        image = (np.random.rand(224, 224) * 255).astype(np.uint8)
        features = self.sift_extractor.extract_sift_features(image)

        # SIFT特征通常是128维，如果没有关键点则为0维向量
        self.assertIsInstance(features, np.ndarray)
        self.assertGreaterEqual(len(features), 0)

    def test_fit_and_apply_pca(self):
        """测试PCA拟合和应用"""
        # 创建一些示例特征
        features_list = [
            np.random.rand(100),
            np.random.rand(100),
            np.random.rand(100)
        ]

        self.hog_extractor.fit_pca(features_list)

        # 应用PCA
        sample_features = np.random.rand(100)
        reduced_features = self.hog_extractor.apply_pca(sample_features)

        self.assertEqual(len(reduced_features), 50)  # PCA维度


class TestHomomorphicEncryption(unittest.TestCase):
    """测试同态加密模块"""

    def setUp(self):
        """设置测试环境"""
        self.bfv_he = HomomorphicEncryption(scheme='BFV', poly_mod_degree=4096)
        self.ckks_he = HomomorphicEncryption(scheme='CKKS', poly_mod_degree=4096)

    def test_initialization(self):
        """测试初始化"""
        self.assertIsNotNone(self.bfv_he.context)
        self.assertIsNotNone(self.ckks_he.context)
        self.assertEqual(self.bfv_he.scheme, 'BFV')

    def test_encrypt_decrypt_bfv(self):
        """测试BFV加密解密"""
        vector = [1, 2, 3, 4, 5]
        encrypted = self.bfv_he.encrypt_vector(vector)
        decrypted = self.bfv_he.decrypt_vector(encrypted)

        # 由于BFV处理整数，可能存在精度损失
        for orig, dec in zip(vector, decrypted):
            self.assertAlmostEqual(orig, dec, places=0)  # 允许整数精度

    def test_encrypt_decrypt_ckks(self):
        """测试CKKS加密解密"""
        vector = [1.1, 2.2, 3.3, 4.4, 5.5]
        encrypted = self.ckks_he.encrypt_vector(vector)
        decrypted = self.ckks_he.decrypt_vector(encrypted)

        for orig, dec in zip(vector, decrypted):
            self.assertAlmostEqual(orig, dec, places=1)  # 允许一定精度损失

    def test_basic_operations(self):
        """测试基本运算"""
        vector1 = [1.0, 2.0, 3.0]
        vector2 = [4.0, 5.0, 6.0]

        enc1 = self.ckks_he.encrypt_vector(vector1)
        enc2 = self.ckks_he.encrypt_vector(vector2)

        # 测试加法
        result_add = self.ckks_he.add_vectors(enc1, enc2)
        decrypted_add = self.ckks_he.decrypt_vector(result_add)

        expected_add = [a + b for a, b in zip(vector1, vector2)]
        for exp, act in zip(expected_add, decrypted_add):
            self.assertAlmostEqual(exp, act, places=1)

        # 测试乘法
        result_mul = self.ckks_he.multiply_vectors(enc1, enc2)
        decrypted_mul = self.ckks_he.decrypt_vector(result_mul)

        expected_mul = [a * b for a, b in zip(vector1, vector2)]
        for exp, act in zip(expected_mul, decrypted_mul):
            self.assertAlmostEqual(exp, act, places=1)


class TestEncryptedDomainClassifier(unittest.TestCase):
    """测试加密域分类器"""

    def setUp(self):
        """设置测试环境"""
        self.svm_classifier = EncryptedDomainClassifier(classifier_type='svm', he_scheme='CKKS')
        self.knn_classifier = EncryptedDomainClassifier(classifier_type='knn', he_scheme='CKKS')

    def test_initialization(self):
        """测试初始化"""
        self.assertEqual(self.svm_classifier.classifier_type, 'svm')
        self.assertEqual(self.svm_classifier.he_scheme, 'CKKS')

    def test_train_predict_plaintext(self):
        """测试明文域训练和预测"""
        # 创建简单的训练数据
        X_train = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
        y_train = np.array([0, 0, 1, 1])

        # 训练模型
        train_result = self.svm_classifier.train_plaintext_model(X_train, y_train)
        self.assertTrue(train_result['success'])

        # 预测
        X_test = np.array([[1.5, 2.5], [3.5, 4.5]])
        pred_result = self.svm_classifier.predict_plaintext(X_test)

        self.assertIn('predictions', pred_result)
        self.assertEqual(len(pred_result['predictions']), 2)


class TestPerformanceEvaluator(unittest.TestCase):
    """测试性能评估模块"""

    def setUp(self):
        """设置测试环境"""
        # 使用临时数据库文件
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        self.temp_db.close()
        self.evaluator = PerformanceEvaluator(db_path=self.temp_db.name)

    def tearDown(self):
        """清理测试环境"""
        os.unlink(self.temp_db.name)

    def test_record_and_get_experiments(self):
        """测试记录和获取实验数据"""
        experiment_data = {
            'feature_type': 'hog',
            'classifier_type': 'svm',
            'he_scheme': 'CKKS',
            'pca_dimension': 100,
            'plaintext_accuracy': 0.95,
            'encrypted_accuracy': 0.92,
            'plaintext_time': 1.5,
            'encrypted_time': 5.2,
            'feature_extraction_time': 0.8,
            'encryption_time': 2.1,
            'decryption_time': 0.5,
            'sample_count': 100,
            'feature_dimension': 50
        }

        # 记录实验
        self.evaluator.record_experiment(experiment_data)

        # 获取实验历史
        history = self.evaluator.get_experiment_history()

        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]['feature_type'], 'hog')
        self.assertEqual(history[0]['plaintext_accuracy'], 0.95)

    def test_calculate_metrics(self):
        """测试指标计算"""
        y_true = [0, 1, 1, 0, 1, 0]
        y_pred = [0, 1, 0, 0, 1, 1]

        metrics = self.evaluator.calculate_metrics(y_true, y_pred)

        self.assertIn('accuracy', metrics)
        self.assertIn('precision', metrics)
        self.assertIn('recall', metrics)
        self.assertIn('f1_score', metrics)

    def test_generate_evaluation_report(self):
        """测试评估报告生成"""
        experiment_data = {
            'feature_type': 'sift',
            'classifier_type': 'knn',
            'he_scheme': 'BFV',
            'plaintext_accuracy': 0.88,
            'encrypted_accuracy': 0.85,
            'plaintext_time': 1.2,
            'encrypted_time': 4.8,
            'feature_extraction_time': 0.7,
            'encryption_time': 1.9,
            'decryption_time': 0.4,
            'sample_count': 200,
            'feature_dimension': 80
        }

        report = self.evaluator.generate_evaluation_report(experiment_data)

        self.assertIn('experiment_info', report)
        self.assertIn('performance_metrics', report)
        self.assertIn('privacy_analysis', report)
        self.assertIn('recommendations', report)


def run_all_tests():
    """运行所有测试"""
    # 创建测试套件
    loader = unittest.TestLoader()

    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestImagePreprocessor))
    suite.addTests(loader.loadTestsFromTestCase(TestFeatureExtractor))
    suite.addTests(loader.loadTestsFromTestCase(TestHomomorphicEncryption))
    suite.addTests(loader.loadTestsFromTestCase(TestEncryptedDomainClassifier))
    suite.addTests(loader.loadTestsFromTestCase(TestPerformanceEvaluator))

    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result.wasSuccessful()


if __name__ == '__main__':
    print("开始运行工业图像同态加密分类系统测试...")
    success = run_all_tests()

    if success:
        print("\n所有测试通过！✅")
    else:
        print("\n部分测试失败！❌")
        sys.exit(1)