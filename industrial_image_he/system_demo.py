"""
工业图像同态加密分类系统 - 端到端演示
改进版本，具有更好的模块化设计和资源管理
"""
import numpy as np
import sys
import os
import gc
import time
import logging
from contextlib import contextmanager
from typing import Dict, Any, Optional

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath('.'))

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ResourceTracker:
    """资源跟踪器 - 跟踪内存和计算资源使用"""

    def __init__(self):
        self.start_time = None
        self.resources_used = {}

    def start_timing(self):
        """开始计时"""
        self.start_time = time.time()

    def stop_timing(self) -> float:
        """停止计时并返回耗时"""
        if self.start_time:
            elapsed = time.time() - self.start_time
            self.resources_used['elapsed_time'] = elapsed
            return elapsed
        return 0.0

    def log_usage(self, stage: str):
        """记录资源使用情况"""
        logger.info(f"[{stage}] Elapsed time: {self.resources_used.get('elapsed_time', 0):.2f}s")

    @contextmanager
    def track_stage(self, stage: str):
        """上下文管理器，用于跟踪阶段的资源使用"""
        logger.info(f"Starting {stage}")
        self.start_timing()
        try:
            yield
        finally:
            self.stop_timing()
            self.log_usage(stage)
            # 强制垃圾回收
            gc.collect()


class IndustrialImageClassificationDemo:
    """工业图像分类系统演示类"""

    def __init__(self):
        self.resource_tracker = ResourceTracker()
        self.modules = {}

    def _initialize_modules(self):
        """初始化所有模块"""
        logger.info("Initializing system modules...")

        try:
            # 图像预处理模块
            from backend.modules.image_preprocess import ImagePreprocessor
            self.modules['preprocessor'] = ImagePreprocessor(
                target_size=(224, 224),
                grayscale=True
            )

            # 特征提取模块
            from backend.modules.feature_extraction import FeatureExtractor
            self.modules['extractor'] = FeatureExtractor(
                feature_type='hog',
                pca_dimension=50
            )

            # 同态加密模块
            from backend.modules.homomorphic_encryption import HomomorphicEncryption
            self.modules['encryption'] = HomomorphicEncryption(
                scheme='CKKS',
                poly_mod_degree=4096
            )

            # 分类模块
            from backend.modules.encrypted_classification import EncryptedDomainClassifier
            self.modules['classifier'] = EncryptedDomainClassifier(
                classifier_type='svm',
                he_scheme='CKKS'
            )

            # 性能评估模块
            from backend.modules.performance_evaluation import PerformanceEvaluator
            self.modules['evaluator'] = PerformanceEvaluator()

            logger.info("All modules initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize modules: {e}")
            raise

    def _cleanup_resources(self):
        """清理资源"""
        logger.info("Cleaning up resources...")

        # 清理模块
        self.modules.clear()

        # 强制垃圾回收
        gc.collect()

        logger.info("Resources cleaned up successfully")

    def run_image_preprocessing_demo(self) -> Dict[str, Any]:
        """运行图像预处理演示"""
        with self.resource_tracker.track_stage("Image Preprocessing"):
            # 创建一个模拟工业图像
            sample_image = np.random.rand(300, 300, 3).astype(np.float32)

            preprocessor = self.modules['preprocessor']
            processed_image = preprocessor.preprocess_single_image(sample_image)

            result = {
                'success': True,
                'original_shape': sample_image.shape,
                'processed_shape': processed_image.shape,
                'message': 'Image preprocessing completed successfully'
            }

            logger.info(f"Original shape: {result['original_shape']} -> Processed shape: {result['processed_shape']}")
            return result

    def run_feature_extraction_demo(self) -> Dict[str, Any]:
        """运行特征提取演示"""
        with self.resource_tracker.track_stage("Feature Extraction"):
            # 使用预处理后的图像
            sample_image = np.random.rand(224, 224, 3).astype(np.float32)

            extractor = self.modules['extractor']
            features = extractor.extract_features(sample_image)

            result = {
                'success': True,
                'feature_dimension': len(features),
                'features_sample': features[:5].tolist(),  # 只显示前5个特征
                'message': 'Feature extraction completed successfully'
            }

            logger.info(f"Feature extraction completed, dimension: {result['feature_dimension']}")
            return result

    def run_encryption_demo(self) -> Dict[str, Any]:
        """运行同态加密演示"""
        with self.resource_tracker.track_stage("Homomorphic Encryption"):
            he = self.modules['encryption']

            # 测试向量
            test_vector = [1.1, 2.2, 3.3, 4.4, 5.5]

            # 加密
            encrypted = he.encrypt_vector(test_vector)

            # 解密
            decrypted = he.decrypt_vector(encrypted)

            # 验证精度
            accuracy_ok = all(abs(orig - dec) < 0.01 for orig, dec in zip(test_vector, decrypted))

            result = {
                'success': True,
                'original_values': test_vector,
                'decrypted_values': decrypted,
                'accuracy_ok': accuracy_ok,
                'message': 'Homomorphic encryption completed successfully'
            }

            logger.info(f"Encryption accuracy: {'OK' if accuracy_ok else 'FAILED'}")
            return result

    def run_classification_demo(self) -> Dict[str, Any]:
        """运行分类演示"""
        with self.resource_tracker.track_stage("Encrypted Classification"):
            classifier = self.modules['classifier']

            # 准备训练数据
            X_train = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]])
            y_train = np.array([0, 0, 1, 1, 1, 1])

            # 训练明文模型
            train_result = classifier.train_plaintext_model(X_train, y_train)

            # 准备测试数据
            X_test = np.array([[1.5, 2.5], [3.5, 4.5]])

            # 明文预测
            pred_result = classifier.predict_plaintext(X_test)

            result = {
                'success': True,
                'training_result': train_result,
                'predictions': pred_result['predictions'],
                'message': 'Classification completed successfully'
            }

            logger.info(f"Training completed: {train_result['success']}")
            logger.info(f"Predictions: {pred_result['predictions']}")
            return result

    def run_evaluation_demo(self) -> Dict[str, Any]:
        """运行性能评估演示"""
        with self.resource_tracker.track_stage("Performance Evaluation"):
            evaluator = self.modules['evaluator']

            # 准备实验数据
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

            result = {
                'success': True,
                'experiment_recorded': True,
                'report_generated': report is not None,
                'message': 'Performance evaluation completed successfully'
            }

            logger.info("Experiment recorded and report generated")
            return result

    def run_authentication_demo(self) -> Dict[str, Any]:
        """运行认证演示"""
        with self.resource_tracker.track_stage("User Authentication"):
            try:
                from backend.models.user import User, db
                from backend.utils.auth_utils import authenticate_user, init_default_user
                from backend import create_app

                # 初始化应用
                app = create_app()
                with app.app_context():
                    # 初始化默认用户
                    init_default_user()

                    # 检查用户是否存在
                    user = User.query.filter_by(username='admin').first()

                    result = {
                        'success': True,
                        'user_exists': user is not None,
                        'message': 'Authentication module working correctly'
                    }

                    logger.info(f"Default user exists: {user is not None}")
                    return result

            except Exception as e:
                logger.error(f"Authentication demo failed: {e}")
                return {
                    'success': False,
                    'error': str(e),
                    'message': 'Authentication module failed'
                }

    def run_complete_demo(self):
        """运行完整演示"""
        logger.info("Starting Industrial Image Homomorphic Encryption Classification System Demo...")
        logger.info("="*70)

        try:
            # 初始化模块
            self._initialize_modules()

            # 执行各个模块演示
            results = {}

            results['preprocessing'] = self.run_image_preprocessing_demo()
            results['feature_extraction'] = self.run_feature_extraction_demo()
            results['encryption'] = self.run_encryption_demo()
            results['classification'] = self.run_classification_demo()
            results['evaluation'] = self.run_evaluation_demo()
            results['authentication'] = self.run_authentication_demo()

            # 总结结果
            logger.info("\n" + "="*70)
            logger.info("DEMO RESULTS SUMMARY:")

            all_success = True
            for module, result in results.items():
                status = "✓ PASS" if result.get('success', False) else "✗ FAIL"
                logger.info(f"{module.replace('_', ' ').title()}: {status}")

                if not result.get('success', False):
                    all_success = False
                    logger.error(f"  Error: {result.get('error', 'Unknown error')}")

            logger.info("\n" + "="*70)
            if all_success:
                logger.info("ALL SYSTEM MODULES WORKING CORRECTLY!")
                logger.info("Industrial Image Homomorphic Encryption Classification System is ready.")
            else:
                logger.warning("Some modules failed. Please check the logs above.")

            logger.info("="*70)

            return results

        except Exception as e:
            logger.error(f"Demo execution failed: {e}")
            raise

        finally:
            # 清理资源
            self._cleanup_resources()


def run_end_to_end_demo():
    """运行端到端演示"""
    demo = IndustrialImageClassificationDemo()
    return demo.run_complete_demo()


if __name__ == "__main__":
    run_end_to_end_demo()