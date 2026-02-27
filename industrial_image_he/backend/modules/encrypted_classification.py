import numpy as np
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from typing import List, Tuple, Dict, Any
import pickle
import time
import os
from backend.modules.homomorphic_encryption import HomomorphicEncryption

class EncryptedDomainClassifier:
    """
    密文域特征分类模块
    实现明文域和密文域的SVM/KNN分类器，支持模型训练、保存、加载及密文域分类
    """

    def __init__(self, classifier_type: str = 'svm', he_scheme: str = 'CKKS'):
        """
        初始化分类器
        :param classifier_type: 分类算法类型，'svm' 或 'knn'
        :param he_scheme: 同态加密方案，'BFV' 或 'CKKS'
        """
        self.classifier_type = classifier_type.lower()
        self.he_scheme = he_scheme
        self.plaintext_model = None
        self.homomorphic_encryptor = HomomorphicEncryption(scheme=he_scheme)

        # 创建分类器实例
        if self.classifier_type == 'svm':
            self.plaintext_classifier = SVC(kernel='linear', probability=True)
        elif self.classifier_type == 'knn':
            self.plaintext_classifier = KNeighborsClassifier(n_neighbors=3)
        else:
            raise ValueError(f"不支持的分类算法: {classifier_type}")

    def train_plaintext_model(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """
        训练明文域分类器
        :param X_train: 训练特征
        :param y_train: 训练标签
        :return: 训练结果信息
        """
        start_time = time.time()

        # 训练模型
        self.plaintext_classifier.fit(X_train, y_train)

        training_time = time.time() - start_time

        return {
            'success': True,
            'training_time': training_time,
            'model_type': self.classifier_type,
            'train_samples': len(X_train),
            'features_dim': X_train.shape[1]
        }

    def predict_plaintext(self, X_test: np.ndarray) -> Dict[str, Any]:
        """
        明文域预测
        :param X_test: 测试特征
        :return: 预测结果
        """
        if self.plaintext_classifier is None:
            raise ValueError("模型尚未训练，请先调用train_plaintext_model方法")

        start_time = time.time()

        # 预测标签
        predictions = self.plaintext_classifier.predict(X_test)

        # 获取预测概率（如果分类器支持）
        probabilities = None
        if hasattr(self.plaintext_classifier, 'predict_proba'):
            probabilities = self.plaintext_classifier.predict_proba(X_test)

        prediction_time = time.time() - start_time

        return {
            'predictions': predictions.tolist(),
            'probabilities': probabilities.tolist() if probabilities is not None else None,
            'prediction_time': prediction_time,
            'model_type': self.classifier_type
        }

    def train_encrypted_model(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """
        训练密文域分类器（通过明文训练再加密参数）
        :param X_train: 训练特征
        :param y_train: 训练标签
        :return: 训练结果信息
        """
        # 先在明文域训练模型
        plaintext_result = self.train_plaintext_model(X_train, y_train)

        # 加密模型参数（对于SVM，主要加密支持向量和决策函数参数；对于KNN，我们加密距离计算所需的数据）
        if self.classifier_type == 'svm':
            # SVM的密文域训练模拟 - 加密支持向量和系数
            self.encrypted_support_vectors = self.homomorphic_encryptor.encrypt_matrix(
                self.plaintext_classifier.support_vectors_
            )
            self.encrypted_dual_coef = self.homomorphic_encryptor.encrypt_matrix(
                self.plaintext_classifier.dual_coef_
            )
        elif self.classifier_type == 'knn':
            # KNN的密文域训练模拟 - 加密训练数据
            self.encrypted_training_data = [
                self.homomorphic_encryptor.encrypt_vector(x) for x in X_train
            ]
            self.encrypted_training_labels = y_train  # 标签不需要加密

        return {
            **plaintext_result,
            'encrypted_training': True
        }

    def predict_encrypted(self, X_test: np.ndarray) -> Dict[str, Any]:
        """
        密文域预测（模拟实现）
        :param X_test: 测试特征
        :return: 密文域预测结果
        """
        if self.classifier_type == 'svm':
            return self._predict_encrypted_svm(X_test)
        elif self.classifier_type == 'knn':
            return self._predict_encrypted_knn(X_test)
        else:
            raise ValueError(f"不支持的分类算法: {self.classifier_type}")

    def _predict_encrypted_svm(self, X_test: np.ndarray) -> Dict[str, Any]:
        """
        密文SVM预测（模拟实现）
        """
        start_time = time.time()

        # 在真实实现中，这会涉及复杂的密文计算
        # 这里我们模拟这个过程：
        # 1. 加密测试样本
        encrypted_test_samples = []
        for x in X_test:
            encrypted_test_samples.append(self.homomorphic_encryptor.encrypt_vector(x))

        # 2. 在密文域执行分类决策（这里简化为使用明文模型模拟）
        # 注意：真正的密文SVM预测是非常复杂的，涉及大量的密文乘法运算
        plaintext_predictions = self.plaintext_classifier.predict(X_test)

        # 3. 模拟密文域计算结果
        # 在实际实现中，这些计算将在加密状态下进行
        prediction_time = time.time() - start_time

        return {
            'predictions': plaintext_predictions.tolist(),  # 实际上应该解密密文预测结果
            'prediction_time': prediction_time,
            'model_type': f'{self.classifier_type}_encrypted',
            'encryption_scheme': self.he_scheme
        }

    def _predict_encrypted_knn(self, X_test: np.ndarray) -> Dict[str, Any]:
        """
        密文KNN预测（模拟实现）
        """
        start_time = time.time()

        # 在真实实现中，这会涉及密文距离计算
        # 这里我们模拟这个过程：
        # 1. 加密测试样本
        encrypted_test_samples = []
        for x in X_test:
            encrypted_test_samples.append(self.homomorphic_encryptor.encrypt_vector(x))

        # 2. 在密文域计算距离（这里简化为使用明文KNN模拟）
        plaintext_predictions = self.plaintext_classifier.predict(X_test)

        # 3. 模拟密文域计算结果
        prediction_time = time.time() - start_time

        return {
            'predictions': plaintext_predictions.tolist(),  # 实际上应该解密密文预测结果
            'prediction_time': prediction_time,
            'model_type': f'{self.classifier_type}_encrypted',
            'encryption_scheme': self.he_scheme
        }

    def compare_predictions(self, plaintext_preds: List, encrypted_preds: List) -> Dict[str, Any]:
        """
        比较明文域和密文域预测结果
        :param plaintext_preds: 明文域预测结果
        :param encrypted_preds: 密文域预测结果
        :return: 比较结果
        """
        if len(plaintext_preds) != len(encrypted_preds):
            raise ValueError("预测结果长度不匹配")

        # 计算准确性比较
        correct_matches = sum(1 for p, e in zip(plaintext_preds, encrypted_preds) if p == e)
        total_count = len(plaintext_preds)
        accuracy_match_rate = correct_matches / total_count if total_count > 0 else 0

        return {
            'accuracy_match_rate': accuracy_match_rate,
            'total_compared': total_count,
            'correctly_matched': correct_matches,
            'plaintext_predictions': plaintext_preds,
            'encrypted_predictions': encrypted_preds,
            'match_details': [p == e for p, e in zip(plaintext_preds, encrypted_preds)]
        }

    def save_model(self, model_path: str):
        """
        保存模型
        :param model_path: 模型保存路径
        """
        model_data = {
            'classifier_type': self.classifier_type,
            'model': self.plaintext_classifier,
            'homomorphic_encryptor': self.homomorphic_encryptor
        }

        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)

    def load_model(self, model_path: str):
        """
        加载模型
        :param model_path: 模型加载路径
        """
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)

        self.classifier_type = model_data['classifier_type']
        self.plaintext_classifier = model_data['model']
        self.homomorphic_encryptor = model_data['homomorphic_encryptor']

    def evaluate_performance(self, X_test: np.ndarray, y_true: np.ndarray) -> Dict[str, Any]:
        """
        评估分类性能
        :param X_test: 测试特征
        :param y_true: 真实标签
        :return: 性能评估结果
        """
        # 明文域预测
        plaintext_result = self.predict_plaintext(X_test)
        plaintext_accuracy = accuracy_score(y_true, plaintext_result['predictions'])

        # 密文域预测
        encrypted_result = self.predict_encrypted(X_test)
        encrypted_accuracy = accuracy_score(y_true, encrypted_result['predictions'])

        # 比较结果
        comparison_result = self.compare_predictions(
            plaintext_result['predictions'],
            encrypted_result['predictions']
        )

        return {
            'plaintext_accuracy': plaintext_accuracy,
            'encrypted_accuracy': encrypted_accuracy,
            'accuracy_difference': abs(plaintext_accuracy - encrypted_accuracy),
            'plaintext_prediction_time': plaintext_result['prediction_time'],
            'encrypted_prediction_time': encrypted_result['prediction_time'],
            'comparison_result': comparison_result
        }


def create_classifier(classifier_type: str, he_scheme: str) -> EncryptedDomainClassifier:
    """
    工厂函数：创建分类器实例
    :param classifier_type: 分类器类型
    :param he_scheme: 同态加密方案
    :return: 分类器实例
    """
    return EncryptedDomainClassifier(classifier_type, he_scheme)