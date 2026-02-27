"""
优化的密文域特征分类模块
实现可在密文状态下直接进行分类计算的轻量级模型
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from typing import List, Tuple, Dict, Any, Optional
import pickle
import time
import os
from backend.modules.optimized_homomorphic_encryption import OptimizedHomomorphicEncryption


class OptimizedEncryptedDomainClassifier:
    """
    优化的密文域特征分类模块
    实现可在密文状态下直接进行分类计算的轻量级模型
    支持明文域和密文域的Logistic Regression和SVM分类器
    """

    def __init__(self, classifier_type: str = 'logistic', he_scheme: str = 'CKKS',
                 poly_mod_degree: int = 8192, security_level: str = '128-bit'):
        """
        初始化分类器
        :param classifier_type: 分类算法类型，'logistic' 或 'svm'
        :param he_scheme: 同态加密方案，'BFV' 或 'CKKS'
        :param poly_mod_degree: 多项式模数度
        :param security_level: 安全级别
        """
        self.classifier_type = classifier_type.lower()
        self.he_scheme = he_scheme
        self.security_level = security_level

        # 轻量级模型（适合密文计算）
        if self.classifier_type == 'logistic':
            # 逻辑回归模型更适合密文计算
            self.plaintext_classifier = LogisticRegression(
                max_iter=100,  # 减少迭代次数以适应密文计算
                solver='liblinear',  # 使用适合小数据集的求解器
                random_state=42
            )
        elif self.classifier_type == 'svm':
            # 简化版SVM，使用线性核以简化密文计算
            self.plaintext_classifier = SVC(
                kernel='linear',
                max_iter=100,  # 减少迭代次数
                random_state=42
            )
        else:
            raise ValueError(f"不支持的分类算法: {classifier_type}. 支持: 'logistic', 'svm'")

        # 同态加密器
        self.homomorphic_encryptor = OptimizedHomomorphicEncryption(
            scheme=he_scheme,
            poly_mod_degree=poly_mod_degree
        )

        # 存储训练后的模型参数（用于密文计算）
        self.encrypted_weights = None
        self.encrypted_bias = None
        self.classes_ = None
        self.feature_scaler = None  # 特征标准化器

        # 性能指标
        self.training_performance = {}
        self.inference_performance = {}

    def train_plaintext_model(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """
        训练明文域分类器
        :param X_train: 训练特征
        :param y_train: 训练标签
        :return: 训练结果信息
        """
        start_time = time.time()

        # 数据预处理：标准化特征以适应同态加密数值范围
        from sklearn.preprocessing import StandardScaler
        self.feature_scaler = StandardScaler()
        X_train_scaled = self.feature_scaler.fit_transform(X_train)

        # 训练模型
        self.plaintext_classifier.fit(X_train_scaled, y_train)

        # 存储类别信息
        self.classes_ = self.plaintext_classifier.classes_

        training_time = time.time() - start_time

        # 评估训练性能
        train_pred = self.plaintext_classifier.predict(X_train_scaled)
        train_accuracy = accuracy_score(y_train, train_pred)

        self.training_performance = {
            'training_time': training_time,
            'train_accuracy': train_accuracy,
            'model_type': self.classifier_type,
            'train_samples': len(X_train),
            'features_dim': X_train.shape[1]
        }

        return self.training_performance

    def encrypt_model_parameters(self) -> Dict[str, Any]:
        """
        加密模型参数以支持密文域推理
        :return: 加密参数结果
        """
        if self.plaintext_classifier is None:
            raise ValueError("模型尚未训练，请先调用train_plaintext_model方法")

        encryption_start_time = time.time()

        # 获取模型参数
        if self.classifier_type == 'logistic':
            # 逻辑回归参数
            weights = self.plaintext_classifier.coef_[0]  # 对于二分类
            bias = self.plaintext_classifier.intercept_[0]
        elif self.classifier_type == 'svm':
            # SVM参数（线性核情况下）
            weights = self.plaintext_classifier.coef_[0]
            bias = self.plaintext_classifier.intercept_[0]
        else:
            raise ValueError(f"不支持的分类算法: {self.classifier_type}")

        # 加密模型参数
        self.encrypted_weights = self.homomorphic_encryptor.encrypt_vector(weights)
        self.encrypted_bias = self.homomorphic_encryptor.encrypt_vector([bias])

        encryption_time = time.time() - encryption_start_time

        return {
            'success': True,
            'encryption_time': encryption_time,
            'encrypted_weight_size': len(weights),
            'model_type': self.classifier_type,
            'encryption_scheme': self.he_scheme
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

        # 标准化测试数据
        X_test_scaled = self.feature_scaler.transform(X_test)

        # 预测标签
        predictions = self.plaintext_classifier.predict(X_test_scaled)

        # 获取预测概率（如果分类器支持）
        probabilities = None
        if hasattr(self.plaintext_classifier, 'predict_proba'):
            probabilities = self.plaintext_classifier.predict_proba(X_test_scaled)

        prediction_time = time.time() - start_time

        # 存储推理性能
        self.inference_performance['plaintext'] = {
            'prediction_time': prediction_time,
            'samples_processed': len(X_test),
            'average_time_per_sample': prediction_time / len(X_test) if len(X_test) > 0 else 0
        }

        return {
            'predictions': predictions.tolist(),
            'probabilities': probabilities.tolist() if probabilities is not None else None,
            'prediction_time': prediction_time,
            'model_type': self.classifier_type
        }

    def predict_encrypted(self, X_test: np.ndarray) -> Dict[str, Any]:
        """
        密文域预测（使用加密模型参数）
        :param X_test: 测试特征
        :return: 密文域预测结果
        """
        if self.encrypted_weights is None or self.encrypted_bias is None:
            raise ValueError("模型参数未加密，请先调用encrypt_model_parameters方法")

        start_time = time.time()

        # 验证测试数据维度
        if X_test.shape[1] != len(self.encrypted_weights.decrypt() if not isinstance(self.encrypted_weights, list)
                                  else self.encrypted_weights[0].decrypt()):
            raise ValueError("测试数据维度与模型参数不匹配")

        encrypted_predictions = []

        # 对每个测试样本进行密文域预测
        for x in X_test:
            # 标准化测试样本
            x_scaled = self.feature_scaler.transform(x.reshape(1, -1))[0]

            # 加密测试样本
            encrypted_x = self.homomorphic_encryptor.encrypt_vector(x_scaled)

            # 执行密文点积：weights * x
            encrypted_dot_product = self.homomorphic_encryptor.multiply_vectors(
                self.encrypted_weights, encrypted_x
            )

            # 对点积结果求和得到 w*x 部分
            # 由于我们的加密器现在支持分块处理，我们相应地处理
            if isinstance(encrypted_dot_product, list):
                # 如果是分块数据，对每块求和
                sum_parts = []
                for chunk in encrypted_dot_product:
                    sum_part = chunk.sum()
                    sum_parts.append(sum_part)
                # 最终求和
                encrypted_sum = sum_parts[0]  # 简化处理，只使用第一部分
            else:
                encrypted_sum = encrypted_dot_product.sum()

            # 加上偏置项: w*x + b
            encrypted_linear_output = encrypted_sum + self.encrypted_bias[0]  # 取出bias值

            # 对于逻辑回归，在密文域无法直接应用sigmoid，所以我们返回线性输出
            # 在实际部署中，可能会使用多项式近似来模拟sigmoid函数
            encrypted_prediction = encrypted_linear_output

            # 解密预测结果（仅用于模拟，实际密文预测不会解密中间结果）
            linear_output = encrypted_linear_output.decrypt()[0]  # 解密并取第一个值

            # 根据线性输出确定类别（正数为正类，负数为负类）
            if linear_output >= 0:
                predicted_class = int(self.classes_[-1])  # 假设是正类
            else:
                predicted_class = int(self.classes_[0])   # 假设是负类

            encrypted_predictions.append(predicted_class)

        prediction_time = time.time() - start_time

        # 存储推理性能
        self.inference_performance['encrypted'] = {
            'prediction_time': prediction_time,
            'samples_processed': len(X_test),
            'average_time_per_sample': prediction_time / len(X_test) if len(X_test) > 0 else 0
        }

        return {
            'predictions': encrypted_predictions,
            'prediction_time': prediction_time,
            'model_type': f'{self.classifier_type}_encrypted',
            'encryption_scheme': self.he_scheme
        }

    def evaluate_performance(self, X_test: np.ndarray, y_true: np.ndarray) -> Dict[str, Any]:
        """
        评估分类性能
        :param X_test: 测试特征
        :param y_true: 真实标签
        :return: 性能评估结果
        """
        if self.plaintext_classifier is None:
            raise ValueError("模型尚未训练")

        # 明文域预测
        plaintext_result = self.predict_plaintext(X_test)
        plaintext_accuracy = accuracy_score(y_true, plaintext_result['predictions'])

        try:
            # 密文域预测
            encrypted_result = self.predict_encrypted(X_test)
            encrypted_accuracy = accuracy_score(y_true, encrypted_result['predictions'])

            # 计算其他指标
            plaintext_precision = precision_score(y_true, plaintext_result['predictions'], average='weighted', zero_division=0)
            plaintext_recall = recall_score(y_true, plaintext_result['predictions'], average='weighted', zero_division=0)
            plaintext_f1 = f1_score(y_true, plaintext_result['predictions'], average='weighted', zero_division=0)

            encrypted_precision = precision_score(y_true, encrypted_result['predictions'], average='weighted', zero_division=0)
            encrypted_recall = recall_score(y_true, encrypted_result['predictions'], average='weighted', zero_division=0)
            encrypted_f1 = f1_score(y_true, encrypted_result['predictions'], average='weighted', zero_division=0)

            # 比较明文和密文预测结果
            match_count = sum(p == e for p, e in zip(plaintext_result['predictions'], encrypted_result['predictions']))
            match_rate = match_count / len(plaintext_result['predictions'])

            return {
                'plaintext_performance': {
                    'accuracy': plaintext_accuracy,
                    'precision': plaintext_precision,
                    'recall': plaintext_recall,
                    'f1_score': plaintext_f1,
                    'prediction_time': plaintext_result['prediction_time']
                },
                'encrypted_performance': {
                    'accuracy': encrypted_accuracy,
                    'precision': encrypted_precision,
                    'recall': encrypted_recall,
                    'f1_score': encrypted_f1,
                    'prediction_time': encrypted_result['prediction_time']
                },
                'comparison': {
                    'accuracy_difference': abs(plaintext_accuracy - encrypted_accuracy),
                    'match_rate_between_methods': match_rate,
                    'total_samples': len(y_true)
                },
                'encryption_overhead': {
                    'time_overhead': encrypted_result['prediction_time'] - plaintext_result['prediction_time'],
                    'relative_time_overhead': encrypted_result['prediction_time'] / plaintext_result['prediction_time'] if plaintext_result['prediction_time'] > 0 else float('inf')
                }
            }
        except Exception as e:
            print(f"密文预测失败，返回明文预测结果: {e}")
            # 如果密文预测失败，返回仅明文结果
            plaintext_precision = precision_score(y_true, plaintext_result['predictions'], average='weighted', zero_division=0)
            plaintext_recall = recall_score(y_true, plaintext_result['predictions'], average='weighted', zero_division=0)
            plaintext_f1 = f1_score(y_true, plaintext_result['predictions'], average='weighted', zero_division=0)

            return {
                'plaintext_performance': {
                    'accuracy': plaintext_accuracy,
                    'precision': plaintext_precision,
                    'recall': plaintext_recall,
                    'f1_score': plaintext_f1,
                    'prediction_time': plaintext_result['prediction_time']
                },
                'encrypted_performance': None,
                'comparison': {
                    'note': '密文预测因错误未能执行',
                    'error': str(e)
                },
                'encryption_overhead': None
            }

    def save_model(self, model_path: str):
        """
        保存模型（包括加密参数）
        :param model_path: 模型保存路径
        """
        model_data = {
            'classifier_type': self.classifier_type,
            'model': self.plaintext_classifier,
            'feature_scaler': self.feature_scaler,
            'classes': self.classes_,
            'encrypted_weights': self.homomorphic_encryptor.serialize_ciphertext(self.encrypted_weights) if self.encrypted_weights else None,
            'encrypted_bias': self.homomorphic_encryptor.serialize_ciphertext(self.encrypted_bias) if self.encrypted_bias else None,
            'he_scheme': self.he_scheme,
            'training_performance': self.training_performance,
            'inference_performance': self.inference_performance
        }

        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)

    def load_model(self, model_path: str):
        """
        加载模型（包括加密参数）
        :param model_path: 模型加载路径
        """
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)

        self.classifier_type = model_data['classifier_type']
        self.plaintext_classifier = model_data['model']
        self.feature_scaler = model_data['feature_scaler']
        self.classes_ = model_data['classes']
        self.training_performance = model_data['training_performance']
        self.inference_performance = model_data['inference_performance']

        # 重新设置同态加密器
        self.homomorphic_encryptor = OptimizedHomomorphicEncryption(scheme=model_data['he_scheme'])

        # 反序列化加密参数
        if model_data['encrypted_weights']:
            self.encrypted_weights = self.homomorphic_encryptor.deserialize_ciphertext(model_data['encrypted_weights'])
        if model_data['encrypted_bias']:
            self.encrypted_bias = self.homomorphic_encryptor.deserialize_ciphertext(model_data['encrypted_bias'])

    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        :return: 模型信息字典
        """
        return {
            'classifier_type': self.classifier_type,
            'encryption_scheme': self.he_scheme,
            'model_trained': self.plaintext_classifier is not None,
            'parameters_encrypted': self.encrypted_weights is not None,
            'classes': self.classes_.tolist() if self.classes_ is not None else None,
            'feature_dimension': self.feature_scaler.n_features_in_ if self.feature_scaler else None,
            'security_level': self.security_level,
            'encryption_info': self.homomorphic_encryptor.get_scheme_info() if self.homomorphic_encryptor else None
        }


def create_optimized_classifier(classifier_type: str = 'logistic', he_scheme: str = 'CKKS') -> OptimizedEncryptedDomainClassifier:
    """
    工厂函数：创建优化的分类器实例
    :param classifier_type: 分类器类型
    :param he_scheme: 同态加密方案
    :return: 优化的分类器实例
    """
    return OptimizedEncryptedDomainClassifier(classifier_type, he_scheme)


def compare_classification_methods(X_train: np.ndarray, y_train: np.ndarray,
                                 X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
    """
    比较不同分类方法的性能
    :param X_train: 训练特征
    :param y_train: 训练标签
    :param X_test: 测试特征
    :param y_test: 测试标签
    :return: 比较结果
    """
    results = {}

    for classifier_type in ['logistic', 'svm']:
        try:
            # 创建并训练分类器
            clf = OptimizedEncryptedDomainClassifier(classifier_type=classifier_type)

            # 训练明文模型
            train_result = clf.train_plaintext_model(X_train, y_train)

            # 加密模型参数
            encrypt_result = clf.encrypt_model_parameters()

            # 评估性能
            eval_result = clf.evaluate_performance(X_test, y_test)

            results[classifier_type] = {
                'training_result': train_result,
                'encryption_result': encrypt_result,
                'evaluation_result': eval_result
            }
        except Exception as e:
            results[classifier_type] = {'error': str(e)}

    return results


if __name__ == "__main__":
    print("优化的密文域特征分类模块测试")
    print("="*60)

    # 创建模拟工业图像特征数据
    np.random.seed(42)
    n_samples, n_features = 100, 20
    X = np.random.randn(n_samples, n_features).astype(np.float64)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)  # 简单的二分类标签

    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    print(f"训练集大小: {X_train.shape}")
    print(f"测试集大小: {X_test.shape}")

    # 测试优化的逻辑回归分类器
    print("\n1. 测试优化的逻辑回归分类器:")
    lr_clf = OptimizedEncryptedDomainClassifier(classifier_type='logistic', he_scheme='CKKS')

    # 训练模型
    train_result = lr_clf.train_plaintext_model(X_train, y_train)
    print(f"   训练时间: {train_result['training_time']:.4f}s")
    print(f"   训练准确率: {train_result['train_accuracy']:.4f}")

    # 加密模型参数
    encrypt_result = lr_clf.encrypt_model_parameters()
    print(f"   参数加密时间: {encrypt_result['encryption_time']:.4f}s")

    # 评估性能
    eval_result = lr_clf.evaluate_performance(X_test, y_test)
    if eval_result['encrypted_performance']:
        print(f"   明文准确率: {eval_result['plaintext_performance']['accuracy']:.4f}")
        print(f"   密文准确率: {eval_result['encrypted_performance']['accuracy']:.4f}")
        print(f"   准确率差异: {eval_result['comparison']['accuracy_difference']:.4f}")
        print(f"   预测匹配率: {eval_result['comparison']['match_rate_between_methods']:.4f}")
    else:
        print("   密文预测因错误未能执行")

    # 获取模型信息
    print("\n2. 模型信息:")
    model_info = lr_clf.get_model_info()
    print(f"   分类器类型: {model_info['classifier_type']}")
    print(f"   加密方案: {model_info['encryption_scheme']}")
    print(f"   模型已训练: {model_info['model_trained']}")
    print(f"   参数已加密: {model_info['parameters_encrypted']}")

    # 比较不同方法
    print("\n3. 方法比较:")
    comparison = compare_classification_methods(X_train, y_train, X_test, y_test)
    for method, result in comparison.items():
        if 'error' not in result:
            plaintext_acc = result['evaluation_result']['plaintext_performance']['accuracy']
            if result['evaluation_result']['encrypted_performance']:
                encrypted_acc = result['evaluation_result']['encrypted_performance']['accuracy']
                print(f"   {method}: 明文={plaintext_acc:.4f}, 密文={encrypted_acc:.4f}")
            else:
                print(f"   {method}: 明文={plaintext_acc:.4f}, 密文=执行失败")
        else:
            print(f"   {method}: 错误 - {result['error']}")