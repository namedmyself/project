"""
单元测试 - 测试后端模块的功能函数
"""
import pytest
import numpy as np
import cv2
import os
from PIL import Image
import tempfile

def test_image_preprocessing_unit():
    """测试图像预处理单元功能"""
    from backend.modules.image_preprocess import preprocess_image

    # 创建测试图像
    test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

    # 测试预处理功能
    processed = preprocess_image(test_image)

    assert processed.shape == (224, 224, 3)  # 检查尺寸
    assert processed.dtype == np.float32  # 检查数据类型
    assert processed.max() <= 1.0 and processed.min() >= 0.0  # 检查归一化


def test_feature_extraction_unit():
    """测试特征提取单元功能"""
    from backend.modules.feature_extraction import extract_features

    # 创建测试图像
    test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

    # 测试不同特征提取方法
    features_hog = extract_features(test_image, method='hog')
    features_sift = extract_features(test_image, method='sift')

    # 检查特征向量的基本属性
    assert isinstance(features_hog, np.ndarray)
    assert isinstance(features_sift, np.ndarray)
    assert len(features_hog) > 0
    assert len(features_sift) > 0


def test_homomorphic_encryption_unit():
    """测试同态加密单元功能"""
    from backend.modules.homomorphic_encryption import HomomorphicEncryption

    he = HomomorphicEncryption(scheme='ckks')

    # 测试密钥生成
    public_key, secret_key = he.generate_keys()
    assert public_key is not None
    assert secret_key is not None

    # 测试加密解密
    test_data = [1.0, 2.0, 3.0]
    encrypted = he.encrypt(test_data, public_key)
    decrypted = he.decrypt(encrypted, secret_key)

    # 检查加密解密结果（允许微小误差）
    for orig, dec in zip(test_data, decrypted):
        assert abs(orig - dec) < 0.01


def test_encrypted_classification_unit():
    """测试加密分类单元功能"""
    from backend.modules.encrypted_classification import train_model, predict

    # 创建测试数据
    X_train = [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]
    y_train = [0, 1, 1]
    X_test = [[1.5, 2.5]]

    # 训练模型
    model = train_model(X_train, y_train)

    # 进行预测
    prediction = predict(model, X_test)

    assert len(prediction) == 1
    assert isinstance(prediction[0], (int, np.integer))


def test_user_model_unit():
    """测试用户模型单元功能"""
    from backend.models.user import User
    from werkzeug.security import check_password_hash

    # 创建用户
    user = User('testuser', 'testpass')

    # 检查用户属性
    assert user.username == 'testuser'
    assert user.password != 'testpass'  # 应该被哈希
    assert check_password_hash(user.password, 'testpass')  # 检查密码验证
    assert not check_password_hash(user.password, 'wrongpass')  # 检查错误密码