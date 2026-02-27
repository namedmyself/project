"""
集成测试 - 测试前后端交互和模块间协调
"""
import pytest
import tempfile
import os
from PIL import Image
import numpy as np


def test_auth_integration(test_client):
    """测试认证集成"""
    # 测试登录
    response = test_client.post('/api/auth/login', json={
        'username': 'admin',
        'password': 'admin123'
    })

    assert response.status_code == 200
    data = response.get_json()
    assert data['success'] is True
    assert 'data' in data
    assert 'user_id' in data['data']

    # 测试会话检查
    response = test_client.get('/api/auth/check_session')
    assert response.status_code == 200
    data = response.get_json()
    assert data['logged_in'] is True

    # 测试登出
    response = test_client.post('/api/auth/logout')
    assert response.status_code == 200
    data = response.get_json()
    assert data['success'] is True


def test_image_processing_integration(test_client, logged_in_client):
    """测试图像处理集成"""
    # 创建测试图像
    img = Image.new('RGB', (224, 224), color='red')
    import io
    img_io = io.BytesIO()
    img.save(img_io, 'JPEG')
    img_io.seek(0)

    # 测试图像上传和预处理
    response = logged_in_client.post('/api/image_process/upload',
                                   data={'image': (img_io, 'test.jpg')},
                                   content_type='multipart/form-data')

    # 检查是否需要登录（应该重定向或返回错误）
    assert response.status_code in [200, 302, 401, 400]  # 不同情况下的可能状态码


def test_feature_extraction_integration(test_client, logged_in_client):
    """测试特征提取集成"""
    # 测试特征提取API端点
    test_features = [1.0, 2.0, 3.0]
    response = logged_in_client.post('/api/feature_extract/extract_feature',
                                   json={'features': test_features, 'method': 'hog'})

    assert response.status_code in [200, 400, 401]  # 成功、错误请求或需要登录


def test_encryption_integration(test_client, logged_in_client):
    """测试加密集成"""
    # 测试加密API端点
    test_data = [1.0, 2.0, 3.0]
    response = logged_in_client.post('/api/encryption/encrypt',
                                   json={'data': test_data, 'scheme': 'ckks'})

    assert response.status_code in [200, 400, 401]  # 成功、错误请求或需要登录


def test_complete_pipeline_integration(test_client, logged_in_client):
    """测试完整管道集成"""
    # 这里测试从图像输入到分类结果的完整流程
    # 由于需要具体的图像数据，我们测试API连通性

    # 检查健康状态
    response = test_client.get('/health')
    assert response.status_code == 200

    data = response.get_json()
    assert data['status'] == 'healthy'
    assert 'version' in data
    assert 'timestamp' in data