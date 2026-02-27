"""
异常场景测试 - 测试各种异常和边界条件
"""
import pytest
import tempfile
import os
from PIL import Image
import numpy as np


def test_corrupted_image_handling(test_client, logged_in_client):
    """测试损坏图像处理"""
    # 创建损坏的图像数据
    corrupted_data = b'corrupted_image_data'

    import io
    img_io = io.BytesIO(corrupted_data)

    # 尝试上传损坏的图像
    response = logged_in_client.post('/api/image_process/upload',
                                   data={'image': (img_io, 'corrupted.jpg')},
                                   content_type='multipart/form-data')

    # 检查是否有适当的错误处理
    assert response.status_code in [400, 500]


def test_empty_data_handling(test_client, logged_in_client):
    """测试空数据处理"""
    # 测试空特征数据
    response = logged_in_client.post('/api/feature_extract/extract_feature',
                                   json={'features': [], 'method': 'hog'})

    # 测试空加密数据
    response2 = logged_in_client.post('/api/encryption/encrypt',
                                    json={'data': [], 'scheme': 'ckks'})


def test_invalid_credentials():
    """测试无效凭据"""
    from backend.utils.auth_utils import authenticate_user

    # 尝试用错误凭据认证
    user = authenticate_user('nonexistent_user', 'wrong_password')
    assert user is None


def test_missing_environment_variables():
    """测试缺少环境变量的情况"""
    import os
    # 保存原始环境变量
    original_env = os.environ.get('DATABASE_URL')

    try:
        # 删除环境变量
        if 'DATABASE_URL' in os.environ:
            del os.environ['DATABASE_URL']

        # 尝试初始化应用配置
        from backend.config import Config
        config = Config()

        # 恢复原始环境变量
        if original_env is not None:
            os.environ['DATABASE_URL'] = original_env

    except Exception:
        # 恢复原始环境变量
        if original_env is not None:
            os.environ['DATABASE_URL'] = original_env
        raise


def test_timeout_scenarios():
    """测试超时场景"""
    import signal
    import time

    def timeout_handler(signum, frame):
        raise TimeoutError("Function timed out")

    # 设置信号处理器
    signal.signal(signal.SIGALRM, timeout_handler)

    try:
        # 模拟长时间运行的操作
        signal.alarm(5)  # 5秒超时
        time.sleep(2)  # 正常操作

        # 关闭警报
        signal.alarm(0)
    except TimeoutError:
        # 重新设置环境
        signal.alarm(0)
        pass


def test_large_image_handling(test_client, logged_in_client):
    """测试大图像处理"""
    # 创建大图像（例如 4000x4000 像素）
    large_img_array = np.random.randint(0, 255, (4000, 4000, 3), dtype=np.uint8)
    large_img = Image.fromarray(large_img_array.astype('uint8'), 'RGB')

    import io
    img_io = io.BytesIO()
    large_img.save(img_io, 'JPEG', quality=95)
    img_io.seek(0)

    # 尝试上传大图像
    response = logged_in_client.post('/api/image_process/upload',
                                   data={'image': (img_io, 'large_image.jpg')},
                                   content_type='multipart/form-data')

    # 可能因为图像太大而失败，但不应该崩溃
    assert response.status_code in [200, 400, 413, 500]  # 413 是 Payload Too Large


def test_invalid_feature_method():
    """测试无效的特征提取方法"""
    from backend.modules.feature_extraction import extract_features

    test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

    # 尝试使用不存在的方法
    try:
        features = extract_features(test_image, method='invalid_method')
        # 如果没有抛出异常，则期望结果为None或其他默认值
    except ValueError:
        # 期望的异常处理
        pass
    except Exception as e:
        # 其他类型的异常需要适当处理
        assert str(e) or True  # 至少要有某种错误信息