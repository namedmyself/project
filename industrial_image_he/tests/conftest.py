"""
统一测试配置文件
"""
import os
import sys
import pytest
from unittest.mock import patch

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

@pytest.fixture(scope="session")
def test_client():
    """创建测试客户端"""
    import tempfile
    from backend.run import create_app

    # 创建临时数据库用于测试
    db_fd, db_path = tempfile.mkstemp()

    app = create_app({
        'TESTING': True,
        'SQLALCHEMY_DATABASE_URI': f'sqlite:///{db_path}',
        'WTF_CSRF_ENABLED': False
    })

    with app.test_client() as client:
        with app.app_context():
            from backend.database import db
            from backend.utils.auth_utils import init_default_user

            db.create_all()
            init_default_user()  # 创建测试用户
            yield client

    os.close(db_fd)
    os.unlink(db_path)


@pytest.fixture
def logged_in_client(test_client):
    """获取已登录的测试客户端"""
    # 登录测试用户
    test_client.post('/api/auth/login', json={
        'username': 'admin',
        'password': 'admin123'
    })
    return test_client