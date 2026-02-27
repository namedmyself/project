import os
from functools import wraps
from flask import session, jsonify, current_app
from flask_login import LoginManager, current_user
from backend.models.user import User, db
from werkzeug.security import generate_password_hash

login_manager = LoginManager()
login_manager.login_view = 'auth.login'
login_manager.login_message = '请先登录以访问此页面'

@login_manager.user_loader
def load_user(user_id):
    """
    从会话中加载用户对象
    :param user_id: 用户ID
    :return: User对象
    """
    return User.query.get(int(user_id))

def init_default_user():
    """
    初始化默认测试用户
    """
    default_username = 'admin'
    default_password = 'admin123'

    user = User.query.filter_by(username=default_username).first()
    if not user:
        new_user = User(username=default_username, password=default_password)
        db.session.add(new_user)
        db.session.commit()
        print(f"已创建默认用户: {default_username}")

def register_user(username, password):
    """
    注册新用户
    :param username: 用户名
    :param password: 密码
    :return: 注册成功返回User对象，失败返回None
    """
    # 检查用户是否已存在
    existing_user = User.query.filter_by(username=username).first()
    if existing_user:
        return None

    # 创建新用户
    new_user = User(username=username, password=password)
    try:
        db.session.add(new_user)
        db.session.commit()
        return new_user
    except Exception:
        db.session.rollback()
        return None

def login_required(f):
    """
    自定义登录验证装饰器
    :param f: 被装饰的函数
    :return: 包装后的函数
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            return jsonify({
                'success': False,
                'message': '未授权访问，请先登录'
            }), 401
        return f(*args, **kwargs)
    return decorated_function

def authenticate_user(username, password):
    """
    验证用户凭据
    :param username: 用户名
    :param password: 密码
    :return: 验证成功返回User对象，失败返回None
    """
    user = User.query.filter_by(username=username).first()
    if user and user.check_password(password):
        return user
    return None