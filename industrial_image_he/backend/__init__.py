from flask import Flask
from flask_cors import CORS
from flask_login import LoginManager
from backend.config import Config
from backend.models.user import db
from backend.utils.auth_utils import login_manager, init_default_user

def create_app(config_class=None):
    """
    创建Flask应用工厂函数
    """
    app = Flask(__name__)

    if config_class:
        app.config.from_object(config_class)
    else:
        app.config.from_object(Config)

    # 初始化扩展
    db.init_app(app)
    login_manager.init_app(app)
    CORS(app)  # 启用CORS支持

    # 在应用上下文中创建数据库表
    with app.app_context():
        db.create_all()
        init_default_user()  # 初始化默认用户

    return app