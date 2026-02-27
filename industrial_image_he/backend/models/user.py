from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime

db = SQLAlchemy()

class User(UserMixin, db.Model):
    """
    用户模型类
    """
    __tablename__ = 'users'

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    create_time = db.Column(db.DateTime, default=datetime.utcnow)

    def __init__(self, username, password):
        """
        初始化用户对象
        :param username: 用户名
        :param password: 明文密码
        """
        self.username = username
        # 使用哈希加密存储密码
        self.password = generate_password_hash(password)

    def check_password(self, password):
        """
        验证密码是否正确
        :param password: 待验证的明文密码
        :return: 验证结果，正确返回True，否则返回False
        """
        return check_password_hash(self.password, password)

    def __repr__(self):
        return f'<User {self.username}>'