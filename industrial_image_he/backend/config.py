"""
配置文件 - 支持开发/测试/生产环境
"""
import os
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

class Config:
    """基础配置类"""
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL') or 'sqlite:///app.db'
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # 同态加密配置
    HE_SCHEME = os.environ.get('HE_SCHEME', 'BFV')  # 默认使用BFV方案
    HE_POLY_MOD_DEGREE = int(os.environ.get('HE_POLY_MOD_DEGREE', '4096'))
    HE_COEF_MOD_BIT_SIZES = os.environ.get('HE_COEF_MOD_BIT_SIZES', '27,27,27,54,27,27,27')

    # 特征提取配置
    FEATURE_TYPE = os.environ.get('FEATURE_TYPE', 'hog')  # 默认使用HOG特征
    PCA_DIMENSION = int(os.environ.get('PCA_DIMENSION', '100'))  # PCA降维维度

    # 分类算法配置
    CLASSIFIER_TYPE = os.environ.get('CLASSIFIER_TYPE', 'svm')  # 默认使用SVM

    # 图像预处理配置
    IMAGE_SIZE = tuple(map(int, os.environ.get('IMAGE_SIZE', '224,224').split(',')))  # 图像尺寸
    IMAGE_GRAYSCALE = os.environ.get('IMAGE_GRAYSCALE', 'True').lower() == 'true'  # 是否灰度化

    # 存储路径配置
    SAVED_MODELS_PATH = os.path.join(os.path.dirname(__file__), '..', 'saved_models')
    EXPERIMENT_DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'experiment_data')
    DATABASE_PATH = os.path.join(os.path.dirname(__file__), '..', 'database')

    # 文件上传配置
    MAX_CONTENT_LENGTH = int(os.environ.get('MAX_CONTENT_LENGTH', '16777216'))  # 16MB
    UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), '..', 'uploads')

    # 日志配置
    LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')

    # 环境标识
    ENVIRONMENT = os.environ.get('FLASK_ENV', 'development')

    # 创建必要目录
    os.makedirs(SAVED_MODELS_PATH, exist_ok=True)
    os.makedirs(EXPERIMENT_DATA_PATH, exist_ok=True)
    os.makedirs(DATABASE_PATH, exist_ok=True)
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)


class DevelopmentConfig(Config):
    """开发环境配置"""
    DEBUG = True
    SQLALCHEMY_DATABASE_URI = os.environ.get('DEV_DATABASE_URL') or \
        os.environ.get('DATABASE_URL') or 'sqlite:///dev_app.db'


class TestingConfig(Config):
    """测试环境配置"""
    TESTING = True
    SQLALCHEMY_DATABASE_URI = os.environ.get('TEST_DATABASE_URL') or 'sqlite:///:memory:'
    WTF_CSRF_ENABLED = False


class ProductionConfig(Config):
    """生产环境配置"""
    DEBUG = False
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL') or 'sqlite:///prod_app.db'


# 配置字典
config = {
    'development': DevelopmentConfig,
    'testing': TestingConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}