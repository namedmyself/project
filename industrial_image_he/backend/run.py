from backend import create_app
from backend.config import config
from backend.api.auth_api import auth_bp
from backend.api.main_api import (
    image_process_bp,
    feature_extract_bp,
    encryption_bp,
    classification_bp,
    evaluation_bp
)
import os
from flask import send_from_directory, request, redirect, url_for
from flask_login import current_user
from backend.utils.log_utils import setup_logging, get_logger
import datetime
import platform

# 设置日志
setup_logging()
logger = get_logger(__name__)

def create_final_app():
    """创建最终的应用程序实例"""
    # 获取环境配置
    config_name = os.getenv('FLASK_ENV', 'default')
    app_config = config[config_name]

    app = create_app(app_config)

    # 记录启动信息
    logger.info(f"Starting application with {config_name} configuration")
    logger.info(f"Database URI: {app_config.SQLALCHEMY_DATABASE_URI}")

    # 注册蓝图
    app.register_blueprint(auth_bp, url_prefix='/api/auth')
    app.register_blueprint(image_process_bp, url_prefix='/api/image_process')
    app.register_blueprint(feature_extract_bp, url_prefix='/api/feature_extract')
    app.register_blueprint(encryption_bp, url_prefix='/api/encryption')
    app.register_blueprint(classification_bp, url_prefix='/api/classification')
    app.register_blueprint(evaluation_bp, url_prefix='/api/evaluation')

    # 添加健康检查路由
    @app.route('/health')
    def health_check():
        system_info = {
            'status': 'healthy',
            'message': 'Industrial Image HE System is running',
            'version': '1.0.0',
            'timestamp': datetime.datetime.now().isoformat(),
            'environment': os.getenv('FLASK_ENV', 'development'),
            'platform': platform.platform()
        }

        logger.info("Health check endpoint accessed")
        return system_info

    # 前端页面路由 - 需要登录保护
    frontend_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'frontend')

    @app.route('/')
    def index():
        logger.info("Index page accessed")
        # 检查用户是否已登录，如果未登录则重定向到登录页
        if not current_user.is_authenticated:
            logger.info("Unauthenticated access to home page, redirecting to login")
            return redirect(url_for('login_page'))
        return send_from_directory(frontend_path, 'index.html')

    @app.route('/login')
    def login_page():
        logger.info("Login page accessed")
        # 如果用户已经登录，直接重定向到主页
        if current_user.is_authenticated:
            logger.info("Authenticated user redirected to home page")
            return redirect(url_for('index'))
        return send_from_directory(frontend_path, 'login.html')

    # 提供静态资源服务
    @app.route('/css/<path:filename>')
    def css_static(filename):
        logger.debug(f"CSS file requested: {filename}")
        return send_from_directory(os.path.join(frontend_path, 'css'), filename)

    @app.route('/js/<path:filename>')
    def js_static(filename):
        logger.debug(f"JS file requested: {filename}")
        return send_from_directory(os.path.join(frontend_path, 'js'), filename)

    # 提供静态文件服务（如图片等）
    @app.route('/images/<path:filename>')
    def images_static(filename):
        logger.debug(f"Image file requested: {filename}")
        return send_from_directory(os.path.join(frontend_path, 'images'), filename)

    # 错误处理
    @app.errorhandler(404)
    def not_found(error):
        logger.warning(f"404 error: {request.url}")
        return {'error': 'Not found', 'status_code': 404}, 404

    @app.errorhandler(500)
    def internal_error(error):
        logger.error(f"500 error: {str(error)}")
        return {'error': 'Internal server error', 'status_code': 500}, 500

    return app


# 创建应用实例
app = create_final_app()

if __name__ == '__main__':
    print("启动工业图像同态加密分类系统...")
    print(f"运行环境: {os.getenv('FLASK_ENV', 'development')}")
    print("访问 http://localhost:5000 查看前端界面")
    print("API文档请参考各模块的路由定义")

    # 记录服务器启动
    logger.info("Server starting on http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)