"""
日志工具模块
"""
import logging
import logging.config
import os
from pathlib import Path


def setup_logging(config_path='logging.conf', default_level=logging.INFO):
    """
    设置日志配置
    """
    # 确保日志目录存在
    log_dir = Path('logs')
    log_dir.mkdir(exist_ok=True)

    if os.path.exists(config_path):
        logging.config.fileConfig(config_path)
    else:
        # 如果配置文件不存在，使用默认配置
        logging.basicConfig(
            level=default_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('logs/app.log', encoding='utf-8'),
                logging.StreamHandler()
            ]
        )


def get_logger(name):
    """
    获取日志记录器
    """
    return logging.getLogger(name)


# 使用示例
if __name__ == "__main__":
    setup_logging()
    logger = get_logger(__name__)

    logger.debug("这是一个调试信息")
    logger.info("这是一个普通信息")
    logger.warning("这是一个警告信息")
    logger.error("这是一个错误信息")
    logger.critical("这是一个严重错误信息")