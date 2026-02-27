"""
环境验证脚本 - 验证系统环境和依赖
"""
import os
import sys
import subprocess
import importlib
from pathlib import Path

def check_python_version():
    """检查Python版本"""
    print("检查Python版本...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"✓ Python版本: {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"✗ Python版本过低: {version.major}.{version.minor}.{version.micro}, 需要Python 3.8+")
        return False


def check_dependencies():
    """检查依赖库"""
    print("\n检查依赖库...")

    required_packages = [
        ('flask', 'Flask'),
        ('flask_sqlalchemy', 'Flask-SQLAlchemy'),
        ('flask_login', 'Flask-Login'),
        ('flask_cors', 'Flask-CORS'),
        ('werkzeug', 'Werkzeug'),
        ('tenseal', 'tenseal'),
        ('numpy', 'numpy'),
        ('cv2', 'opencv-python'),
        ('PIL', 'Pillow'),
        ('torch', 'torch'),
        ('torchvision', 'torchvision'),
        ('sklearn', 'scikit-learn'),
        ('matplotlib', 'matplotlib'),
        ('seaborn', 'seaborn'),
        ('pandas', 'pandas'),
        ('dotenv', 'python-dotenv'),
        ('passlib', 'passlib'),
        ('bcrypt', 'bcrypt')
    ]

    missing_packages = []

    for module_name, package_name in required_packages:
        try:
            importlib.import_module(module_name)
            print(f"✓ {package_name}")
        except ImportError:
            print(f"✗ 缺少 {package_name}")
            missing_packages.append(package_name)

    return len(missing_packages) == 0


def check_directories():
    """检查必需目录"""
    print("\n检查目录结构...")

    required_dirs = [
        'backend',
        'frontend',
        'experiment_data',
        'saved_models',
        'database',
        'uploads'
    ]

    missing_dirs = []

    for dir_name in required_dirs:
        path = Path(dir_name)
        if path.exists() and path.is_dir():
            print(f"✓ {dir_name}/")
        else:
            print(f"✗ 缺少 {dir_name}/")
            missing_dirs.append(dir_name)

    return len(missing_dirs) == 0


def check_config_files():
    """检查配置文件"""
    print("\n检查配置文件...")

    required_files = [
        '.env',
        'backend/config.py',
        'requirements.txt'
    ]

    missing_files = []

    for file_path in required_files:
        path = Path(file_path)
        if path.exists() and path.is_file():
            print(f"✓ {file_path}")
        else:
            print(f"✗ 缺少 {file_path}")
            missing_files.append(file_path)

    return len(missing_files) == 0


def check_model_files():
    """检查模型文件"""
    print("\n检查模型文件...")

    model_dir = Path('saved_models')
    if model_dir.exists() and model_dir.is_dir():
        models = list(model_dir.glob('*'))
        if models:
            print(f"✓ 发现 {len(models)} 个模型文件")
            for model in models[:5]:  # 只显示前5个
                print(f"  - {model.name}")
        else:
            print("! 未发现模型文件，可能需要训练新模型")
    else:
        print("! 模型目录不存在")


def check_data_files():
    """检查数据文件"""
    print("\n检查数据文件...")

    data_dir = Path('experiment_data')
    if data_dir.exists() and data_dir.is_dir():
        files = list(data_dir.glob('*'))
        if files:
            print(f"✓ 发现 {len(files)} 个数据文件")
        else:
            print("! 未发现数据文件")
    else:
        print("! 数据目录不存在")


def check_environment_variables():
    """检查环境变量"""
    print("\n检查环境变量...")

    required_vars = [
        'SECRET_KEY',
        'DATABASE_URL',
        'HE_SCHEME',
        'FEATURE_TYPE'
    ]

    missing_vars = []

    for var in required_vars:
        if os.environ.get(var):
            print(f"✓ {var}")
        else:
            print(f"✗ 缺少 {var}")
            missing_vars.append(var)

    return len(missing_vars) == 0


def main():
    """主函数"""
    print("=== 系统环境验证 ===\n")

    checks = [
        ("Python版本", check_python_version()),
        ("依赖库", check_dependencies()),
        ("目录结构", check_directories()),
        ("配置文件", check_config_files()),
        ("环境变量", check_environment_variables())
    ]

    print("\n=== 结果总结 ===")
    all_passed = True

    for name, passed in checks:
        status = "通过" if passed else "失败"
        print(f"{name}: {status}")
        if not passed:
            all_passed = False

    check_model_files()
    check_data_files()

    print(f"\n总体检查结果: {'全部通过' if all_passed else '部分失败，请根据上述信息修复问题'}")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)