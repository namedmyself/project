"""
工业图像同态加密分类系统 - 系统验证脚本

该脚本用于验证系统的基本功能是否正确实现
"""

import os
import sys
import subprocess

def check_dependencies():
    """检查依赖包是否安装"""
    required_packages = [
        'flask', 'numpy', 'opencv-python', 'torch', 'sklearn',
        'matplotlib', 'seaborn', 'pandas', 'tenseal'
    ]

    print("检查依赖包安装情况...")
    missing_packages = []

    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"OK {package} 已安装")
        except ImportError:
            missing_packages.append(package)
            print(f"NO {package} 未安装")

    if missing_packages:
        print(f"\n缺少以下依赖包: {', '.join(missing_packages)}")
        print("请运行: pip install -r requirements.txt")
        return False

    return True

def check_directory_structure():
    """检查项目目录结构"""
    print("\n检查项目目录结构...")

    required_dirs = [
        'backend',
        'backend/models',
        'backend/modules',
        'backend/api',
        'backend/utils',
        'backend/database',
        'backend/saved_models',
        'backend/experiment_data',
        'frontend',
        'frontend/css',
        'frontend/js',
        'test'
    ]

    missing_dirs = []
    for dir_path in required_dirs:
        full_path = os.path.join('..', dir_path)
        if not os.path.exists(full_path):
            missing_dirs.append(dir_path)

    if missing_dirs:
        print(f"缺少目录: {missing_dirs}")
        return False
    else:
        print("OK 所有必需目录存在")
        return True

def check_files_exist():
    """检查关键文件是否存在"""
    print("\n检查关键文件...")

    required_files = [
        'backend/__init__.py',
        'backend/config.py',
        'backend/run.py',
        'backend/models/user.py',
        'backend/modules/image_preprocess.py',
        'backend/modules/feature_extraction.py',
        'backend/modules/homomorphic_encryption.py',
        'backend/modules/encrypted_classification.py',
        'backend/modules/performance_evaluation.py',
        'backend/api/auth_api.py',
        'backend/api/main_api.py',
        'backend/utils/auth_utils.py',
        'frontend/login.html',
        'frontend/index.html',
        'frontend/css/style.css',
        'frontend/js/utils.js',
        'test/test.py',
        'requirements.txt',
        'README.md',
        '.env'
    ]

    missing_files = []
    for file_path in required_files:
        full_path = os.path.join('..', file_path)
        if not os.path.exists(full_path):
            missing_files.append(file_path)

    if missing_files:
        print(f"缺少文件: {missing_files}")
        return False
    else:
        print("OK 所有关键文件存在")
        return True

def run_unit_tests():
    """运行单元测试"""
    print("\n运行单元测试...")
    try:
        result = subprocess.run(
            [sys.executable, 'test.py'],
            cwd='../test',
            capture_output=True,
            text=True,
            timeout=60
        )

        print("标准输出:", result.stdout)
        if result.stderr:
            print("错误输出:", result.stderr)

        if result.returncode == 0:
            print("OK 单元测试通过")
            return True
        else:
            print("NO 单元测试失败")
            return False

    except subprocess.TimeoutExpired:
        print("NO 单元测试超时")
        return False
    except Exception as e:
        print(f"NO 运行测试时出错: {e}")
        return False

def main():
    """主验证函数"""
    print("="*60)
    print("工业图像同态加密分类系统 - 系统验证")
    print("="*60)

    all_checks_passed = True

    # 检查依赖
    if not check_dependencies():
        all_checks_passed = False

    # 检查目录结构
    if not check_directory_structure():
        all_checks_passed = False

    # 检查文件
    if not check_files_exist():
        all_checks_passed = False

    # 运行单元测试
    if not run_unit_tests():
        all_checks_passed = False

    print("\n" + "="*60)
    if all_checks_passed:
        print("OK 所有验证通过！系统已正确实现。")
        print("\n系统功能包括：")
        print("- 用户登录验证模块 OK")
        print("- 图像预处理模块 OK")
        print("- 特征提取模块 (HOG/SIFT/MobileNet) OK")
        print("- 同态加密模块 (BFV/CKKS) OK")
        print("- 密文域分类模块 (SVM/KNN) OK")
        print("- 前后端API接口 OK")
        print("- 性能评估模块 OK")
        print("- 测试代码 OK")
    else:
        print("NO 验证未全部通过，请检查以上错误。")
    print("="*60)

    return all_checks_passed

if __name__ == "__main__":
    main()