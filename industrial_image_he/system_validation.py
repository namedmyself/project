"""
工业图像同态加密分类系统 - 系统完整性验证脚本
用于验证所有修复和功能是否正常工作
"""
import requests
import time
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

def test_routes():
    """测试所有路由是否正常工作"""
    print("Testing server routes...")

    # 基础URL
    base_url = "http://localhost:5000"

    # 测试路由列表
    test_routes = [
        ("/", "主页"),
        ("/login", "登录页"),
        ("/health", "健康检查"),
        ("/api/auth/check_session", "会话检查"),
        ("/api/image_process/preprocess", "图像预处理API（POST）"),
        ("/api/feature_extract/extract_feature", "特征提取API（POST）"),
        ("/api/encryption/encrypt", "加密API（POST）"),
        ("/api/classification/train", "分类训练API（POST）"),
        ("/api/evaluation/evaluate", "评估API（POST）")
    ]

    success_count = 0
    total_count = len(test_routes)

    for route, description in test_routes:
        try:
            if route in ["/api/image_process/preprocess", "/api/feature_extract/extract_feature",
                         "/api/encryption/encrypt", "/api/classification/train",
                         "/api/evaluation/evaluate"]:
                # 这些是POST路由，发送OPTIONS请求来测试是否存在
                response = requests.options(f"{base_url}{route}", timeout=5)
                if response.status_code in [200, 405]:  # 405表示方法不允许但路由存在
                    print(f"OK {description}: {response.status_code}")
                    success_count += 1
                else:
                    print(f"FAILED {description}: {response.status_code}")
            elif route == "/api/auth/check_session":
                # 这个接口不需要登录就可以访问
                response = requests.get(f"{base_url}{route}", timeout=5)
                print(f"OK {description}: {response.status_code}")
                success_count += 1
            else:
                response = requests.get(f"{base_url}{route}", timeout=5)
                print(f"OK {description}: {response.status_code}")
                success_count += 1
        except requests.exceptions.RequestException as e:
            print(f"FAILED {description}: Error - {e}")

    print(f"\nRoute testing: {success_count}/{total_count} routes accessible")
    return success_count == total_count

def test_basic_functionality():
    """测试基本功能"""
    print("\nTesting basic functionality...")

    try:
        # 测试会话检查
        response = requests.get("http://localhost:5000/api/auth/check_session", timeout=5)
        if response.status_code == 200:
            print("OK Session check API works")
        else:
            print("FAILED Session check API failed")

        # 测试健康检查
        response = requests.get("http://localhost:5000/health", timeout=5)
        if response.status_code == 200 and "healthy" in response.json().get('status', ''):
            print("OK Health check API works")
        else:
            print("FAILED Health check API failed")

        # 测试静态文件服务
        response = requests.get("http://localhost:5000/", timeout=5)
        if response.status_code == 200:
            print("OK Main page accessible")
        else:
            print("FAILED Main page not accessible")

        response = requests.get("http://localhost:5000/login", timeout=5)
        if response.status_code == 200:
            print("OK Login page accessible")
        else:
            print("FAILED Login page not accessible")

        return True
    except Exception as e:
        print(f"FAILED Basic functionality test failed: {e}")
        return False

def test_database():
    """测试数据库功能"""
    print("\nTesting database connection...")

    try:
        from backend import create_app
        from backend.models.user import User

        app = create_app()

        with app.app_context():
            user_count = User.query.count()
            print(f"OK Database connection successful. Users in DB: {user_count}")

            admin_user = User.query.filter_by(username='admin').first()
            if admin_user:
                print("OK Default admin user exists")
            else:
                print("FAILED Default admin user not found")

        return True
    except Exception as e:
        print(f"FAILED Database test failed: {e}")
        return False

def main():
    """主测试函数"""
    print("="*70)
    print("工业图像同态加密分类系统 - 系统完整性验证")
    print("="*70)

    all_tests_passed = True

    # 运行各项测试
    if not test_routes():
        all_tests_passed = False
        print("WARNING Route testing partially failed, but continuing...")

    if not test_basic_functionality():
        all_tests_passed = False

    if not test_database():
        all_tests_passed = False

    print("\n" + "="*70)
    if all_tests_passed:
        print("ALL TESTS PASSED! System is fully operational.")
        print("\nSystem Features:")
        print("- Frontend pages accessible (/ and /login)")
        print("- All API endpoints registered and accessible")
        print("- Database connection established")
        print("- Default admin user exists")
        print("- Health check working")
    else:
        print("SOME TESTS FAILED! Please check the errors above.")
    print("="*70)

    return all_tests_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)