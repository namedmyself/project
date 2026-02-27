import requests
import time

def wait_for_server():
    """等待服务器启动"""
    for i in range(20):  # 最多等待20秒
        try:
            response = requests.get("http://localhost:5000/health", timeout=5)
            if response.status_code == 200:
                print("服务器已启动并正在运行")
                return True
        except:
            print(f"等待服务器启动... ({i+1}/20)")
            time.sleep(1)
    print("服务器未能在预期时间内启动")
    return False

def test_system():
    """测试系统功能"""
    if not wait_for_server():
        return False

    print("\n开始测试系统功能...")

    # 1. 测试页面访问
    pages_to_test = [
        ("http://localhost:5000/", "主页"),
        ("http://localhost:5000/login", "登录页"),
        ("http://localhost:5000/health", "健康检查")
    ]

    print("\n1. 测试页面访问:")
    for url, desc in pages_to_test:
        try:
            response = requests.get(url, timeout=5)
            print(f"   {desc}: {response.status_code}")
        except Exception as e:
            print(f"   {desc}: ERROR - {e}")

    # 2. 测试登录功能
    print("\n2. 测试登录功能:")
    login_url = "http://localhost:5000/api/auth/login"

    # 使用正确的凭据
    login_payload = {
        "username": "admin",
        "password": "admin123"
    }

    try:
        response = requests.post(login_url, json=login_payload, timeout=10)
        print(f"   登录请求: {response.status_code}")
        print(f"   登录响应: {response.json()}")

        if response.status_code == 200 and response.json().get('success'):
            print("   ✓ 登录成功")

            # 测试会话检查
            session_response = requests.get("http://localhost:5000/api/auth/check_session", timeout=5)
            print(f"   会话检查: {session_response.status_code}")
            if session_response.status_code == 200:
                session_data = session_response.json()
                if session_data.get('logged_in'):
                    print("   ✓ 会话验证正常")
                else:
                    print("   ✗ 会话验证失败")
        else:
            print("   ✗ 登录失败")
    except Exception as e:
        print(f"   登录测试失败: {e}")

    # 3. 测试API可用性
    print("\n3. 测试API端点:")
    api_endpoints = [
        ("http://localhost:5000/api/auth/check_session", "GET"),
        ("http://localhost:5000/api/image_process/preprocess", "OPTIONS"),
        ("http://localhost:5000/api/feature_extract/extract_feature", "OPTIONS"),
        ("http://localhost:5000/api/encryption/encrypt", "OPTIONS"),
        ("http://localhost:5000/api/classification/train", "OPTIONS"),
        ("http://localhost:5000/api/evaluation/evaluate", "OPTIONS")
    ]

    for url, method in api_endpoints:
        try:
            if method == "GET":
                response = requests.get(url, timeout=5)
            elif method == "OPTIONS":
                response = requests.options(url, timeout=5)
            print(f"   {url}: {response.status_code}")
        except Exception as e:
            print(f"   {url}: ERROR - {e}")

    print("\n测试完成！")
    return True

if __name__ == "__main__":
    test_system()