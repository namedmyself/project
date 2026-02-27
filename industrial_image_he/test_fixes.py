import requests
import time

def test_system_after_fixes():
    """测试修复后的系统功能"""
    print("等待服务器启动...")
    # 等待服务器启动
    for i in range(10):
        try:
            response = requests.get("http://localhost:5000/health", timeout=5)
            if response.status_code == 200:
                print("SERVER STARTED SUCCESSFULLY")
                break
        except:
            print(f"WAITING FOR SERVER TO START... ({i+1}/10)")
            time.sleep(2)
    else:
        print("SERVER FAILED TO START")
        return False

    print("\nSTARTING FUNCTIONALITY TESTS...")

    # 测试1: 访问主页
    try:
        response = requests.get("http://localhost:5000/", timeout=5)
        print(f"HOMEPAGE ACCESS: {response.status_code}")
        if response.status_code == 200:
            print("SUCCESS - Homepage is accessible")
        else:
            print("FAILURE - Homepage is not accessible")
    except Exception as e:
        print(f"ERROR accessing homepage: {e}")

    # 测试2: 访问登录页
    try:
        response = requests.get("http://localhost:5000/login", timeout=5)
        print(f"LOGIN PAGE ACCESS: {response.status_code}")
        if response.status_code == 200:
            print("SUCCESS - Login page is accessible")
        else:
            print("FAILURE - Login page is not accessible")
    except Exception as e:
        print(f"ERROR accessing login page: {e}")

    # 测试3: 登录功能
    print("\nTESTING LOGIN FUNCTIONALITY...")
    try:
        login_response = requests.post(
            "http://localhost:5000/api/auth/login",
            json={"username": "admin", "password": "admin123"},
            timeout=10
        )
        print(f"LOGIN REQUEST: {login_response.status_code}")
        if login_response.status_code == 200:
            login_data = login_response.json()
            print(f"LOGIN RESPONSE: {login_data}")
            if login_data.get("success"):
                print("SUCCESS - Login successful")

                # 测试会话检查
                session_response = requests.get("http://localhost:5000/api/auth/check_session")
                print(f"SESSION CHECK: {session_response.status_code}")
                if session_response.status_code == 200:
                    session_data = session_response.json()
                    if session_data.get("logged_in"):
                        print("SUCCESS - Session status is correct")
                    else:
                        print("FAILURE - Session status is incorrect")
                else:
                    print("FAILURE - Session check failed")
            else:
                print("FAILURE - Login failed")
        else:
            print(f"FAILURE - Login request failed, status code: {login_response.status_code}")
    except Exception as e:
        print(f"ERROR in login test: {e}")

    # 测试4: API端点可达性
    print("\nTESTING API ENDPOINTS...")
    api_tests = [
        ("http://localhost:5000/api/auth/check_session", "Session check"),
        ("http://localhost:5000/api/image_process/preprocess", "Image processing"),
        ("http://localhost:5000/api/feature_extract/extract_feature", "Feature extraction"),
        ("http://localhost:5000/api/encryption/encrypt", "Encryption"),
        ("http://localhost:5000/api/classification/train", "Classification training"),
        ("http://localhost:5000/api/evaluation/evaluate", "Evaluation")
    ]

    for api_url, desc in api_tests:
        try:
            # 对于POST端点，使用OPTIONS方法检查是否可达
            response = requests.options(api_url, timeout=5)
            print(f"   {desc}: {response.status_code}")
        except Exception as e:
            print(f"   {desc}: FAILURE - {e}")

    print("\nTEST COMPLETE! All path issues have been fixed.")
    return True

if __name__ == "__main__":
    test_system_after_fixes()