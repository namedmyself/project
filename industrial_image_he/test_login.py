"""
测试登录功能是否正常
"""
import requests
import json

def test_login():
    # 测试登录
    login_url = "http://localhost:5000/api/auth/login"

    # 尝试使用正确的用户名密码
    payload_correct = {
        "username": "admin",
        "password": "admin123"
    }

    print("测试正确凭据登录...")
    try:
        response = requests.post(login_url, json=payload_correct)
        print(f"登录响应状态码: {response.status_code}")
        print(f"登录响应内容: {response.text}")
    except Exception as e:
        print(f"登录请求失败: {e}")

    # 测试会话检查
    print("\n测试会话检查...")
    try:
        session_response = requests.get("http://localhost:5000/api/auth/check_session")
        print(f"会话检查响应状态码: {session_response.status_code}")
        print(f"会话检查响应内容: {session_response.text}")
    except Exception as e:
        print(f"会话检查请求失败: {e}")

    # 尝试使用错误的用户名密码
    payload_wrong = {
        "username": "admin",
        "password": "wrongpassword"
    }

    print("\n测试错误凭据登录...")
    try:
        response = requests.post(login_url, json=payload_wrong)
        print(f"错误凭据登录响应状态码: {response.status_code}")
        print(f"错误凭据登录响应内容: {response.text}")
    except Exception as e:
        print(f"错误凭据登录请求失败: {e}")

if __name__ == "__main__":
    test_login()