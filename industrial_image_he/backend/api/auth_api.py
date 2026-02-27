from flask import Blueprint, request, jsonify, session
from flask_login import login_user, logout_user, login_required, current_user
from backend.models.user import User
from backend.utils.auth_utils import authenticate_user, register_user
import re

auth_bp = Blueprint('auth', __name__)

def validate_password(password):
    """
    验证密码强度
    :param password: 密码
    :return: 验证通过返回True，否则返回False
    """
    # 密码至少8位，包含字母和数字
    if len(password) < 8:
        return False, "密码长度至少8位"

    if not re.search(r"[a-zA-Z]", password):
        return False, "密码必须包含字母"

    if not re.search(r"[0-9]", password):
        return False, "密码必须包含数字"

    return True, ""

def validate_username(username):
    """
    验证用户名格式
    :param username: 用户名
    :return: 验证通过返回True，否则返回False
    """
    if len(username) < 3:
        return False, "用户名长度至少3位"

    if len(username) > 20:
        return False, "用户名长度不能超过20位"

    if not re.match(r'^[a-zA-Z0-9_]+$', username):
        return False, "用户名只能包含字母、数字和下划线"

    return True, ""

@auth_bp.route('/register', methods=['POST'])
def register():
    """
    用户注册接口
    请求体: { "username": "用户名", "password": "密码", "confirm_password": "确认密码" }
    返回: { "success": true, "message": "注册成功", "data": null }
    """
    data = request.get_json()

    if not data or 'username' not in data or 'password' not in data:
        return jsonify({
            'success': False,
            'message': '缺少用户名或密码'
        }), 400

    username = data['username']
    password = data['password']
    confirm_password = data.get('confirm_password', '')

    # 验证密码匹配
    if password != confirm_password:
        return jsonify({
            'success': False,
            'message': '两次输入的密码不一致'
        }), 400

    # 验证用户名格式
    valid, msg = validate_username(username)
    if not valid:
        return jsonify({
            'success': False,
            'message': msg
        }), 400

    # 验证密码强度
    valid, msg = validate_password(password)
    if not valid:
        return jsonify({
            'success': False,
            'message': msg
        }), 400

    # 尝试注册用户
    user = register_user(username, password)
    if user:
        return jsonify({
            'success': True,
            'message': '注册成功',
            'data': {
                'user_id': user.id,
                'username': user.username
            }
        }), 201  # 201 Created
    else:
        return jsonify({
            'success': False,
            'message': '用户名已存在'
        }), 409  # 409 Conflict

@auth_bp.route('/login', methods=['POST'])
def login():
    """
    用户登录接口
    请求体: { "username": "用户名", "password": "密码" }
    返回: { "success": true, "message": "登录成功", "data": null }
    """
    data = request.get_json()

    if not data or 'username' not in data or 'password' not in data:
        return jsonify({
            'success': False,
            'message': '缺少用户名或密码'
        }), 400

    username = data['username']
    password = data['password']

    user = authenticate_user(username, password)

    if user:
        login_user(user)
        return jsonify({
            'success': True,
            'message': '登录成功',
            'data': {
                'user_id': user.id,
                'username': user.username
            }
        }), 200
    else:
        return jsonify({
            'success': False,
            'message': '用户名或密码错误'
        }), 401

@auth_bp.route('/logout', methods=['POST'])
@login_required
def logout():
    """
    用户登出接口
    需要登录状态
    返回: { "success": true, "message": "登出成功" }
    """
    logout_user()
    return jsonify({
        'success': True,
        'message': '登出成功'
    })

@auth_bp.route('/check_session', methods=['GET'])
def check_session():
    """
    检查用户会话状态
    返回: { "logged_in": true/false, "user": 用户信息 }
    """
    if current_user.is_authenticated:
        return jsonify({
            'logged_in': True,
            'user': {
                'id': current_user.id,
                'username': current_user.username
            }
        })
    else:
        return jsonify({
            'logged_in': False
        })