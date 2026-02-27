"""
API接口文档

本文件定义了工业图像同态加密分类系统的API接口规范
所有接口均使用JSON格式通信
"""

API_DOCS = {
    "auth": {
        "login": {
            "method": "POST",
            "endpoint": "/api/auth/login",
            "description": "用户登录",
            "request_body": {
                "username": "string, 用户名",
                "password": "string, 密码"
            },
            "response": {
                "success": "boolean, 登录是否成功",
                "message": "string, 响应消息",
                "data": {
                    "user_id": "int, 用户ID",
                    "username": "string, 用户名"
                }
            }
        },
        "logout": {
            "method": "POST",
            "endpoint": "/api/auth/logout",
            "description": "用户登出",
            "response": {
                "success": "boolean, 登出是否成功",
                "message": "string, 响应消息"
            }
        },
        "check_session": {
            "method": "GET",
            "endpoint": "/api/auth/check_session",
            "description": "检查会话状态",
            "response": {
                "logged_in": "boolean, 是否已登录",
                "user": "object, 用户信息（可选）"
            }
        }
    },

    "image_processing": {
        "upload": {
            "method": "POST",
            "endpoint": "/api/image_process/upload",
            "description": "上传图像文件",
            "request_form": {
                "image": "file, 图像文件"
            },
            "response": {
                "success": "boolean, 上传是否成功",
                "filename": "string, 保存的文件名",
                "message": "string, 响应消息"
            }
        },
        "preprocess": {
            "method": "POST",
            "endpoint": "/api/image_process/preprocess",
            "description": "预处理图像",
            "request_body": {
                "image_data": "string, base64编码的图像数据或文件路径",
                "params": "object, 预处理参数（可选）"
            },
            "response": {
                "success": "boolean, 预处理是否成功",
                "processed_data": "array, 处理后的图像数据",
                "message": "string, 响应消息"
            }
        }
    },

    "feature_extraction": {
        "extract_feature": {
            "method": "POST",
            "endpoint": "/api/feature_extract/extract_feature",
            "description": "提取图像特征",
            "request_body": {
                "image_data": "array, 图像数据",
                "method": "string, 特征提取方法(hog|sift|mobilenet)",
                "params": "object, 提取参数（可选）"
            },
            "response": {
                "success": "boolean, 特征提取是否成功",
                "features": "array, 提取的特征向量",
                "dimension": "int, 特征维度",
                "message": "string, 响应消息"
            }
        }
    },

    "encryption": {
        "encrypt": {
            "method": "POST",
            "endpoint": "/api/encryption/encrypt",
            "description": "同态加密数据",
            "request_body": {
                "data": "array, 待加密的数据",
                "scheme": "string, 加密方案(bfv|ckks)",
                "key_params": "object, 密钥参数（可选）"
            },
            "response": {
                "success": "boolean, 加密是否成功",
                "encrypted_data": "object, 加密后的数据",
                "message": "string, 响应消息"
            }
        },
        "decrypt": {
            "method": "POST",
            "endpoint": "/api/encryption/decrypt",
            "description": "解密数据",
            "request_body": {
                "encrypted_data": "object, 加密数据",
                "secret_key": "string, 私钥"
            },
            "response": {
                "success": "boolean, 解密是否成功",
                "decrypted_data": "array, 解密后的数据",
                "message": "string, 响应消息"
            }
        }
    },

    "classification": {
        "train": {
            "method": "POST",
            "endpoint": "/api/classification/train",
            "description": "训练分类模型",
            "request_body": {
                "features": "array, 特征数据",
                "labels": "array, 标签数据",
                "algorithm": "string, 算法类型(svm|knn|logistic_regression)",
                "params": "object, 算法参数（可选）"
            },
            "response": {
                "success": "boolean, 训练是否成功",
                "model_id": "string, 模型ID",
                "metrics": "object, 训练指标",
                "message": "string, 响应消息"
            }
        },
        "predict": {
            "method": "POST",
            "endpoint": "/api/classification/predict",
            "description": "使用模型预测",
            "request_body": {
                "features": "array, 待预测特征",
                "model_id": "string, 模型ID",
                "encrypted": "boolean, 是否使用加密预测"
            },
            "response": {
                "success": "boolean, 预测是否成功",
                "prediction": "array, 预测结果",
                "confidence": "float, 置信度（可选）",
                "message": "string, 响应消息"
            }
        }
    },

    "evaluation": {
        "evaluate": {
            "method": "POST",
            "endpoint": "/api/evaluation/evaluate",
            "description": "评估模型性能",
            "request_body": {
                "test_features": "array, 测试特征",
                "true_labels": "array, 真实标签",
                "predictions": "array, 预测结果",
                "metrics": "array, 评估指标列表"
            },
            "response": {
                "success": "boolean, 评估是否成功",
                "results": "object, 评估结果",
                "message": "string, 响应消息"
            }
        }
    }
}


def print_api_docs():
    """打印API文档"""
    print("工业图像同态加密分类系统 - API接口文档")
    print("="*50)

    for category, endpoints in API_DOCS.items():
        print(f"\n{category.upper().replace('_', ' ')}:")
        print("-" * 30)

        for endpoint_name, details in endpoints.items():
            print(f"\n{details['endpoint']} ({details['method']})")
            print(f"  描述: {details['description']}")

            if 'request_body' in details:
                print(f"  请求体:")
                for param, desc in details['request_body'].items():
                    print(f"    {param}: {desc}")

            if 'request_form' in details:
                print(f"  请求表单:")
                for param, desc in details['request_form'].items():
                    print(f"    {param}: {desc}")

            print(f"  响应:")
            for field, desc in details['response'].items():
                print(f"    {field}: {desc}")


if __name__ == "__main__":
    print_api_docs()