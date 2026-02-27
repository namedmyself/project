from flask import Blueprint, request, jsonify, current_app
import os
import numpy as np
import pickle
from typing import Dict, Any

from backend.utils.auth_utils import login_required
from backend.modules.image_preprocess import ImagePreprocessor, batch_preprocess_from_folder
from backend.modules.optimized_feature_extraction import OptimizedFeatureExtractor
from backend.modules.optimized_homomorphic_encryption import OptimizedHomomorphicEncryption
from backend.modules.optimized_encrypted_classification import OptimizedEncryptedDomainClassifier

# 创建蓝图
image_process_bp = Blueprint('image_process', __name__)
feature_extract_bp = Blueprint('feature_extract', __name__)
encryption_bp = Blueprint('encryption', __name__)
classification_bp = Blueprint('classification', __name__)
evaluation_bp = Blueprint('evaluation', __name__)

# 图像处理API
@image_process_bp.route('/preprocess', methods=['POST'])
@login_required
def preprocess_image():
    """
    图像预处理API
    请求体: { "image_data": "base64编码的图像数据", "target_size": [224, 224], "grayscale": true }
    返回: { "success": true, "processed_image": "预处理后图像的base64编码", "info": "处理信息" }
    """
    try:
        data = request.get_json()

        if not data or 'image_data' not in data:
            return jsonify({'success': False, 'message': '缺少图像数据'}), 400

        # 解析参数
        image_data = data['image_data']
        target_size = tuple(data.get('target_size', [224, 224]))
        grayscale = data.get('grayscale', True)

        # 创建预处理器
        preprocessor = ImagePreprocessor(target_size=target_size, grayscale=grayscale)

        # 解码并预处理图像
        image_array = preprocessor.decode_base64_to_image(image_data)
        processed_image = preprocessor.preprocess_single_image(image_array)

        # 编码为Base64返回
        processed_image_b64 = preprocessor.encode_image_to_base64(processed_image)

        return jsonify({
            'success': True,
            'processed_image': processed_image_b64,
            'info': {
                'original_shape': image_array.shape,
                'processed_shape': processed_image.shape,
                'target_size': target_size,
                'grayscale': grayscale
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'图像预处理失败: {str(e)}'}), 500

@image_process_bp.route('/batch_preprocess', methods=['POST'])
@login_required
def batch_preprocess_images():
    """
    批量图像预处理API
    请求体: { "folder_path": "图像文件夹路径", "target_size": [224, 224], "grayscale": true }
    返回: { "success": true, "processed_count": 预处理图像数量, "failed_count": 失败数量 }
    """
    try:
        data = request.get_json()

        if not data or 'folder_path' not in data:
            return jsonify({'success': False, 'message': '缺少文件夹路径'}), 400

        folder_path = data['folder_path']
        target_size = tuple(data.get('target_size', [224, 224]))
        grayscale = data.get('grayscale', True)

        # 检查文件夹是否存在
        if not os.path.isdir(folder_path):
            return jsonify({'success': False, 'message': '文件夹不存在'}), 400

        # 执行批量预处理
        results = batch_preprocess_from_folder(folder_path, target_size, grayscale)

        return jsonify({
            'success': True,
            'processed_count': len(results),
            'failed_count': 0,  # 这里简化处理，实际可以根据结果统计失败数量
            'info': f'成功预处理 {len(results)} 张图像'
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'批量预处理失败: {str(e)}'}), 500

# 特征提取API
@feature_extract_bp.route('/extract_feature', methods=['POST'])
@login_required
def extract_feature():
    """
    特征提取API
    请求体: { "image_data": "base64编码的图像数据", "feature_type": "hog", "pca_dimension": 100 }
    返回: { "success": true, "features": 特征向量, "info": "提取信息" }
    """
    try:
        data = request.get_json()

        if not data or 'image_data' not in data:
            return jsonify({'success': False, 'message': '缺少图像数据'}), 400

        # 解析参数
        image_data = data['image_data']
        feature_type = data.get('feature_type', 'hog')
        pca_dimension = data.get('pca_dimension', 50)  # 使用更小的默认值以适配同态加密

        # 创建预处理器
        preprocessor = ImagePreprocessor(target_size=(224, 224), grayscale=True)
        image_array = preprocessor.decode_base64_to_image(image_data)

        # 创建优化的特征提取器
        extractor = OptimizedFeatureExtractor(feature_type=feature_type, pca_dimension=pca_dimension)

        # 安全地提取特征
        features = extractor.safe_extract_features(image_array)

        # 如果还没有训练PCA，跳过PCA步骤，直接返回原始特征
        result_features = features.tolist()

        return jsonify({
            'success': True,
            'features': result_features,
            'info': {
                'feature_type': feature_type,
                'original_feature_dim': len(features),
                'pca_dimension': pca_dimension,
                'final_feature_dim': len(result_features)
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'特征提取失败: {str(e)}'}), 500

@feature_extract_bp.route('/fit_pca', methods=['POST'])
@login_required
def fit_pca():
    """
    训练PCA模型API
    请求体: { "features_list": [特征向量列表], "pca_dimension": 100 }
    返回: { "success": true, "message": "PCA模型训练完成" }
    """
    try:
        data = request.get_json()

        if not data or 'features_list' not in data:
            return jsonify({'success': False, 'message': '缺少特征向量列表'}), 400

        features_list = [np.array(feat) for feat in data['features_list']]
        pca_dimension = data.get('pca_dimension', 50)

        # 创建优化的特征提取器并训练PCA
        feature_type = data.get('feature_type', 'hog')
        extractor = OptimizedFeatureExtractor(feature_type=feature_type, pca_dimension=pca_dimension)
        extractor.fit_scaler_and_pca(features_list)

        # 保存模型
        model_path = os.path.join(current_app.config['SAVED_MODELS_PATH'], 'pca_model.pkl')
        extractor.save_model(model_path)

        return jsonify({
            'success': True,
            'message': 'PCA模型训练完成并已保存',
            'info': {
                'input_features_count': len(features_list),
                'pca_dimension': pca_dimension
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'PCA训练失败: {str(e)}'}), 500

@feature_extract_bp.route('/apply_pca', methods=['POST'])
@login_required
def apply_pca():
    """
    应用PCA降维API
    请求体: { "features": 特征向量, "model_path": "模型路径" }
    返回: { "success": true, "reduced_features": 降维后特征向量 }
    """
    try:
        data = request.get_json()

        if not data or 'features' not in data:
            return jsonify({'success': False, 'message': '缺少特征向量'}), 400

        features = np.array(data['features'])
        model_path = data.get('model_path',
                             os.path.join(current_app.config['SAVED_MODELS_PATH'], 'pca_model.pkl'))

        # 加载模型并应用PCA
        extractor = OptimizedFeatureExtractor()
        extractor.load_model(model_path)

        reduced_features = extractor.transform_features(features)

        return jsonify({
            'success': True,
            'reduced_features': reduced_features.tolist(),
            'info': {
                'original_dim': len(features),
                'reduced_dim': len(reduced_features)
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'PCA应用失败: {str(e)}'}), 500

# 同态加密API
@encryption_bp.route('/encrypt', methods=['POST'])
@login_required
def encrypt_data():
    """
    同态加密API
    请求体: { "data": 要加密的数据, "scheme": "BFV", "serialize": true }
    返回: { "success": true, "encrypted_data": 加密后的数据 }
    """
    try:
        data = request.get_json()

        if not data or 'data' not in data:
            return jsonify({'success': False, 'message': '缺少待加密数据'}), 400

        raw_data = data['data']
        scheme = data.get('scheme', 'CKKS')
        serialize = data.get('serialize', True)

        # 初始化优化的同态加密器
        he = OptimizedHomomorphicEncryption(scheme=scheme)

        # 加密数据
        if isinstance(raw_data, list) and len(raw_data) > 0 and isinstance(raw_data[0], list):
            # 矩阵形式
            encrypted = he.encrypt_matrix(raw_data)
        else:
            # 向量形式
            encrypted = he.encrypt_vector(raw_data)

        # 序列化或直接返回对象
        if serialize:
            result = he.serialize_ciphertext(encrypted)
        else:
            result = encrypted  # 这种情况可能无法JSON序列化

        return jsonify({
            'success': True,
            'encrypted_data': result,
            'info': {
                'scheme': scheme,
                'serialized': serialize,
                'data_type': 'matrix' if isinstance(raw_data, list) and len(raw_data) > 0 and isinstance(raw_data[0], list) else 'vector'
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'加密失败: {str(e)}'}), 500

@encryption_bp.route('/decrypt', methods=['POST'])
@login_required
def decrypt_data():
    """
    同态解密API
    请求体: { "encrypted_data": 序列化的加密数据, "scheme": "BFV" }
    返回: { "success": true, "decrypted_data": 解密后的数据 }
    """
    try:
        data = request.get_json()

        if not data or 'encrypted_data' not in data:
            return jsonify({'success': False, 'message': '缺少加密数据'}), 400

        encrypted_data = data['encrypted_data']
        scheme = data.get('scheme', 'CKKS')

        # 初始化优化的同态加密器
        he = OptimizedHomomorphicEncryption(scheme=scheme)

        # 反序列化并解密
        encrypted_obj = he.deserialize_ciphertext(encrypted_data)
        decrypted = he.decrypt_vector(encrypted_obj)

        return jsonify({
            'success': True,
            'decrypted_data': decrypted,
            'info': {
                'scheme': scheme
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'解密失败: {str(e)}'}), 500

@encryption_bp.route('/compute', methods=['POST'])
@login_required
def perform_computation():
    """
    密文计算API
    请求体: { "op": "add|multiply", "enc_data1": 序列化加密数据1, "enc_data2": 序列化加密数据2, "scheme": "BFV" }
    返回: { "success": true, "result": 计算结果 }
    """
    try:
        data = request.get_json()

        if not data or 'op' not in data or 'enc_data1' not in data:
            return jsonify({'success': False, 'message': '缺少操作类型或第一个操作数'}), 400

        op = data['op']
        enc_data1 = data['enc_data1']
        enc_data2 = data.get('enc_data2')
        scheme = data.get('scheme', 'CKKS')

        # 初始化优化的同态加密器
        he = OptimizedHomomorphicEncryption(scheme=scheme)

        # 反序列化加密数据
        enc_obj1 = he.deserialize_ciphertext(enc_data1)

        if op in ['add', 'multiply'] and enc_data2 is not None:
            enc_obj2 = he.deserialize_ciphertext(enc_data2)

            if op == 'add':
                result = he.add_vectors(enc_obj1, enc_obj2)
            elif op == 'multiply':
                result = he.multiply_vectors(enc_obj1, enc_obj2)
            else:
                return jsonify({'success': False, 'message': f'不支持的操作: {op}'}), 400
        else:
            return jsonify({'success': False, 'message': '缺少第二个操作数'}), 400

        # 序列化结果
        serialized_result = he.serialize_ciphertext(result)

        return jsonify({
            'success': True,
            'result': serialized_result,
            'info': {
                'operation': op,
                'scheme': scheme
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'密文计算失败: {str(e)}'}), 500

# 分类API
@classification_bp.route('/train', methods=['POST'])
@login_required
def train_classifier():
    """
    训练分类器API
    请求体: { "X_train": 训练特征矩阵, "y_train": 训练标签, "classifier_type": "svm", "he_scheme": "CKKS" }
    返回: { "success": true, "message": "训练完成信息" }
    """
    try:
        data = request.get_json()

        if not data or 'X_train' not in data or 'y_train' not in data:
            return jsonify({'success': False, 'message': '缺少训练数据'}), 400

        X_train = np.array(data['X_train'])
        y_train = np.array(data['y_train'])
        classifier_type = data.get('classifier_type', 'logistic')  # 使用逻辑回归作为默认值
        he_scheme = data.get('he_scheme', 'CKKS')

        # 创建优化的分类器并训练
        classifier = OptimizedEncryptedDomainClassifier(classifier_type=classifier_type, he_scheme=he_scheme)
        result = classifier.train_plaintext_model(X_train, y_train)

        # 加密模型参数
        encryption_result = classifier.encrypt_model_parameters()

        # 保存模型
        model_filename = f"{classifier_type}_classifier.pkl"
        model_path = os.path.join(current_app.config['SAVED_MODELS_PATH'], model_filename)
        classifier.save_model(model_path)

        return jsonify({
            'success': True,
            'result': result,
            'encryption_result': encryption_result,
            'model_saved': model_path,
            'info': {
                'classifier_type': classifier_type,
                'he_scheme': he_scheme
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'训练失败: {str(e)}'}), 500

@classification_bp.route('/predict', methods=['POST'])
@login_required
def predict():
    """
    分类预测API
    请求体: { "X_test": 测试特征矩阵, "mode": "plaintext|encrypted", "model_path": "模型路径" }
    返回: { "success": true, "predictions": 预测结果 }
    """
    try:
        data = request.get_json()

        if not data or 'X_test' not in data:
            return jsonify({'success': False, 'message': '缺少测试数据'}), 400

        X_test = np.array(data['X_test'])
        mode = data.get('mode', 'plaintext')
        model_path = data.get('model_path')

        if not model_path:
            # 尝试获取默认模型路径
            classifier_type = data.get('classifier_type', 'logistic')
            model_path = os.path.join(current_app.config['SAVED_MODELS_PATH'], f"{classifier_type}_classifier.pkl")

        # 加载模型
        classifier = OptimizedEncryptedDomainClassifier()
        classifier.load_model(model_path)

        # 根据模式执行预测
        if mode == 'plaintext':
            result = classifier.predict_plaintext(X_test)
        elif mode == 'encrypted':
            result = classifier.predict_encrypted(X_test)
        else:
            return jsonify({'success': False, 'message': f'未知模式: {mode}'}), 400

        return jsonify({
            'success': True,
            'predictions': result['predictions'],
            'probabilities': result.get('probabilities'),
            'info': {
                'mode': mode,
                'prediction_time': result['prediction_time']
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'预测失败: {str(e)}'}), 500

# 性能评估API
@evaluation_bp.route('/evaluate', methods=['POST'])
@login_required
def evaluate_model():
    """
    模型性能评估API
    请求体: { "X_test": 测试特征, "y_true": 真实标签, "model_path": "模型路径" }
    返回: { "success": true, "evaluation_results": 评估结果 }
    """
    try:
        data = request.get_json()

        if not data or 'X_test' not in data or 'y_true' not in data:
            return jsonify({'success': False, 'message': '缺少测试数据或真实标签'}), 400

        X_test = np.array(data['X_test'])
        y_true = np.array(data['y_true'])
        model_path = data.get('model_path')

        if not model_path:
            # 尝试获取默认模型路径
            classifier_type = data.get('classifier_type', 'logistic')
            model_path = os.path.join(current_app.config['SAVED_MODELS_PATH'], f"{classifier_type}_classifier.pkl")

        # 加载模型
        classifier = OptimizedEncryptedDomainClassifier()
        classifier.load_model(model_path)

        # 执行评估
        results = classifier.evaluate_performance(X_test, y_true)

        return jsonify({
            'success': True,
            'evaluation_results': results,
            'info': {
                'test_samples': len(X_test),
                'features_per_sample': X_test.shape[1] if len(X_test.shape) > 1 else 1
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'评估失败: {str(e)}'}), 500