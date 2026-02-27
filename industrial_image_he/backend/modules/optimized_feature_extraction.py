"""
优化的工业图像特征提取模块
专注于适配同态加密的轻量级特征提取算法
"""
import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from typing import Tuple, List, Union, Optional
import pickle
import os
import warnings
warnings.filterwarnings('ignore')


class OptimizedFeatureExtractor:
    """
    优化的工业图像特征提取模块
    专为同态加密优化，筛选适配同态加密的轻量级特征提取算法
    """

    def __init__(self, feature_type: str = 'hog', pca_dimension: int = 50, normalize_range: Tuple[float, float] = (-1, 1)):
        """
        初始化特征提取器
        :param feature_type: 特征类型，'hog'(推荐) 或 'simple_sift'
        :param pca_dimension: PCA降维维度
        :param normalize_range: 归一化范围，适配同态加密数值范围
        """
        self.feature_type = feature_type.lower()
        self.pca_dimension = pca_dimension
        self.normalize_range = normalize_range

        # 为了同态加密兼容，使用MinMaxScaler而不是StandardScaler
        # 因为同态加密处理有限范围的数值更好
        self.scaler = MinMaxScaler(feature_range=normalize_range)

        # PCA降维器
        self.pca = PCA(n_components=pca_dimension)

        # 验证特征类型
        if self.feature_type not in ['hog', 'simple_sift']:
            raise ValueError(f"不支持的特征类型: {self.feature_type}. 支持: 'hog', 'simple_sift'")

    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """
        根据设定的特征类型提取特征
        :param image: 输入图像
        :return: 特征向量
        """
        # 异常处理包装
        try:
            if len(image.shape) == 3:
                # 确保图像是合适的数值范围
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)

            if self.feature_type == 'hog':
                features = self.extract_optimized_hog_features(image)
            elif self.feature_type == 'simple_sift':
                features = self.extract_simple_sift_features(image)
            else:
                raise ValueError(f"不支持的特征类型: {self.feature_type}")

            return features
        except Exception as e:
            print(f"特征提取失败: {str(e)}")
            # 返回零向量作为默认值
            return np.zeros(self.pca_dimension if self.pca_dimension > 0 else 100)

    def extract_optimized_hog_features(self, image: np.ndarray) -> np.ndarray:
        """
        优化的HOG特征提取，减少特征维度以适应同态加密
        :param image: 输入图像
        :return: HOG特征向量
        """
        # 确保图像是灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # 调整图像大小以提高一致性
        target_size = (128, 128)  # 使用较小尺寸以减少特征维度
        gray_resized = cv2.resize(gray, target_size)

        # 创建HOG描述符，使用较小的窗口和更少的bins以减少特征维度
        cell_size = (8, 8)  # 每个细胞单元大小
        block_size = (16, 16)  # 每个块大小
        nbins = 9  # 梯度方向的数量

        # 计算每个块的步长
        block_stride = (8, 8)

        # 创建HOG描述符
        hog_descriptor = cv2.HOGDescriptor(
            _winSize=(128, 128),
            _blockSize=block_size,
            _blockStride=block_stride,
            _cellSize=cell_size,
            _nbins=nbins
        )

        # 计算HOG特征
        features = hog_descriptor.compute(gray_resized)

        # 将特征展平并限制维度以适应同态加密
        features = features.flatten()

        # 如果特征过多，进行截断或采样
        if len(features) > 1000:  # 限制最大特征数以适应同态加密
            # 采样策略：均匀采样
            step = len(features) // 1000
            features = features[::step][:1000]

        return features.astype(np.float64)  # 使用双精度以保持精度

    def extract_simple_sift_features(self, image: np.ndarray) -> np.ndarray:
        """
        简化的SIFT特征提取，仅返回固定长度的聚合特征
        :param image: 输入图像
        :return: 简化的SIFT特征向量
        """
        # 确保图像是灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # 调整图像大小
        target_size = (256, 256)
        gray_resized = cv2.resize(gray, target_size)

        # 使用SIFT，但限制关键点数量
        sift = cv2.SIFT_create(nfeatures=100)  # 限制最大关键点数

        # 检测关键点和计算描述符
        keypoints, descriptors = sift.detectAndCompute(gray_resized, None)

        # 如果没有检测到关键点，返回零向量
        if descriptors is None or len(descriptors) == 0:
            return np.zeros(128)  # SIFT描述符的标准长度

        # 将描述符聚合成固定长度的特征向量
        # 使用统计特征而不是所有描述符
        features = np.hstack([
            np.mean(descriptors, axis=0),      # 平均值
            np.std(descriptors, axis=0),       # 标准差
            np.max(descriptors, axis=0),       # 最大值
            np.min(descriptors, axis=0)        # 最小值
        ])

        # 限制特征维度
        max_features = 512
        if len(features) > max_features:
            features = features[:max_features]

        return features.astype(np.float64)

    def validate_image_input(self, image: np.ndarray) -> bool:
        """
        验证图像输入的有效性
        :param image: 输入图像
        :return: 是否有效
        """
        if image is None:
            return False
        if not isinstance(image, np.ndarray):
            return False
        if len(image.shape) not in [2, 3]:
            return False
        if min(image.shape[:2]) < 10:  # 图像太小
            return False
        return True

    def safe_extract_features(self, image: np.ndarray) -> np.ndarray:
        """
        安全的特征提取，包含异常处理
        :param image: 输入图像
        :return: 特征向量
        """
        if not self.validate_image_input(image):
            print("无效的图像输入，返回零向量")
            return np.zeros(self.pca_dimension if self.pca_dimension > 0 else 100)

        try:
            # 检查图像分辨率
            height, width = image.shape[:2]
            if height < 32 or width < 32:
                # 图像太小，进行放大
                image = cv2.resize(image, (64, 64))

            features = self.extract_features(image)

            # 验证特征向量
            if np.any(np.isnan(features)) or np.any(np.isinf(features)):
                print("检测到无效数值，返回零向量")
                return np.zeros(len(features))

            return features
        except Exception as e:
            print(f"特征提取过程中发生错误: {str(e)}")
            return np.zeros(self.pca_dimension if self.pca_dimension > 0 else 100)

    def fit_scaler_and_pca(self, features_list: List[np.ndarray]):
        """
        训练标准化器和PCA模型
        :param features_list: 特征向量列表
        """
        if not features_list:
            raise ValueError("特征列表不能为空")

        # 堆叠所有特征向量
        all_features = np.vstack([f.reshape(1, -1) if len(f.shape) == 1 else f
                                  for f in features_list if f is not None and len(f) > 0])

        if all_features.size == 0:
            raise ValueError("没有有效的特征向量用于训练")

        # 拟合标准化器
        self.scaler.fit(all_features)

        # 对标准化后的特征应用PCA
        scaled_features = self.scaler.transform(all_features)

        # 检查PCA维度
        effective_pca_dim = min(self.pca_dimension, scaled_features.shape[1], scaled_features.shape[0])
        if effective_pca_dim < self.pca_dimension:
            print(f"PCA维度从{self.pca_dimension}调整为{effective_pca_dim}以适应数据")

        # 拟合PCA
        self.pca = PCA(n_components=effective_pca_dim)
        self.pca.fit(scaled_features)

    def transform_features(self, features: np.ndarray) -> np.ndarray:
        """
        应用标准化和PCA变换
        :param features: 原始特征向量
        :return: 变换后的特征向量
        """
        if len(features.shape) == 1:
            features = features.reshape(1, -1)

        # 标准化
        scaled_features = self.scaler.transform(features)

        # PCA降维 (只有在已训练的情况下)
        if hasattr(self.pca, 'components_'):
            reduced_features = self.pca.transform(scaled_features)
        else:
            reduced_features = scaled_features

        return reduced_features.flatten()

    def extract_and_transform(self, image: np.ndarray) -> np.ndarray:
        """
        提取特征并应用标准化和PCA变换
        :param image: 输入图像
        :return: 变换后的特征向量
        """
        # 提取原始特征
        raw_features = self.safe_extract_features(image)

        # 应用变换
        transformed_features = self.transform_features(raw_features)

        return transformed_features

    def save_model(self, filepath: str):
        """
        保存模型参数
        :param filepath: 保存路径
        """
        model_data = {
            'scaler': self.scaler,
            'pca': self.pca,
            'feature_type': self.feature_type,
            'pca_dimension': self.pca_dimension,
            'normalize_range': self.normalize_range
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

    def load_model(self, filepath: str):
        """
        加载模型参数
        :param filepath: 加载路径
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.scaler = model_data['scaler']
        self.pca = model_data['pca']
        self.feature_type = model_data['feature_type']
        self.pca_dimension = model_data['pca_dimension']
        self.normalize_range = model_data['normalize_range']


def compare_feature_methods(image: np.ndarray) -> dict:
    """
    对比不同特征提取方法
    :param image: 测试图像
    :return: 各方法的特征信息
    """
    results = {}

    for method in ['hog', 'simple_sift']:
        try:
            extractor = OptimizedFeatureExtractor(feature_type=method)
            features = extractor.safe_extract_features(image)
            results[method] = {
                'dimension': len(features),
                'mean': float(np.mean(features)),
                'std': float(np.std(features)),
                'range': (float(np.min(features)), float(np.max(features))),
                'valid': not (np.any(np.isnan(features)) or np.any(np.isinf(features)))
            }
        except Exception as e:
            results[method] = {'error': str(e)}

    return results


def evaluate_encryption_adaptability(features: np.ndarray) -> dict:
    """
    评估特征向量的同态加密适配性
    :param features: 特征向量
    :return: 评估结果
    """
    stats = {
        'dimension': len(features),
        'mean': float(np.mean(features)),
        'std': float(np.std(features)),
        'min': float(np.min(features)),
        'max': float(np.max(features)),
        'range': float(np.max(features) - np.min(features)),
        'has_nan': bool(np.any(np.isnan(features))),
        'has_inf': bool(np.any(np.isinf(features))),
        'suitable_for_encryption': True
    }

    # 检查是否适合同态加密
    # 1. 数值范围是否合理
    if stats['range'] > 1000:  # 范围过大可能不适合同态加密
        stats['suitable_for_encryption'] = False
        stats['issues'] = stats.get('issues', []) + ['数值范围过大']

    # 2. 是否包含无效值
    if stats['has_nan'] or stats['has_inf']:
        stats['suitable_for_encryption'] = False
        stats['issues'] = stats.get('issues', []) + ['包含无效数值']

    # 3. 维度过高
    if stats['dimension'] > 10000:  # 维度过高可能影响性能
        stats['suitable_for_encryption'] = False
        stats['issues'] = stats.get('issues', []) + ['特征维度过高']

    return stats


if __name__ == "__main__":
    # 测试代码
    print("优化的工业图像特征提取模块测试")
    print("="*50)

    # 创建测试图像
    test_image = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)

    # 测试不同的特征提取方法
    print("1. 测试不同特征提取方法:")
    comparison = compare_feature_methods(test_image)
    for method, result in comparison.items():
        print(f"   {method}: {result}")

    # 测试HOG特征提取器
    print("\n2. 测试优化的HOG特征提取:")
    hog_extractor = OptimizedFeatureExtractor(feature_type='hog', pca_dimension=50)
    hog_features = hog_extractor.safe_extract_features(test_image)
    print(f"   HOG特征维度: {len(hog_features)}")
    print(f"   HOG特征统计: mean={np.mean(hog_features):.3f}, std={np.std(hog_features):.3f}")

    # 评估加密适配性
    print("\n3. 评估特征加密适配性:")
    encryption_eval = evaluate_encryption_adaptability(hog_features)
    print(f"   适配性: {encryption_eval['suitable_for_encryption']}")
    print(f"   评估详情: {encryption_eval}")

    # 测试PCA和标准化
    print("\n4. 测试PCA和标准化:")
    features_list = [hog_features, hog_features * 1.1, hog_features * 0.9]  # 创建一些变化的特征
    hog_extractor.fit_scaler_and_pca(features_list)
    transformed_features = hog_extractor.transform_features(hog_features)
    print(f"   变换后特征维度: {len(transformed_features)}")
    print(f"   变换后特征统计: mean={np.mean(transformed_features):.3f}, std={np.std(transformed_features):.3f}")