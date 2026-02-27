import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Union
import torch
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2
import pickle
import os

class FeatureExtractor:
    """
    工业图像特征提取模块
    支持HOG、SIFT传统特征提取和MobileNet浅层特征提取
    """

    def __init__(self, feature_type: str = 'hog', pca_dimension: int = 100):
        """
        初始化特征提取器
        :param feature_type: 特征类型，'hog', 'sift', 'mobilenet'
        :param pca_dimension: PCA降维维度
        """
        self.feature_type = feature_type.lower()
        self.pca_dimension = pca_dimension
        self.pca = PCA(n_components=pca_dimension)
        self.scaler = StandardScaler()

        # 初始化MobileNet模型
        if self.feature_type == 'mobilenet':
            self.model = mobilenet_v2(pretrained=True)
            # 冻结预训练权重
            for param in self.model.parameters():
                param.requires_grad = False
            # 移除最后的分类层，取倒数第二层作为特征提取器
            self.model = torch.nn.Sequential(*list(self.model.children())[:-1])
            self.model.eval()  # 设置为评估模式

            # 定义预处理变换
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])

    def extract_hog_features(self, image: np.ndarray) -> np.ndarray:
        """
        提取HOG特征
        :param image: 输入图像
        :return: HOG特征向量
        """
        # 如果图像是灰度图，保持形状
        if len(image.shape) == 3 and image.shape[-1] == 1:
            gray = image.squeeze()
        elif len(image.shape) == 3:
            gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # 确保图像是uint8类型
        gray = (gray * 255).astype(np.uint8)

        # HOG特征提取参数设置
        hog = cv2.HOGDescriptor(
            _winSize=(64, 64),
            _blockSize=(16, 16),
            _blockStride=(8, 8),
            _cellSize=(8, 8),
            _nbins=9
        )

        # 计算HOG特征
        # 调整图像大小以适应HOG描述符
        if gray.shape[0] < 64 or gray.shape[1] < 64:
            # 如果图像太小，放大
            gray = cv2.resize(gray, (64, 64))
        elif gray.shape[0] % 8 != 0 or gray.shape[1] % 8 != 0:
            # 调整大小为8的倍数
            h = gray.shape[0] - gray.shape[0] % 8
            w = gray.shape[1] - gray.shape[1] % 8
            gray = gray[:h, :w]

        features = hog.compute(gray)
        return features.flatten()

    def extract_sift_features(self, image: np.ndarray) -> np.ndarray:
        """
        提取SIFT特征
        :param image: 输入图像
        :return: SIFT特征向量（平均值或最大池化）
        """
        # 确保图像是灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = (image * 255).astype(np.uint8)

        # 创建SIFT对象
        sift = cv2.SIFT_create()

        # 检测关键点和计算描述符
        keypoints, descriptors = sift.detectAndCompute(gray, None)

        # 如果没有检测到关键点，返回零向量
        if descriptors is None or len(descriptors) == 0:
            return np.zeros(128)  # SIFT描述符是128维

        # 对所有描述符进行平均池化
        # 这是一种简单的聚合方法，适用于分类任务
        features = np.mean(descriptors, axis=0)
        return features

    def extract_mobilenet_features(self, image: np.ndarray) -> np.ndarray:
        """
        提取MobileNet浅层特征
        :param image: 输入图像
        :return: MobileNet特征向量
        """
        # 将图像从归一化范围[0,1]转换为uint8范围[0,255]
        if image.max() <= 1.0:
            image_uint8 = (image * 255).astype(np.uint8)
        else:
            image_uint8 = image.astype(np.uint8)

        # 确保图像是三维的 (H, W, C)
        if len(image_uint8.shape) == 2:
            image_uint8 = np.stack([image_uint8] * 3, axis=-1)  # 转换为RGB
        elif image_uint8.shape[-1] == 1:
            image_uint8 = np.concatenate([image_uint8, image_uint8, image_uint8], axis=-1)

        # 应用预处理变换
        try:
            tensor = self.transform(image_uint8)
            tensor = tensor.unsqueeze(0)  # 添加批次维度
        except Exception as e:
            print(f"Transform error: {e}")
            # 如果变换失败，返回零向量
            return np.zeros(1280)  # MobileNetV2倒数第二层的输出维度

        # 提取特征
        with torch.no_grad():
            features = self.model(tensor)
            features = features.view(features.size(0), -1)  # 展平

        # 转换为numpy数组
        features_np = features.numpy().flatten()
        return features_np

    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """
        根据设定的特征类型提取特征
        :param image: 输入图像
        :return: 特征向量
        """
        if self.feature_type == 'hog':
            features = self.extract_hog_features(image)
        elif self.feature_type == 'sift':
            features = self.extract_sift_features(image)
        elif self.feature_type == 'mobilenet':
            features = self.extract_mobilenet_features(image)
        else:
            raise ValueError(f"不支持的特征类型: {self.feature_type}")

        return features

    def fit_pca(self, features_list: List[np.ndarray]):
        """
        训练PCA模型
        :param features_list: 特征向量列表
        """
        if len(features_list) == 0:
            raise ValueError("特征列表不能为空")

        # 堆叠所有特征向量
        all_features = np.vstack(features_list)

        # 标准化特征
        standardized_features = self.scaler.fit_transform(all_features)

        # 拟合PCA
        if self.pca_dimension < standardized_features.shape[1]:
            self.pca.fit(standardized_features)
        else:
            # 如果PCA维度大于特征维度，则不降维
            print(f"警告: PCA维度({self.pca_dimension})大于特征维度({standardized_features.shape[1]})，跳过PCA降维")

    def apply_pca(self, features: np.ndarray) -> np.ndarray:
        """
        应用PCA降维
        :param features: 输入特征向量
        :return: 降维后的特征向量
        """
        if len(features.shape) == 1:
            features = features.reshape(1, -1)

        # 标准化特征
        standardized_features = self.scaler.transform(features)

        # 应用PCA
        if self.pca_dimension < features.shape[1]:
            reduced_features = self.pca.transform(standardized_features)
        else:
            # 如果PCA维度大于等于特征维度，则返回标准化后的原始特征
            reduced_features = standardized_features

        # 返回一维数组
        return reduced_features.flatten()

    def extract_and_reduce_features(self, image: np.ndarray) -> np.ndarray:
        """
        提取特征并应用PCA降维
        :param image: 输入图像
        :return: 降维后的特征向量
        """
        features = self.extract_features(image)
        reduced_features = self.apply_pca(features.reshape(1, -1))
        return reduced_features

    def save_model(self, filepath: str):
        """
        保存模型参数（PCA和scaler）
        :param filepath: 保存路径
        """
        model_data = {
            'pca': self.pca,
            'scaler': self.scaler,
            'feature_type': self.feature_type,
            'pca_dimension': self.pca_dimension
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

    def load_model(self, filepath: str):
        """
        加载模型参数（PCA和scaler）
        :param filepath: 加载路径
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.pca = model_data['pca']
        self.scaler = model_data['scaler']
        self.feature_type = model_data['feature_type']
        self.pca_dimension = model_data['pca_dimension']


def extract_features_batch(extractor: FeatureExtractor, images: List[np.ndarray]) -> List[np.ndarray]:
    """
    批量提取特征
    :param extractor: 特征提取器
    :param images: 图像列表
    :return: 特征向量列表
    """
    features_list = []
    for image in images:
        features = extractor.extract_features(image)
        features_list.append(features)
    return features_list