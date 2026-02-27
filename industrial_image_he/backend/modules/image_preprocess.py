import cv2
import numpy as np
from PIL import Image
import base64
import io
from typing import Union, Tuple, List
import os

class ImagePreprocessor:
    """
    工业图像数据预处理模块
    支持JPG/PNG/BMP格式图像读取，实现高斯滤波去噪、像素值归一化、尺寸统一、灰度化等功能
    """

    def __init__(self, target_size: Tuple[int, int] = (224, 224), grayscale: bool = True):
        """
        初始化图像预处理器
        :param target_size: 目标图像尺寸，默认(224, 224)
        :param grayscale: 是否转换为灰度图，默认True
        """
        self.target_size = target_size
        self.grayscale = grayscale

    def read_image(self, image_path: str) -> np.ndarray:
        """
        读取图像文件
        :param image_path: 图像文件路径
        :return: 图像numpy数组
        """
        try:
            # 使用OpenCV读取图像
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"无法读取图像文件: {image_path}")
            return image
        except Exception as e:
            raise ValueError(f"读取图像失败: {str(e)}")

    def preprocess_single_image(self, image: np.ndarray) -> np.ndarray:
        """
        预处理单张图像
        :param image: 输入图像(numpy数组)
        :return: 预处理后的图像
        """
        # 确保图像为彩色RGB格式进行处理
        if len(image.shape) == 3:
            # BGR转RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 统一尺寸
        resized_image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_AREA)

        # 高斯滤波去噪
        denoised_image = cv2.GaussianBlur(resized_image, (3, 3), 0)

        # 如果需要灰度化
        if self.grayscale and len(denoised_image.shape) == 3:
            denoised_image = cv2.cvtColor(denoised_image, cv2.COLOR_RGB2GRAY)
            # 重新调整形状为(H, W, 1)以保持一致性
            denoised_image = np.expand_dims(denoised_image, axis=-1)

        # 像素值归一化到[0,1]
        normalized_image = denoised_image.astype(np.float32) / 255.0

        return normalized_image

    def preprocess_batch(self, image_paths: List[str]) -> List[np.ndarray]:
        """
        批量预处理图像
        :param image_paths: 图像文件路径列表
        :return: 预处理后的图像列表
        """
        processed_images = []
        for path in image_paths:
            image = self.read_image(path)
            processed_image = self.preprocess_single_image(image)
            processed_images.append(processed_image)
        return processed_images

    def encode_image_to_base64(self, image: np.ndarray) -> str:
        """
        将图像数组编码为Base64字符串
        :param image: 图像数组
        :return: Base64编码的图像字符串
        """
        # 如果是归一化的浮点数，需要转换回uint8
        if image.dtype == np.float32:
            image_uint8 = (image * 255).astype(np.uint8)
        else:
            image_uint8 = image

        # 如果是灰度图且有3个维度，去掉最后一个维度
        if len(image_uint8.shape) == 3 and image_uint8.shape[-1] == 1:
            image_uint8 = image_uint8.squeeze(-1)

        # 转换为PIL图像
        pil_image = Image.fromarray(image_uint8.squeeze() if len(image_uint8.shape) == 3 and image_uint8.shape[-1] == 1 else image_uint8)

        # 保存到字节流
        buffer = io.BytesIO()
        pil_image.save(buffer, format="PNG")

        # 转换为Base64
        img_str = base64.b64encode(buffer.getvalue()).decode()
        return f"data:image/png;base64,{img_str}"

    def decode_base64_to_image(self, base64_str: str) -> np.ndarray:
        """
        将Base64字符串解码为图像数组
        :param base64_str: Base64编码的图像字符串
        :return: 图像numpy数组
        """
        # 移除可能的数据URL前缀
        if base64_str.startswith('data:image'):
            header, base64_str = base64_str.split(',', 1)

        # 解码Base64
        image_bytes = base64.b64decode(base64_str)
        image_buffer = io.BytesIO(image_bytes)

        # 使用PIL读取图像
        pil_image = Image.open(image_buffer)

        # 转换为numpy数组
        image_array = np.array(pil_image)

        # 如果是灰度图，增加一个维度使其成为(H, W, 1)
        if len(image_array.shape) == 2:
            image_array = np.expand_dims(image_array, axis=-1)

        # 归一化到[0,1]
        image_array = image_array.astype(np.float32) / 255.0

        return image_array

def batch_preprocess_from_folder(folder_path: str, target_size: Tuple[int, int] = (224, 224),
                                grayscale: bool = True) -> List[Tuple[str, np.ndarray]]:
    """
    从文件夹批量预处理所有支持格式的图像
    :param folder_path: 图像文件夹路径
    :param target_size: 目标图像尺寸
    :param grayscale: 是否转换为灰度图
    :return: (文件路径, 预处理图像)元组的列表
    """
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
    image_files = []

    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(supported_formats):
                image_files.append(os.path.join(root, file))

    preprocessor = ImagePreprocessor(target_size=target_size, grayscale=grayscale)
    results = []

    for image_path in image_files:
        try:
            image = preprocessor.read_image(image_path)
            processed_image = preprocessor.preprocess_single_image(image)
            results.append((image_path, processed_image))
        except Exception as e:
            print(f"处理图像 {image_path} 时出错: {str(e)}")
            continue

    return results