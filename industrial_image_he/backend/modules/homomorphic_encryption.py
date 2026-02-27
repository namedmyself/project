import tenseal as ts
import numpy as np
import json
import pickle
from typing import Union, List
import base64
import os

class HomomorphicEncryption:
    """
    同态加密核心模块
    封装同态加密类，包含密钥生成、保存、加载、销毁方法，支持BFV/CKKS方案
    """

    def __init__(self, scheme: str = 'BFV', poly_mod_degree: int = 4096,
                 coeff_mod_bit_sizes: List[int] = [27, 27, 27, 54, 27, 27, 27]):
        """
        初始化同态加密对象
        :param scheme: 加密方案，'BFV' 或 'CKKS'
        :param poly_mod_degree: 多项式模数度
        :param coeff_mod_bit_sizes: 系数模数位大小列表
        """
        self.scheme = scheme.upper()
        self.poly_mod_degree = poly_mod_degree
        self.coeff_mod_bit_sizes = coeff_mod_bit_sizes

        # 初始化加密上下文
        self.context = None
        self.secret_key = None
        self.public_key = None
        self._initialize_context()

    def _initialize_context(self):
        """初始化加密上下文"""
        if self.scheme == 'BFV':
            # BFV方案：用于整数运算
            self.context = ts.context(
                ts.SCHEME_TYPE.BFV,
                self.poly_mod_degree,
                int(1032193)  # 使用默认值
            )
        elif self.scheme == 'CKKS':
            # CKKS方案：用于浮点数运算
            self.context = ts.context(
                ts.SCHEME_TYPE.CKKS,
                self.poly_mod_degree,
                self.coeff_mod_bit_sizes
            )
            # 对于CKKS，我们需要缩放因子
            self.context.global_scale = 2 ** 30
        else:
            raise ValueError(f"不支持的加密方案: {self.scheme}")

        # 生成密钥
        self.context.generate_galois_keys()
        self.context.generate_relin_keys()

    def encrypt_vector(self, vector: Union[List[float], np.ndarray]) -> ts.CKKSVector:
        """
        加密向量
        :param vector: 待加密的向量
        :return: 加密后的密文向量
        """
        if isinstance(vector, np.ndarray):
            vector = vector.tolist()

        if self.scheme == 'BFV':
            # 对于BFV，需要转换为整数
            vector = [int(x * 1000) for x in vector]  # 缩放为整数
            return ts.bfv_vector(self.context, vector)
        elif self.scheme == 'CKKS':
            return ts.ckks_vector(self.context, vector)
        else:
            raise ValueError(f"不支持的加密方案: {self.scheme}")

    def decrypt_vector(self, encrypted_vector: ts.CKKSVector) -> List[float]:
        """
        解密向量
        :param encrypted_vector: 加密的向量
        :return: 解密后的明文向量
        """
        decrypted = encrypted_vector.decrypt()

        if self.scheme == 'BFV':
            # 对于BFV，需要反向缩放
            decrypted = [x / 1000.0 for x in decrypted]

        return decrypted

    def encrypt_matrix(self, matrix: Union[List[List[float]], np.ndarray]) -> ts.CKKSVector:
        """
        加密矩阵（展平为向量）
        :param matrix: 待加密的矩阵
        :return: 加密后的密文向量
        """
        if isinstance(matrix, np.ndarray):
            matrix = matrix.tolist()

        # 将矩阵展平为向量
        flattened = [item for row in matrix for item in row]
        return self.encrypt_vector(flattened)

    def decrypt_matrix(self, encrypted_matrix: ts.CKKSVector, rows: int, cols: int) -> List[List[float]]:
        """
        解密矩阵
        :param encrypted_matrix: 加密的矩阵
        :param rows: 行数
        :param cols: 列数
        :return: 解密后的明文矩阵
        """
        decrypted = self.decrypt_vector(encrypted_matrix)

        # 重塑为矩阵
        matrix = []
        for i in range(rows):
            row = decrypted[i * cols:(i + 1) * cols]
            matrix.append(row)

        return matrix

    def add_vectors(self, enc_vec1: ts.CKKSVector, enc_vec2: ts.CKKSVector) -> ts.CKKSVector:
        """
        密文向量加法
        :param enc_vec1: 第一个加密向量
        :param enc_vec2: 第二个加密向量
        :return: 加法结果的加密向量
        """
        return enc_vec1 + enc_vec2

    def multiply_vectors(self, enc_vec1: ts.CKKSVector, enc_vec2: ts.CKKSVector) -> ts.CKKSVector:
        """
        密文向量乘法
        :param enc_vec1: 第一个加密向量
        :param enc_vec2: 第二个加密向量
        :return: 乘法结果的加密向量
        """
        return enc_vec1 * enc_vec2

    def multiply_plain_vector(self, enc_vec: ts.CKKSVector, plain_vec: Union[List[float], np.ndarray]) -> ts.CKKSVector:
        """
        密文向量与明文向量乘法
        :param enc_vec: 加密向量
        :param plain_vec: 明文向量
        :return: 乘法结果的加密向量
        """
        if isinstance(plain_vec, np.ndarray):
            plain_vec = plain_vec.tolist()
        return enc_vec * plain_vec

    def power(self, enc_vec: ts.CKKSVector, exponent: int) -> ts.CKKSVector:
        """
        密文向量幂运算
        :param enc_vec: 加密向量
        :param exponent: 幂次
        :return: 幂运算结果的加密向量
        """
        result = enc_vec.copy()
        for _ in range(exponent - 1):
            result *= enc_vec
        return result

    def serialize_ciphertext(self, ciphertext: ts.CKKSVector) -> str:
        """
        序列化密文为JSON兼容格式
        :param ciphertext: 密文向量
        :return: 序列化后的字符串
        """
        serialized = ciphertext.serialize()
        # 将字节转换为base64编码的字符串
        encoded = base64.b64encode(serialized).decode('utf-8')
        return encoded

    def deserialize_ciphertext(self, serialized_str: str) -> ts.CKKSVector:
        """
        从序列化字符串恢复密文
        :param serialized_str: 序列化的密文字符串
        :return: 恢复的密文向量
        """
        # 将base64字符串解码为字节
        serialized_bytes = base64.b64decode(serialized_str.encode('utf-8'))
        return ts.lazy_ckks_vector_from(serialized_bytes).decrypt_copy(self.secret_key)

    def save_keys(self, keys_dir: str):
        """
        保存密钥对
        :param keys_dir: 保存密钥的目录
        """
        os.makedirs(keys_dir, exist_ok=True)

        # 保存公钥
        public_key_path = os.path.join(keys_dir, 'public.key')
        with open(public_key_path, 'wb') as f:
            f.write(self.context.serialize())

        # 保存私钥
        secret_key_path = os.path.join(keys_dir, 'secret.key')
        with open(secret_key_path, 'wb') as f:
            f.write(self.secret_key.serialize())

    def load_keys(self, keys_dir: str):
        """
        加载密钥对
        :param keys_dir: 包含密钥的目录
        """
        # 加载公钥
        public_key_path = os.path.join(keys_dir, 'public.key')
        with open(public_key_path, 'rb') as f:
            self.context = ts.context_from(f.read())

        # 加载私钥
        secret_key_path = os.path.join(keys_dir, 'secret.key')
        with open(secret_key_path, 'rb') as f:
            self.secret_key = ts.secret_key_from(f.read())

        # 恢复公钥
        self.context.secret_key = self.secret_key
        self.context.make_context_public()

    def get_scheme_info(self) -> dict:
        """
        获取当前加密方案信息
        :return: 方案信息字典
        """
        return {
            'scheme': self.scheme,
            'poly_mod_degree': self.poly_mod_degree,
            'coeff_mod_bit_sizes': self.coeff_mod_bit_sizes,
            'max_slots': self.context.slot_count() if hasattr(self.context, 'slot_count') else 'N/A'
        }

    def estimate_noise_budget(self, encrypted_vector: ts.CKKSVector) -> int:
        """
        估计噪声预算
        :param encrypted_vector: 加密向量
        :return: 噪声预算（比特数）
        """
        try:
            return encrypted_vector.noise_budget()
        except:
            return -1  # 无法估计时返回-1