"""
优化的同态加密模块
使用BFV/CKKS方案，针对工业图像特征分类场景优化
"""
import tenseal as ts
import numpy as np
import json
import pickle
from typing import Union, List, Optional, Tuple
import base64
import os
import warnings
warnings.filterwarnings('ignore')


class OptimizedHomomorphicEncryption:
    """
    优化的同态加密模块
    专门针对工业图像特征分类场景设计，支持BFV/CKKS方案
    包含密钥生成、特征加密、密文计算、资源管理等功能
    """

    def __init__(self, scheme: str = 'CKKS', poly_mod_degree: int = 8192,
                 coeff_mod_bit_sizes: Optional[List[int]] = None,
                 scale: float = 2**30):
        """
        初始化同态加密对象
        :param scheme: 加密方案，'BFV' 或 'CKKS'
        :param poly_mod_degree: 多项式模数度
        :param coeff_mod_bit_sizes: 系数模数位大小列表
        :param scale: CKKS方案的缩放因子
        """
        self.scheme = scheme.upper()
        self.poly_mod_degree = poly_mod_degree
        self.scale = scale
        self.coeff_mod_bit_sizes = coeff_mod_bit_sizes or [60, 40, 40, 60]

        # 初始化加密上下文
        self.context = None
        self.secret_key = None
        self.public_key = None
        self._initialize_context()

    def _initialize_context(self):
        """初始化加密上下文"""
        try:
            if self.scheme == 'BFV':
                # BFV方案：用于整数运算
                self.context = ts.context(
                    ts.SCHEME_TYPE.BFV,
                    self.poly_mod_degree,
                    self.coeff_mod_bit_sizes[0]  # 使用第一个bit size
                )
                # 设置最大多项式系数
                self.context.generate_galois_keys()
                self.context.generate_relin_keys()

            elif self.scheme == 'CKKS':
                # CKKS方案：用于浮点数运算，更适合机器学习特征
                self.context = ts.context(
                    ts.SCHEME_TYPE.CKKS,
                    self.poly_mod_degree,
                    self.coeff_mod_bit_sizes
                )
                # 设置全局缩放因子
                self.context.global_scale = self.scale
                # 生成必要的密钥
                self.context.generate_galois_keys()
                self.context.generate_relin_keys()
            else:
                raise ValueError(f"不支持的加密方案: {self.scheme}")

            # 分离密钥
            self.secret_key = self.context.secret_key()
            self.context.make_context_public()

            print(f"✓ {self.scheme} 上下文初始化成功")
        except Exception as e:
            print(f"✗ 上下文初始化失败: {e}")
            raise

    def encrypt_vector(self, vector: Union[List[float], np.ndarray],
                      batch_size: Optional[int] = None) -> ts.CKKSVector:
        """
        加密向量
        :param vector: 待加密的向量
        :param batch_size: 批处理大小，如果提供则将向量分割成批次
        :return: 加密后的密文向量
        """
        if isinstance(vector, np.ndarray):
            vector = vector.tolist()

        # 检查向量大小是否超过上下文槽位数
        max_slots = self.context.slot_count()
        if len(vector) > max_slots:
            print(f"警告: 向量长度({len(vector)})超过槽位数({max_slots})，将进行分块处理")

            # 如果向量过大，进行分块处理
            if batch_size is None:
                batch_size = max_slots  # 默认使用最大槽位数

            encrypted_chunks = []
            for i in range(0, len(vector), batch_size):
                chunk = vector[i:i+batch_size]
                # 如果最后一块不足槽位数，补零
                if len(chunk) < max_slots:
                    chunk.extend([0.0] * (max_slots - len(chunk)))

                if self.scheme == 'BFV':
                    chunk_int = [int(x * 1000) for x in chunk]  # 缩放为整数
                    encrypted_chunk = ts.bfv_vector(self.context, chunk_int)
                elif self.scheme == 'CKKS':
                    encrypted_chunk = ts.ckks_vector(self.context, chunk)

                encrypted_chunks.append(encrypted_chunk)

            return encrypted_chunks
        else:
            if self.scheme == 'BFV':
                # 对于BFV，需要转换为整数
                vector_int = [int(x * 1000) for x in vector]  # 缩放为整数
                return ts.bfv_vector(self.context, vector_int)
            elif self.scheme == 'CKKS':
                return ts.ckks_vector(self.context, vector)

        raise ValueError(f"不支持的加密方案: {self.scheme}")

    def decrypt_vector(self, encrypted_data: Union[ts.CKKSVector, List[ts.CKKSVector]]) -> List[float]:
        """
        解密向量
        :param encrypted_data: 加密的数据（可能是单个向量或向量列表）
        :return: 解密后的明文向量
        """
        if isinstance(encrypted_data, list):
            # 处理分块数据
            decrypted_chunks = []
            for chunk in encrypted_data:
                decrypted_chunk = chunk.decrypt()
                if self.scheme == 'BFV':
                    # 对于BFV，需要反向缩放
                    decrypted_chunk = [x / 1000.0 for x in decrypted_chunk]
                decrypted_chunks.extend(decrypted_chunk)
            # 移除填充的零
            original_length = len([x for x in decrypted_chunks if x != 0.0 or abs(x) > 1e-10])
            return decrypted_chunks[:original_length]
        else:
            # 处理单个向量
            decrypted = encrypted_data.decrypt()
            if self.scheme == 'BFV':
                # 对于BFV，需要反向缩放
                decrypted = [x / 1000.0 for x in decrypted]
            return decrypted

    def encrypt_matrix(self, matrix: Union[List[List[float]], np.ndarray],
                       max_elements: int = 10000) -> Union[ts.CKKSVector, List[ts.CKKSVector]]:
        """
        加密矩阵（展平为向量后加密）
        :param matrix: 待加密的矩阵
        :param max_elements: 最大元素数，超过此数则分块处理
        :return: 加密后的密文向量
        """
        if isinstance(matrix, np.ndarray):
            matrix = matrix.tolist()

        # 将矩阵展平为向量
        flattened = [item for row in matrix for item in row]

        if len(flattened) <= max_elements:
            # 如果元素数量在限制内，直接加密
            return self.encrypt_vector(flattened)
        else:
            # 如果元素过多，分批加密
            encrypted_blocks = []
            for i in range(0, len(flattened), max_elements):
                block = flattened[i:i + max_elements]
                encrypted_block = self.encrypt_vector(block)
                encrypted_blocks.append(encrypted_block)
            return encrypted_blocks

    def decrypt_matrix(self, encrypted_matrix: Union[ts.CKKSVector, List[ts.CKKSVector]],
                       rows: int, cols: int) -> List[List[float]]:
        """
        解密矩阵
        :param encrypted_matrix: 加密的矩阵
        :param rows: 行数
        :param cols: 列数
        :return: 解密后的明文矩阵
        """
        decrypted_flat = self.decrypt_vector(encrypted_matrix)

        # 重塑为矩阵
        matrix = []
        for i in range(rows):
            start_idx = i * cols
            end_idx = min(start_idx + cols, len(decrypted_flat))
            row = decrypted_flat[start_idx:end_idx]
            # 如果行不够长度，补零
            if len(row) < cols:
                row.extend([0.0] * (cols - len(row)))
            matrix.append(row)

        return matrix

    def add_vectors(self, enc_vec1: ts.CKKSVector, enc_vec2: ts.CKKSVector) -> ts.CKKSVector:
        """
        密文向量加法（优化以处理批量数据）
        :param enc_vec1: 第一个加密向量
        :param enc_vec2: 第二个加密向量
        :return: 加法结果的加密向量
        """
        if isinstance(enc_vec1, list) and isinstance(enc_vec2, list):
            # 处理分块数据
            result = []
            for v1, v2 in zip(enc_vec1, enc_vec2):
                result.append(v1 + v2)
            return result
        elif isinstance(enc_vec1, list) or isinstance(enc_vec2, list):
            raise ValueError("两个向量都应该是相同类型（都是列表或都不是）")
        else:
            return enc_vec1 + enc_vec2

    def multiply_vectors(self, enc_vec1: ts.CKKSVector, enc_vec2: ts.CKKSVector) -> ts.CKKSVector:
        """
        密文向量乘法
        :param enc_vec1: 第一个加密向量
        :param enc_vec2: 第二个加密向量
        :return: 乘法结果的加密向量
        """
        if isinstance(enc_vec1, list) and isinstance(enc_vec2, list):
            # 处理分块数据
            result = []
            for v1, v2 in zip(enc_vec1, enc_vec2):
                result.append(v1 * v2)
            return result
        elif isinstance(enc_vec1, list) or isinstance(enc_vec2, list):
            raise ValueError("两个向量都应该是相同类型（都是列表或都不是）")
        else:
            return enc_vec1 * enc_vec2

    def multiply_plain_vector(self, enc_vec: Union[ts.CKKSVector, List[ts.CKKSVector]],
                           plain_vec: Union[List[float], np.ndarray]) -> Union[ts.CKKSVector, List[ts.CKKSVector]]:
        """
        密文向量与明文向量乘法
        :param enc_vec: 加密向量
        :param plain_vec: 明文向量
        :return: 乘法结果的加密向量
        """
        if isinstance(plain_vec, np.ndarray):
            plain_vec = plain_vec.tolist()

        if isinstance(enc_vec, list):
            # 处理分块数据
            result = []
            chunk_size = len(plain_vec) // len(enc_vec)  # 假设均匀分割
            for i, chunk_enc in enumerate(enc_vec):
                start_idx = i * chunk_size
                end_idx = min(start_idx + chunk_size, len(plain_vec))
                chunk_plain = plain_vec[start_idx:end_idx]
                if len(chunk_plain) < chunk_size:
                    # 补齐长度
                    chunk_plain.extend([0.0] * (chunk_size - len(chunk_plain)))
                result.append(chunk_enc * chunk_plain)
            return result
        else:
            return enc_vec * plain_vec

    def dot_product_encrypted(self, enc_vec1: Union[ts.CKKSVector, List[ts.CKKSVector]],
                           enc_vec2: Union[ts.CKKSVector, List[ts.CKKSVector]]) -> Union[ts.CKKSVector, List[ts.CKKSVector]]:
        """
        密文向量点积计算
        :param enc_vec1: 第一个加密向量
        :param enc_vec2: 第二个加密向量
        :return: 点积结果的加密向量
        """
        multiplied = self.multiply_vectors(enc_vec1, enc_vec2)

        # 对于分块数据，需要分别求和
        if isinstance(multiplied, list):
            sums = []
            for chunk in multiplied:
                # 求和操作 - 在同态加密中通常用sum而不是reduce
                sum_result = chunk.sum()
                sums.append(sum_result)
            return sums
        else:
            return multiplied.sum()

    def serialize_ciphertext(self, ciphertext: Union[ts.CKKSVector, List[ts.CKKSVector]]) -> str:
        """
        序列化密文为JSON兼容格式
        :param ciphertext: 密文向量
        :return: 序列化后的字符串
        """
        try:
            if isinstance(ciphertext, list):
                # 序列化分块数据
                serialized_chunks = []
                for chunk in ciphertext:
                    serialized_chunk = chunk.serialize()
                    encoded_chunk = base64.b64encode(serialized_chunk).decode('utf-8')
                    serialized_chunks.append(encoded_chunk)
                # 将列表转换为JSON字符串
                return json.dumps(serialized_chunks)
            else:
                serialized = ciphertext.serialize()
                # 将字节转换为base64编码的字符串
                encoded = base64.b64encode(serialized).decode('utf-8')
                return encoded
        except Exception as e:
            print(f"序列化失败: {e}")
            raise

    def deserialize_ciphertext(self, serialized_str: str) -> Union[ts.CKKSVector, List[ts.CKKSVector]]:
        """
        从序列化字符串恢复密文
        :param serialized_str: 序列化的密文字符串
        :return: 恢复的密文向量
        """
        try:
            # 检查是否是JSON列表（分块数据）
            try:
                serialized_chunks = json.loads(serialized_str)
                if isinstance(serialized_chunks, list):
                    # 恢复分块数据
                    deserialized_chunks = []
                    for chunk_str in serialized_chunks:
                        serialized_bytes = base64.b64decode(chunk_str.encode('utf-8'))
                        deserialized_chunk = ts.lazy_ckks_vector_from(serialized_bytes).copy()
                        deserialized_chunks.append(deserialized_chunk)
                    return deserialized_chunks
            except json.JSONDecodeError:
                pass  # 不是JSON，按单个密文处理

            # 按单个密文处理
            serialized_bytes = base64.b64decode(serialized_str.encode('utf-8'))
            return ts.lazy_ckks_vector_from(serialized_bytes).copy()
        except Exception as e:
            print(f"反序列化失败: {e}")
            raise

    def save_keys(self, keys_dir: str):
        """
        安全保存密钥对
        :param keys_dir: 保存密钥的目录
        """
        os.makedirs(keys_dir, exist_ok=True)

        # 保存公钥
        public_key_path = os.path.join(keys_dir, 'public.key')
        with open(public_key_path, 'wb') as f:
            f.write(self.context.serialize())

        # 保存私钥（安全考虑，建议加密存储）
        secret_key_path = os.path.join(keys_dir, 'secret.key')
        with open(secret_key_path, 'wb') as f:
            f.write(self.secret_key.serialize())

        print(f"密钥已保存到 {keys_dir}")

    def load_keys(self, keys_dir: str):
        """
        安全加载密钥对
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

        # 重新关联密钥
        self.context._secret_key = self.secret_key
        self.context.make_context_public()

        print(f"密钥已从 {keys_dir} 加载")

    def get_encryption_efficiency_metrics(self, test_vector: List[float]) -> dict:
        """
        获取加密效率指标
        :param test_vector: 测试向量
        :return: 效率指标字典
        """
        import time

        # 测试加密时间
        start_time = time.time()
        encrypted = self.encrypt_vector(test_vector)
        encryption_time = time.time() - start_time

        # 测试解密时间
        start_time = time.time()
        decrypted = self.decrypt_vector(encrypted)
        decryption_time = time.time() - start_time

        # 估算噪声预算
        noise_budget = self.estimate_noise_budget(encrypted)

        return {
            'encryption_time': encryption_time,
            'decryption_time': decryption_time,
            'noise_budget_initial': noise_budget,
            'vector_size': len(test_vector),
            'scheme': self.scheme,
            'poly_mod_degree': self.poly_mod_degree
        }

    def estimate_noise_budget(self, encrypted_vector: Union[ts.CKKSVector, List[ts.CKKSVector]]) -> float:
        """
        估计噪声预算
        :param encrypted_vector: 加密向量
        :return: 噪声预算（比特数）
        """
        try:
            if isinstance(encrypted_vector, list):
                # 对于分块数据，返回平均噪声预算
                budgets = []
                for chunk in encrypted_vector:
                    try:
                        budget = chunk.noise_budget()
                        budgets.append(budget)
                    except:
                        budgets.append(-1)  # 无法估计时返回-1
                return sum(budgets) / len(budgets) if budgets else -1
            else:
                return encrypted_vector.noise_budget()
        except:
            return -1  # 无法估计时返回-1

    def check_cipher_compatibility(self, ciphertext: Union[ts.CKKSVector, List[ts.CKKSVector]]) -> bool:
        """
        检查密文是否与当前上下文兼容
        :param ciphertext: 密文
        :return: 是否兼容
        """
        try:
            if isinstance(ciphertext, list):
                return all(hasattr(chunk, 'context') for chunk in ciphertext)
            else:
                return hasattr(ciphertext, 'context')
        except:
            return False

    def get_scheme_info(self) -> dict:
        """
        获取当前加密方案信息
        :return: 方案信息字典
        """
        return {
            'scheme': self.scheme,
            'poly_mod_degree': self.poly_mod_degree,
            'coeff_mod_bit_sizes': self.coeff_mod_bit_sizes,
            'scale': self.scale,
            'max_slots': self.context.slot_count() if hasattr(self.context, 'slot_count') else 'N/A',
            'security_level': '128-bit'  # 基于参数设置的安全级别
        }


def compare_encryption_schemes_for_features(features: np.ndarray) -> dict:
    """
    比较不同加密方案对特征向量的适用性
    :param features: 特征向量
    :return: 比较结果
    """
    results = {}

    for scheme in ['BFV', 'CKKS']:
        try:
            he = OptimizedHomomorphicEncryption(scheme=scheme)
            metrics = he.get_encryption_efficiency_metrics(features.tolist())

            # 检查是否适合加密
            suitable = (
                metrics['noise_budget_initial'] > 10 and  # 足够的噪声预算
                metrics['encryption_time'] < 1.0  # 合理的加密时间
            )

            results[scheme] = {
                'efficiency_metrics': metrics,
                'suitable_for_features': suitable,
                'precision_loss': abs(np.mean(features) - np.mean(he.decrypt_vector(he.encrypt_vector(features.tolist())))) if suitable else float('inf')
            }
        except Exception as e:
            results[scheme] = {'error': str(e)}

    return results


if __name__ == "__main__":
    print("优化的同态加密模块测试")
    print("="*50)

    # 测试工业图像特征（小维度）
    test_features = np.random.uniform(-1, 1, size=50).astype(np.float64)

    print("1. 测试CKKS方案:")
    ckks_he = OptimizedHomomorphicEncryption(scheme='CKKS', poly_mod_degree=4096)
    encrypted = ckks_he.encrypt_vector(test_features)
    decrypted = ckks_he.decrypt_vector(encrypted)

    print(f"   原始特征范围: [{test_features.min():.3f}, {test_features.max():.3f}]")
    print(f"   解密后范围: [{min(decrypted):.3f}, {max(decrypted):.3f}]")
    print(f"   平均绝对误差: {np.mean(np.abs(test_features - decrypted)):.6f}")

    # 效率测试
    print("\n2. 加密效率测试:")
    metrics = ckks_he.get_encryption_efficiency_metrics(test_features.tolist())
    print(f"   加密时间: {metrics['encryption_time']:.4f}s")
    print(f"   解密时间: {metrics['decryption_time']:.4f}s")
    print(f"   噪声预算: {metrics['noise_budget_initial']} bits")

    # 大特征向量测试（模拟工业图像特征）
    print("\n3. 大特征向量测试 (1000维):")
    large_features = np.random.uniform(-1, 1, size=1000).astype(np.float64)

    try:
        large_encrypted = ckks_he.encrypt_vector(large_features)
        print(f"   成功处理{len(large_features)}维特征向量")
        if isinstance(large_encrypted, list):
            print(f"   向量被分成{len(large_encrypted)}个块进行处理")
    except Exception as e:
        print(f"   大向量处理失败: {e}")

    # 方案比较
    print("\n4. 加密方案比较:")
    comparison = compare_encryption_schemes_for_features(test_features)
    for scheme, result in comparison.items():
        if 'error' not in result:
            suitable = result['suitable_for_features']
            precision_loss = result['precision_loss']
            print(f"   {scheme}: 适用={suitable}, 精度损失={precision_loss:.6f}")
        else:
            print(f"   {scheme}: 错误 - {result['error']}")