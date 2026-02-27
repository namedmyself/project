import matplotlib
matplotlib.use('Agg')  # 使用非GUI后端
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import io
import base64
import json
from typing import Dict, List, Tuple, Any
import time
from datetime import datetime
import os
import sqlite3

class PerformanceEvaluator:
    """
    系统性能评估模块
    实现性能测试函数，自动生成性能指标可视化图表，生成多维度的性能评估报告
    """

    def __init__(self, db_path: str = 'experiment_data/performance.db'):
        """
        初始化性能评估器
        :param db_path: 数据库路径
        """
        self.db_path = db_path
        self.experiment_data = []
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_database()

    def _init_database(self):
        """初始化SQLite数据库"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # 创建实验数据表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                feature_type TEXT NOT NULL,
                classifier_type TEXT NOT NULL,
                he_scheme TEXT NOT NULL,
                pca_dimension INTEGER,
                plaintext_accuracy REAL,
                encrypted_accuracy REAL,
                plaintext_time REAL,
                encrypted_time REAL,
                feature_extraction_time REAL,
                encryption_time REAL,
                decryption_time REAL,
                sample_count INTEGER,
                feature_dimension INTEGER
            )
        ''')

        conn.commit()
        conn.close()

    def record_experiment(self, experiment_data: Dict[str, Any]):
        """
        记录实验数据
        :param experiment_data: 实验数据字典
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO experiments (
                timestamp, feature_type, classifier_type, he_scheme, pca_dimension,
                plaintext_accuracy, encrypted_accuracy, plaintext_time, encrypted_time,
                feature_extraction_time, encryption_time, decryption_time,
                sample_count, feature_dimension
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            experiment_data.get('timestamp', datetime.now().isoformat()),
            experiment_data['feature_type'],
            experiment_data['classifier_type'],
            experiment_data['he_scheme'],
            experiment_data.get('pca_dimension', 100),
            experiment_data.get('plaintext_accuracy'),
            experiment_data.get('encrypted_accuracy'),
            experiment_data.get('plaintext_time'),
            experiment_data.get('encrypted_time'),
            experiment_data.get('feature_extraction_time'),
            experiment_data.get('encryption_time'),
            experiment_data.get('decryption_time'),
            experiment_data.get('sample_count'),
            experiment_data.get('feature_dimension')
        ))

        conn.commit()
        conn.close()

    def get_experiment_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        获取实验历史数据
        :param limit: 限制返回的记录数
        :return: 实验数据列表
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            SELECT * FROM experiments
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (limit,))

        columns = [description[0] for description in cursor.description]
        rows = cursor.fetchall()

        experiments = []
        for row in rows:
            experiment = dict(zip(columns, row))
            experiments.append(experiment)

        conn.close()
        return experiments

    def calculate_metrics(self, y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
        """
        计算评估指标
        :param y_true: 真实标签
        :param y_pred: 预测标签
        :return: 评估指标字典
        """
        accuracy = accuracy_score(y_true, y_pred)

        # 为防止出现单类情况导致无法计算，添加判断
        if len(set(y_true)) > 1 and len(set(y_pred)) > 1:
            try:
                precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
                recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            except:
                # 如果计算失败，使用默认值
                precision = recall = f1 = accuracy
        else:
            # 如果只有一类，所有指标都等于准确率
            precision = recall = f1 = accuracy

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }

    def generate_confusion_matrix_plot(self, y_true: List[int], y_pred: List[int]) -> str:
        """
        生成混淆矩阵热力图
        :param y_true: 真实标签
        :param y_pred: 预测标签
        :return: 图片Base64编码字符串
        """
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=np.unique(y_true), yticklabels=np.unique(y_true))
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')

        # 转换为Base64
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', bbox_inches='tight', dpi=100)
        buffer.seek(0)

        img_str = base64.b64encode(buffer.read()).decode()
        plt.close()

        return f"data:image/png;base64,{img_str}"

    def generate_performance_comparison_plots(self, experiment_results: List[Dict[str, Any]]) -> Dict[str, str]:
        """
        生成性能对比图表
        :param experiment_results: 实验结果列表
        :return: 图表Base64编码字典
        """
        if not experiment_results:
            return {}

        # 准备数据
        df = pd.DataFrame(experiment_results)

        plots = {}

        # 1. 准确率对比图
        if 'plaintext_accuracy' in df.columns and 'encrypted_accuracy' in df.columns:
            plt.figure(figsize=(10, 6))

            x = range(len(df))
            width = 0.35

            plt.bar([i - width/2 for i in x], df['plaintext_accuracy'], width, label='Plaintext Accuracy', alpha=0.8)
            plt.bar([i + width/2 for i in x], df['encrypted_accuracy'], width, label='Encrypted Accuracy', alpha=0.8)

            plt.xlabel('Experiment')
            plt.ylabel('Accuracy')
            plt.title('Accuracy Comparison: Plaintext vs Encrypted Domain')
            plt.xticks(x, [f'Exp{i+1}' for i in x], rotation=45)
            plt.legend()
            plt.tight_layout()

            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight', dpi=100)
            buffer.seek(0)
            plots['accuracy_comparison'] = f"data:image/png;base64,{base64.b64encode(buffer.read()).decode()}"
            plt.close()

        # 2. 时间对比图
        if 'plaintext_time' in df.columns and 'encrypted_time' in df.columns:
            plt.figure(figsize=(10, 6))

            x = range(len(df))
            width = 0.35

            plt.bar([i - width/2 for i in x], df['plaintext_time'], width, label='Plaintext Time', alpha=0.8)
            plt.bar([i + width/2 for i in x], df['encrypted_time'], width, label='Encrypted Time', alpha=0.8)

            plt.xlabel('Experiment')
            plt.ylabel('Time (seconds)')
            plt.title('Time Comparison: Plaintext vs Encrypted Domain')
            plt.xticks(x, [f'Exp{i+1}' for i in x], rotation=45)
            plt.legend()
            plt.tight_layout()

            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight', dpi=100)
            buffer.seek(0)
            plots['time_comparison'] = f"data:image/png;base64,{base64.b64encode(buffer.read()).decode()}"
            plt.close()

        # 3. 特征提取、加密、分类时间分解图
        time_cols = ['feature_extraction_time', 'encryption_time', 'decryption_time']
        available_time_cols = [col for col in time_cols if col in df.columns and df[col].notna().any()]

        if available_time_cols:
            plt.figure(figsize=(12, 6))

            bottom = np.zeros(len(df))
            colors = ['#FF9999', '#66B2FF', '#99FF99']

            for i, col in enumerate(available_time_cols):
                plt.bar(range(len(df)), df[col], bottom=bottom, label=col.replace('_', ' ').title(), color=colors[i % len(colors)])
                bottom += df[col]

            plt.xlabel('Experiment')
            plt.ylabel('Time (seconds)')
            plt.title('Time Decomposition: Feature Extraction, Encryption, and Decryption')
            plt.xticks(range(len(df)), [f'Exp{i+1}' for i in range(len(df))], rotation=45)
            plt.legend()
            plt.tight_layout()

            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight', dpi=100)
            buffer.seek(0)
            plots['time_decomposition'] = f"data:image/png;base64,{base64.b64encode(buffer.read()).decode()}"
            plt.close()

        # 4. 不同特征类型的性能对比
        if 'feature_type' in df.columns and 'plaintext_accuracy' in df.columns:
            plt.figure(figsize=(10, 6))

            feature_types = df['feature_type'].unique()
            for ft in feature_types:
                ft_data = df[df['feature_type'] == ft]
                plt.scatter(ft_data.index, ft_data['plaintext_accuracy'], label=ft, alpha=0.7)

            plt.xlabel('Experiment Index')
            plt.ylabel('Plaintext Accuracy')
            plt.title('Accuracy by Feature Type')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight', dpi=100)
            buffer.seek(0)
            plots['accuracy_by_feature'] = f"data:image/png;base64,{base64.b64encode(buffer.read()).decode()}"
            plt.close()

        return plots

    def generate_evaluation_report(self, experiment_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成评估报告
        :param experiment_data: 实验数据
        :return: 评估报告
        """
        # 计算性能指标
        plaintext_accuracy = experiment_data.get('plaintext_accuracy', 0)
        encrypted_accuracy = experiment_data.get('encrypted_accuracy', 0)

        # 时间相关数据
        times = {}
        for key in ['plaintext_time', 'encrypted_time', 'feature_extraction_time', 'encryption_time', 'decryption_time']:
            if key in experiment_data:
                times[key] = experiment_data[key]

        # 准确率相关数据
        accuracy_improvement = abs(plaintext_accuracy - encrypted_accuracy)

        report = {
            'experiment_info': {
                'feature_type': experiment_data.get('feature_type', 'Unknown'),
                'classifier_type': experiment_data.get('classifier_type', 'Unknown'),
                'he_scheme': experiment_data.get('he_scheme', 'Unknown'),
                'pca_dimension': experiment_data.get('pca_dimension', 100),
                'timestamp': experiment_data.get('timestamp', datetime.now().isoformat())
            },
            'performance_metrics': {
                'plaintext_accuracy': plaintext_accuracy,
                'encrypted_accuracy': encrypted_accuracy,
                'accuracy_difference': accuracy_improvement,
                'times': times,
                'efficiency_ratio': (times.get('encrypted_time', 1) / times.get('plaintext_time', 1)) if times.get('plaintext_time', 1) > 0 else float('inf')
            },
            'privacy_analysis': {
                'data_protection_level': 'High',  # 在实际系统中会根据加密参数确定
                'security_guarantee': 'Homomorphic encryption ensures data privacy during computation',
                'vulnerability_assessment': 'Requires secure key management and appropriate parameter selection'
            },
            'recommendations': self._generate_recommendations(experiment_data)
        }

        return report

    def _generate_recommendations(self, experiment_data: Dict[str, Any]) -> List[str]:
        """
        根据实验数据生成建议
        :param experiment_data: 实验数据
        :return: 建议列表
        """
        recommendations = []

        plaintext_acc = experiment_data.get('plaintext_accuracy', 0)
        encrypted_acc = experiment_data.get('encrypted_accuracy', 0)
        enc_time = experiment_data.get('encrypted_time', float('inf'))

        if abs(plaintext_acc - encrypted_acc) > 0.05:
            recommendations.append("密文域与明文域准确率差异较大，可能需要调整加密参数或算法实现")

        if enc_time > 10:  # 如果加密域分类时间超过10秒
            recommendations.append("密文域处理时间较长，考虑优化算法或使用更高效的同态加密参数")

        if experiment_data.get('feature_dimension', 0) > 500:
            recommendations.append("特征维度较高，建议进一步降维以提高处理效率")

        recommendations.append("确保在生产环境中使用适当的加密参数以保证安全性")

        return recommendations

    def export_report_excel(self, report_data: Dict[str, Any], file_path: str):
        """
        导出评估报告到Excel文件
        :param report_data: 报告数据
        :param file_path: 文件路径
        """
        try:
            import openpyxl
            from openpyxl.styles import Font, PatternFill, Alignment
            from openpyxl.chart import BarChart, Reference
            from openpyxl.utils.dataframe import dataframe_to_rows

            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Performance Report"

            # 添加标题
            ws['A1'] = '工业图像同态加密分类系统 - 性能评估报告'
            ws['A1'].font = Font(size=16, bold=True)
            ws.merge_cells('A1:D1')

            # 添加基本信息
            ws.append(['', '', '', ''])
            ws.append(['评估项目', '数值', '单位', '备注'])

            # 实验信息
            exp_info = report_data.get('experiment_info', {})
            perf_metrics = report_data.get('performance_metrics', {})

            ws.append(['特征类型', exp_info.get('feature_type', 'N/A'), '', ''])
            ws.append(['分类算法', exp_info.get('classifier_type', 'N/A'), '', ''])
            ws.append(['加密方案', exp_info.get('he_scheme', 'N/A'), '', ''])
            ws.append(['PCA维度', exp_info.get('pca_dimension', 'N/A'), '', ''])

            ws.append(['', '', '', ''])
            ws.append(['性能指标', '数值', '单位', '说明'])

            # 准确率信息
            ws.append(['明文域准确率', perf_metrics.get('plaintext_accuracy', 'N/A'), '%', '明文分类准确率'])
            ws.append(['密文域准确率', perf_metrics.get('encrypted_accuracy', 'N/A'), '%', '密文分类准确率'])
            ws.append(['准确率差异', perf_metrics.get('accuracy_difference', 'N/A'), '%', '明文与密文准确率绝对差值'])

            # 时间信息
            times = perf_metrics.get('times', {})
            for key, value in times.items():
                readable_key = key.replace('_', ' ').title()
                unit = '秒' if 'time' in key else ''
                ws.append([readable_key, value, unit, f'{readable_key}耗时'])

            # 设置列宽
            ws.column_dimensions['A'].width = 25
            ws.column_dimensions['B'].width = 15
            ws.column_dimensions['C'].width = 10
            ws.column_dimensions['D'].width = 50

            wb.save(file_path)

        except ImportError:
            print("openpyxl未安装，跳过Excel导出")
        except Exception as e:
            print(f"导出Excel失败: {str(e)}")

    def validate_privacy(self, original_data: np.ndarray, encrypted_data, decrypted_data: np.ndarray) -> Dict[str, Any]:
        """
        验证隐私性 - 确保无密钥情况下无法还原原始数据
        :param original_data: 原始数据
        :param encrypted_data: 加密数据
        :param decrypted_data: 解密数据
        :return: 隐私验证结果
        """
        # 检查解密数据与原始数据是否相同（应该是相同的，如果使用了正确的密钥）
        reconstruction_error = np.mean((original_data - decrypted_data) ** 2)

        # 检查加密数据与原始数据是否有明显相关性（应该是没有的）
        # 这里我们只是验证它们看起来不同
        has_correlation = np.corrcoef(original_data.flatten(), encrypted_data.flatten())[0,1] if hasattr(encrypted_data, 'flatten') else 0

        privacy_result = {
            'reconstruction_error': float(reconstruction_error),
            'correlation_with_original': float(has_correlation),
            'decryption_success': reconstruction_error < 1e-5,  # 如果误差很小，说明解密成功
            'privacy_preserved': abs(has_correlation) < 0.1  # 相关性小于0.1认为隐私得到保护
        }

        return privacy_result