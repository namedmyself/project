# 基于同态加密的工业图像数据特征分类系统

## 项目概述

本项目是一个基于同态加密的工业图像数据特征分类系统，采用轻量级前后端分离架构开发，实现了用户账号密码登录验证的权限管控功能。系统完成了工业图像预处理-特征提取-同态加密-密文域分类-性能评估的端到端流程，在密文域完成特征分类计算，确保不泄露原始图像和特征数据，同时实现明文/密文分类结果对比和系统性能可视化。

## 技术架构

- **后端**: Flask + SQLite + TenSEAL
- **前端**: HTML5 + CSS3 + JavaScript
- **特征提取**: OpenCV, PyTorch (MobileNet)
- **同态加密**: TenSEAL (BFV/CKKS方案)
- **机器学习**: Scikit-learn (SVM/KNN)
- **数据可视化**: Matplotlib, Seaborn

## 系统特性

1. **模块化设计**:
   - 用户登录验证模块
   - 图像预处理模块
   - 特征提取模块 (HOG/SIFT/MobileNet)
   - 同态加密模块 (BFV/CKKS)
   - 密文域分类模块 (SVM/KNN)
   - 性能评估模块

2. **安全性保障**:
   - 密码加密存储 (bcrypt)
   - 会话管理
   - 接口权限控制
   - 同态加密保证数据隐私

3. **性能优化**:
   - PCA特征降维
   - 批量处理能力
   - 轻量化模型

## 环境要求

- Windows 11
- Python 3.8+
- pip包管理器

## 快速开始

### 1. 克隆项目

```bash
git clone <repository-url>
cd industrial_image_he
```

### 2. 创建虚拟环境并激活

```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

> **注意**: 在Windows 11环境下，TenSEAL的安装可能会遇到一些问题。如果遇到问题，请尝试：
> ```bash
> pip install --upgrade setuptools wheel
> pip install tenseal
> ```
> 如果仍有问题，可以先跳过TenSEAL的安装，后续手动安装。

### 4. 配置环境变量

复制 `.env.example` 为 `.env` 并根据需要修改配置：

```bash
cp .env.example .env
```

### 5. 启动后端服务

```bash
cd backend
python run.py
```

服务将启动在 `http://localhost:5000`

### 6. 访问前端界面

打开浏览器访问 `http://localhost:5000`，系统会自动重定向到登录页面。

## 默认账户

- **用户名**: admin
- **密码**: admin123

## 使用说明

### 登录系统
1. 访问前端登录页面
2. 使用默认账户或已注册的账户登录
3. 登录成功后进入系统主界面

### 主要功能

#### 1. 图像上传
- 支持JPG/PNG/BMP格式图像
- 可单张或多张批量上传

#### 2. 参数配置
- 选择加密方案 (BFV/CKKS)
- 选择特征类型 (HOG/SIFT/MobileNet)
- 选择分类算法 (SVM/KNN)
- 设置PCA降维维度

#### 3. 功能操作
- **一键全流程**: 自动完成预处理→特征提取→分类
- **分步操作**: 可独立执行每个步骤
- **批量处理**: 支持多图像同时处理

#### 4. 结果展示
- 显示原始图像和预处理后图像
- 展示特征提取结果
- 对比明文域和密文域分类结果
- 性能指标可视化

## API接口

系统提供以下API接口：

### 认证相关
- `POST /api/auth/login` - 用户登录
- `POST /api/auth/logout` - 用户登出
- `GET /api/auth/check_session` - 检查会话

### 图像处理相关
- `POST /api/image_process/preprocess` - 图像预处理
- `POST /api/image_process/batch_preprocess` - 批量图像预处理

### 特征提取相关
- `POST /api/feature_extract/extract_feature` - 特征提取
- `POST /api/feature_extract/fit_pca` - 训练PCA模型
- `POST /api/feature_extract/apply_pca` - 应用PCA降维

### 加密相关
- `POST /api/encryption/encrypt` - 同态加密
- `POST /api/encryption/decrypt` - 同态解密
- `POST /api/encryption/compute` - 密文计算

### 分类相关
- `POST /api/classification/train` - 训练分类器
- `POST /api/classification/predict` - 分类预测

### 评估相关
- `POST /api/evaluation/evaluate` - 性能评估

## 测试

运行单元测试：

```bash
cd test
python -m pytest test.py -v
```

运行端到端演示：

```bash
cd test
python demo.py
```

## 性能评估

系统提供全面的性能评估功能：

1. **准确性对比**: 明文域vs密文域分类准确性
2. **时间分析**: 各阶段处理时间统计
3. **资源占用**: 内存、计算资源使用情况
4. **可视化报告**: 图表化展示性能指标

## 项目结构

```
industrial_image_he/
├── backend/                # 后端代码目录
│   ├── __init__.py         # Flask应用初始化
│   ├── config.py           # 配置文件
│   ├── models/             # 数据模型
│   │   └── user.py         # 用户模型
│   ├── modules/            # 核心算法模块
│   │   ├── image_preprocess.py      # 图像预处理
│   │   ├── feature_extraction.py    # 特征提取
│   │   ├── homomorphic_encryption.py # 同态加密
│   │   ├── encrypted_classification.py # 密文分类
│   │   └── performance_evaluation.py # 性能评估
│   ├── api/                # API接口封装
│   ├── utils/              # 工具函数
│   │   └── auth_utils.py   # 认证工具
│   ├── database/           # SQLite数据库
│   ├── saved_models/       # 保存的模型
│   ├── experiment_data/    # 实验数据
│   └── run.py              # 启动文件
├── frontend/               # 前端代码目录
│   ├── login.html          # 登录页面
│   ├── index.html          # 主功能页面
│   ├── css/
│   │   └── style.css       # 样式文件
│   └── js/
│       └── utils.js        # 工具函数
├── test/                   # 测试代码
│   ├── test.py             # 单元测试
│   ├── demo.py             # 演示脚本
│   └── test_images/        # 测试图像
├── requirements.txt        # 依赖包列表
├── README.md               # 项目说明
└── .env                    # 环境变量配置
```

## 安全注意事项

1. **生产环境部署时**:
   - 更换默认管理员密码
   - 使用强密钥替换SECRET_KEY
   - 配置HTTPS
   - 限制API访问权限

2. **密钥管理**:
   - 妥善保管同态加密密钥
   - 定期轮换密钥
   - 使用硬件安全模块(HSM)存储关键密钥

## 故障排除

### 常见问题

1. **TenSEAL安装失败**:
   - 确保已安装Visual Studio Build Tools
   - 尝试使用预编译版本: `pip install --only-binary=tenseal tenseal`

2. **端口被占用**:
   - 更改run.py中的端口号
   - 或终止占用端口的进程

3. **权限错误**:
   - 确认已登录系统
   - 检查API访问权限

### 日志查看

系统日志位于 `backend/logs/` 目录下，可根据时间戳查看相应的运行日志。

## 开发者指南

### 添加新功能

1. 新功能应遵循现有的模块化设计
2. 所有API接口必须包含认证检查
3. 编写相应的单元测试
4. 更新API文档

### 贡献代码

1. Fork项目
2. 创建功能分支
3. 提交更改
4. 发起Pull Request

## 许可证

本项目仅供学术研究和技术演示使用。

## 致谢

- 感谢TenSEAL库提供了同态加密功能
- 感谢Flask社区提供的Web框架支持
- 感谢开源社区的各种工具和库的支持