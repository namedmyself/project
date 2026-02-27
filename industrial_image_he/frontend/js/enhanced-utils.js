/**
 * 优化的前端API请求和交互适配类
 * 针对工业图像同态加密分类系统设计
 */

/**
 * API客户端类 - 优化的错误处理和请求管理
 */
class OptimizedApiClient {
    constructor(baseUrl = '') {
        this.baseUrl = baseUrl;
        this.defaultHeaders = {
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        };
        this.requestQueue = [];  // 请求队列管理
        this.isProcessing = false;
    }

    /**
     * 通用请求方法 - 带有重试和错误处理
     */
    async request(endpoint, method = 'GET', data = null, retries = 3) {
        const url = `${this.baseUrl}${endpoint}`;
        const config = {
            method,
            headers: { ...this.defaultHeaders },
        };

        if (data) {
            config.body = JSON.stringify(data);
        }

        // 请求拦截 - 显示加载状态
        this.showLoadingIndicator();

        let lastError;
        for (let attempt = 1; attempt <= retries; attempt++) {
            try {
                const response = await fetch(url, config);

                // 隐藏加载状态
                this.hideLoadingIndicator();

                // 处理不同的响应状态
                if (response.status === 401) {
                    // 未授权 - 重定向到登录页
                    UIManager.showMessage('会话已过期，请重新登录', 'error');
                    setTimeout(() => {
                        window.location.href = '/login';
                    }, 1500);
                    throw new Error('Unauthorized');
                }

                if (!response.ok) {
                    const errorText = await response.text();
                    let errorMessage = `HTTP error! status: ${response.status}`;

                    try {
                        const errorJson = JSON.parse(errorText);
                        errorMessage = errorJson.message || errorJson.error || errorMessage;
                    } catch (e) {
                        // 如果不是JSON格式，使用原始文本
                    }

                    throw new Error(errorMessage);
                }

                return await response.json();
            } catch (error) {
                lastError = error;
                console.warn(`API request attempt ${attempt} failed for ${url}:`, error);

                if (attempt < retries) {
                    // 指数退避重试
                    await this.delay(Math.pow(2, attempt) * 1000);
                }
            }
        }

        // 隐藏加载状态
        this.hideLoadingIndicator();

        throw lastError;
    }

    /**
     * 带进度回调的文件上传
     */
    async uploadWithProgress(endpoint, formData, onProgress = null) {
        return new Promise((resolve, reject) => {
            const xhr = new XMLHttpRequest();

            xhr.upload.addEventListener('progress', (event) => {
                if (event.lengthComputable && onProgress) {
                    const percentComplete = (event.loaded / event.total) * 100;
                    onProgress(percentComplete);
                }
            });

            xhr.addEventListener('load', () => {
                if (xhr.status >= 200 && xhr.status < 300) {
                    try {
                        const response = JSON.parse(xhr.responseText);
                        resolve(response);
                    } catch (e) {
                        resolve(xhr.responseText);
                    }
                } else {
                    reject(new Error(`Upload failed: ${xhr.statusText}`));
                }
            });

            xhr.addEventListener('error', () => {
                reject(new Error('Upload failed due to network error'));
            });

            xhr.open('POST', `${this.baseUrl}${endpoint}`);
            xhr.send(formData);
        });
    }

    /**
     * GET请求
     */
    get(endpoint) {
        return this.request(endpoint, 'GET');
    }

    /**
     * POST请求
     */
    post(endpoint, data) {
        return this.request(endpoint, 'POST', data);
    }

    /**
     * PUT请求
     */
    put(endpoint, data) {
        return this.request(endpoint, 'PUT', data);
    }

    /**
     * DELETE请求
     */
    delete(endpoint) {
        return this.request(endpoint, 'DELETE');
    }

    /**
     * 延迟函数
     */
    delay(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }

    /**
     * 显示加载指示器
     */
    showLoadingIndicator() {
        // 可以在这里添加全局加载指示器
        document.body.classList.add('loading');
    }

    /**
     * 隐藏加载指示器
     */
    hideLoadingIndicator() {
        document.body.classList.remove('loading');
    }
}

/**
 * 工业图像处理器 - 优化的图像处理功能
 */
class IndustrialImageProcessor {
    constructor() {
        this.supportedImageTypes = ['image/jpeg', 'image/png', 'image/bmp', 'image/tiff'];
        this.maxFileSize = 10 * 1024 * 1024; // 10MB
    }

    /**
     * 验证图像文件
     */
    validateImageFile(file) {
        // 检查文件类型
        if (!this.supportedImageTypes.includes(file.type)) {
            return {
                valid: false,
                error: '不支持的图像格式。请上传 JPEG、PNG、BMP 或 TIFF 格式的图像。'
            };
        }

        // 检查文件大小
        if (file.size > this.maxFileSize) {
            return {
                valid: false,
                error: `文件过大 (${(file.size / (1024*1024)).toFixed(2)}MB)。最大支持 10MB。`
            };
        }

        return { valid: true };
    }

    /**
     * 将文件转换为Base64 - 带有压缩选项
     */
    async fileToBase64(file, compress = true, quality = 0.8) {
        if (compress && file.size > 1024 * 1024) { // 如果文件大于1MB，进行压缩
            return await this.compressAndConvert(file, quality);
        }

        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result.split(',')[1]); // 只返回base64部分
            reader.onerror = reject;
            reader.readAsDataURL(file);
        });
    }

    /**
     * 压缩图像并转换为Base64
     */
    async compressAndConvert(file, quality = 0.8) {
        return new Promise((resolve, reject) => {
            const canvas = document.createElement('canvas');
            const ctx = canvas.getContext('2d');
            const img = new Image();

            img.onload = () => {
                // 计算新尺寸（保持宽高比）
                const maxWidth = 1024;
                const maxHeight = 1024;
                let { width, height } = img;

                if (width > height) {
                    if (width > maxWidth) {
                        height *= maxWidth / width;
                        width = maxWidth;
                    }
                } else {
                    if (height > maxHeight) {
                        width *= maxHeight / height;
                        height = maxHeight;
                    }
                }

                canvas.width = width;
                canvas.height = height;

                ctx.drawImage(img, 0, 0, width, height);

                // 转换为base64
                const base64 = canvas.toDataURL(file.type, quality);
                resolve(base64.split(',')[1]); // 只返回base64部分
            };

            img.onerror = reject;
            img.src = URL.createObjectURL(file);
        });
    }

    /**
     * 预处理工业图像
     */
    async preprocessIndustrialImage(file) {
        // 验证文件
        const validation = this.validateImageFile(file);
        if (!validation.valid) {
            throw new Error(validation.error);
        }

        // 转换为base64
        const base64Data = await this.fileToBase64(file);

        return {
            filename: file.name,
            type: file.type,
            size: file.size,
            base64: base64Data,
            timestamp: new Date().toISOString()
        };
    }

    /**
     * 批量处理图像文件
     */
    async processImageBatch(files) {
        const processedImages = [];

        for (let i = 0; i < files.length; i++) {
            try {
                const processed = await this.preprocessIndustrialImage(files[i]);
                processedImages.push(processed);

                // 更新进度
                const progress = ((i + 1) / files.length) * 100;
                console.log(`Processing image ${i + 1}/${files.length}, ${Math.round(progress)}% complete`);
            } catch (error) {
                console.error(`Error processing image ${files[i].name}:`, error);
                processedImages.push({
                    filename: files[i].name,
                    error: error.message
                });
            }
        }

        return processedImages;
    }

    /**
     * 显示图像预览
     */
    static showImagePreview(src, containerId) {
        const container = document.getElementById(containerId);
        if (!container) return;

        const img = document.createElement('img');
        img.src = typeof src === 'string' && !src.startsWith('data:') ? `data:image/jpeg;base64,${src}` : src;
        img.style.maxWidth = '100%';
        img.style.maxHeight = '300px';
        img.style.borderRadius = '8px';
        img.style.boxShadow = '0 2px 8px rgba(0,0,0,0.1)';
        img.alt = 'Image Preview';

        container.innerHTML = '';
        container.appendChild(img);
    }
}

/**
 * 特征处理器 - 优化的特征处理功能
 */
class IndustrialFeatureProcessor {
    constructor() {
        this.featureHistory = [];  // 存储特征历史
    }

    /**
     * 格式化特征向量显示
     */
    static formatFeatures(features, maxLength = 10) {
        if (!Array.isArray(features)) {
            return features?.toString() || 'N/A';
        }

        if (features.length <= maxLength) {
            return `[${features.map(f => Number.isFinite(f) ? f.toFixed(4) : f).join(', ')}]`;
        }

        return `[${features.slice(0, maxLength).map(f => Number.isFinite(f) ? f.toFixed(4) : f).join(', ')}, ...] (共${features.length}维)`;
    }

    /**
     * 分析特征质量
     */
    static analyzeFeatures(features) {
        if (!Array.isArray(features) || features.length === 0) {
            return {
                isValid: false,
                message: '特征向量为空或无效'
            };
        }

        // 检查数值有效性
        const invalidValues = features.filter(f => !Number.isFinite(f));
        if (invalidValues.length > 0) {
            return {
                isValid: false,
                message: `特征向量包含无效值: ${invalidValues.length} 个`,
                invalidCount: invalidValues.length
            };
        }

        // 计算基本统计
        const min = Math.min(...features);
        const max = Math.max(...features);
        const mean = features.reduce((sum, val) => sum + val, 0) / features.length;
        const variance = features.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / features.length;
        const stdDev = Math.sqrt(variance);

        return {
            isValid: true,
            statistics: {
                min,
                max,
                range: max - min,
                mean,
                stdDev,
                dimension: features.length
            },
            message: '特征向量质量良好'
        };
    }

    /**
     * 评估特征适配性（用于同态加密）
     */
    static evaluateEncryptionSuitability(features) {
        const analysis = this.analyzeFeatures(features);

        if (!analysis.isValid) {
            return {
                suitable: false,
                reason: analysis.message,
                score: 0
            };
        }

        const { statistics } = analysis;

        // 评估指标
        const rangeScore = Math.max(0, 1 - (statistics.range / 100)); // 数值范围越小越好
        const dimensionScore = Math.max(0, 1 - (statistics.dimension / 1000)); // 维度不宜过高
        const stdScore = Math.max(0, 1 - (statistics.stdDev / 10)); // 标准差不宜过大

        const suitabilityScore = Math.min(1, (rangeScore + dimensionScore + stdScore) / 3);

        return {
            suitable: suitabilityScore > 0.5,
            score: suitabilityScore,
            reason: suitabilityScore > 0.5 ? '特征适合同态加密' : '特征可能不适合同态加密',
            statistics
        };
    }

    /**
     * 标准化特征
     */
    static standardizeFeatures(features, targetMin = -1, targetMax = 1) {
        const analysis = this.analyzeFeatures(features);
        if (!analysis.isValid) {
            return features;
        }

        const { min, max } = analysis.statistics;
        if (min === max) {
            // 所有值相等，返回零向量或目标范围的中点
            return features.map(() => (targetMin + targetMax) / 2);
        }

        // Min-Max归一化到指定范围
        return features.map(f => {
            const normalized = (f - min) / (max - min); // 归一化到[0,1]
            return normalized * (targetMax - targetMin) + targetMin; // 映射到目标范围
        });
    }
}

/**
 * 结果可视化器 - 优化的结果展示功能
 */
class ResultVisualizer {
    /**
     * 显示分类结果
     */
    static displayClassificationResult(result, containerId) {
        const container = document.getElementById(containerId);
        if (!container) return;

        if (!result.success) {
            container.innerHTML = `
                <div class="alert alert-error">
                    <strong>分类失败:</strong> ${result.message || '未知错误'}
                </div>
            `;
            return;
        }

        const predictions = result.predictions || [];
        const probabilities = result.probabilities || [];
        const predictionTime = result.prediction_time ? (result.prediction_time * 1000).toFixed(2) : 'N/A';

        let html = `
            <div class="result-card">
                <h4>分类结果</h4>
                <div class="result-content">
                    <p><strong>预测类别:</strong> ${predictions.length > 0 ? predictions[0] : 'N/A'}</p>
                    <p><strong>预测置信度:</strong> ${probabilities.length > 0 ? (probabilities[0][0] * 100).toFixed(2) + '%' : 'N/A'}</p>
                    <p><strong>处理时间:</strong> ${predictionTime} ms</p>
                    <p><strong>模型类型:</strong> ${result.model_type || 'N/A'}</p>
        `;

        if (result.info) {
            html += `<p><strong>额外信息:</strong> ${JSON.stringify(result.info)}</p>`;
        }

        html += `
                </div>
            </div>
        `;

        container.innerHTML = html;
    }

    /**
     * 显示特征提取结果
     */
    static displayFeatureExtractionResult(result, containerId) {
        const container = document.getElementById(containerId);
        if (!container) return;

        if (!result.success) {
            container.innerHTML = `
                <div class="alert alert-error">
                    <strong>特征提取失败:</strong> ${result.message || '未知错误'}
                </div>
            `;
            return;
        }

        const features = result.features || [];
        const featureInfo = result.info || {};
        const formattedFeatures = IndustrialFeatureProcessor.formatFeatures(features);

        // 分析特征质量
        const featureQuality = IndustrialFeatureProcessor.analyzeFeatures(features);
        const encryptionSuitability = IndustrialFeatureProcessor.evaluateEncryptionSuitability(features);

        container.innerHTML = `
            <div class="result-card">
                <h4>特征提取结果</h4>
                <div class="result-content">
                    <p><strong>特征向量:</strong> ${formattedFeatures}</p>
                    <p><strong>特征维度:</strong> ${featureInfo.original_feature_dim || features.length}</p>
                    <p><strong>降维后维度:</strong> ${featureInfo.final_feature_dim || 'N/A'}</p>
                    <p><strong>特征质量:</strong> ${featureQuality.isValid ? '✓ 良好' : '✗ 有问题'}</p>
                    <p><strong>加密适配性:</strong>
                        ${encryptionSuitability.suitable ? '✓ 适合' : '✗ 不适合'}
                        (得分: ${(encryptionSuitability.score * 100).toFixed(1)})
                    </p>
                    <details>
                        <summary>详细统计信息</summary>
                        <pre>${JSON.stringify(featureQuality.statistics, null, 2)}</pre>
                    </details>
                </div>
            </div>
        `;
    }

    /**
     * 显示性能评估结果
     */
    static displayPerformanceEvaluationResult(result, containerId) {
        const container = document.getElementById(containerId);
        if (!container) return;

        if (!result.success) {
            container.innerHTML = `
                <div class="alert alert-error">
                    <strong>性能评估失败:</strong> ${result.message || '未知错误'}
                </div>
            `;
            return;
        }

        const evalResults = result.evaluation_results || {};
        const plaintextPerf = evalResults.plaintext_performance || {};
        const encryptedPerf = evalResults.encrypted_performance || {};

        container.innerHTML = `
            <div class="result-card">
                <h4>性能评估结果</h4>
                <div class="result-grid">
                    <div class="perf-section">
                        <h5>明文域性能</h5>
                        <p>准确率: ${(plaintextPerf.accuracy * 100).toFixed(2)}%</p>
                        <p>精确率: ${(plaintextPerf.precision * 100).toFixed(2)}%</p>
                        <p>召回率: ${(plaintextPerf.recall * 100).toFixed(2)}%</p>
                        <p>F1分数: ${(plaintextPerf.f1_score * 100).toFixed(2)}%</p>
                        <p>预测时间: ${(plaintextPerf.prediction_time * 1000).toFixed(2)}ms</p>
                    </div>

                    <div class="perf-section">
                        <h5>密文域性能</h5>
                        ${encryptedPerf ? `
                            <p>准确率: ${(encryptedPerf.accuracy * 100).toFixed(2)}%</p>
                            <p>精确率: ${(encryptedPerf.precision * 100).toFixed(2)}%</p>
                            <p>召回率: ${(encryptedPerf.recall * 100).toFixed(2)}%</p>
                            <p>F1分数: ${(encryptedPerf.f1_score * 100).toFixed(2)}%</p>
                            <p>预测时间: ${(encryptedPerf.prediction_time * 1000).toFixed(2)}ms</p>
                        ` : '<p>密文预测不可用</p>'}
                    </div>

                    ${evalResults.comparison ? `
                    <div class="perf-section">
                        <h5>比较分析</h5>
                        <p>准确率差异: ${(evalResults.comparison.accuracy_difference * 100).toFixed(2)}%</p>
                        <p>方法匹配率: ${(evalResults.comparison.match_rate_between_methods * 100).toFixed(2)}%</p>
                        <p>样本总数: ${evalResults.comparison.total_samples}</p>
                    </div>
                    ` : ''}
                </div>
            </div>
        `;
    }
}

/**
 * 工具管理器类 - 统一的UI和状态管理
 */
class EnhancedUIManager {
    /**
     * 显示统一的消息
     */
    static showMessage(message, type = 'info', duration = 5000, containerId = 'messageContainer') {
        const container = document.getElementById(containerId);
        if (!container) return;

        // 创建消息元素
        const messageEl = document.createElement('div');
        messageEl.className = `alert alert-${type} fade-in`;
        messageEl.innerHTML = `
            <span class="message-text">${message}</span>
            <button class="close-btn" onclick="this.parentElement.remove()">&times;</button>
        `;

        // 清除现有消息
        container.innerHTML = '';
        container.appendChild(messageEl);

        // 自动移除消息（除了错误消息）
        if (type !== 'error' && duration > 0) {
            setTimeout(() => {
                if (messageEl.parentNode) {
                    messageEl.classList.add('fade-out');
                    setTimeout(() => {
                        if (messageEl.parentNode) {
                            messageEl.remove();
                        }
                    }, 300);
                }
            }, duration);
        }
    }

    /**
     * 显示加载状态
     */
    static showLoading(elementId, message = '处理中...') {
        const element = document.getElementById(elementId);
        if (element) {
            element.innerHTML = `
                <div class="loading-indicator">
                    <div class="spinner"></div>
                    <span>${message}</span>
                </div>
            `;
            element.style.display = 'block';
        }
    }

    /**
     * 隐藏加载状态
     */
    static hideLoading(elementId) {
        const element = document.getElementById(elementId);
        if (element) {
            element.style.display = 'none';
            element.innerHTML = '';
        }
    }

    /**
     * 启用/禁用按钮
     */
    static setButtonState(buttonId, disabled, loading = false) {
        const button = document.getElementById(buttonId);
        if (button) {
            button.disabled = disabled;
            if (loading) {
                button.innerHTML = '<span class="spinner-small"></span> 处理中...';
            } else {
                // 恢复原始文本，如果没有原始文本则保持当前文本
                if (!button.dataset.originalText) {
                    button.dataset.originalText = button.innerHTML;
                }
                button.innerHTML = button.dataset.originalText;
            }
        }
    }

    /**
     * 创建结果卡片
     */
    static createResultCard(title, content, className = '', id = '') {
        const card = document.createElement('div');
        card.className = `card result-card ${className}`;
        if (id) card.id = id;

        card.innerHTML = `
            <div class="card-header">
                <h4 class="card-title">${title}</h4>
                <button class="collapse-btn" onclick="this.parentElement.parentElement.querySelector('.card-body').classList.toggle('collapsed')">
                    ▼
                </button>
            </div>
            <div class="card-body">
                <div class="card-content">${content}</div>
            </div>
        `;

        return card;
    }

    /**
     * 更新进度条
     */
    static updateProgressBar(progressBarId, percentage, message = '') {
        const progressBar = document.getElementById(progressBarId);
        if (progressBar) {
            progressBar.style.width = percentage + '%';
            progressBar.textContent = Math.round(percentage) + '%';

            // 根据进度更改颜色
            if (percentage < 30) {
                progressBar.className = 'progress-bar progress-low';
            } else if (percentage < 70) {
                progressBar.className = 'progress-bar progress-medium';
            } else {
                progressBar.className = 'progress-bar progress-high';
            }
        }

        // 更新消息
        const progressMessage = document.getElementById(`${progressBarId}-message`);
        if (progressMessage) {
            progressMessage.textContent = message;
        }
    }

    /**
     * 重置表单
     */
    static resetForm(formId) {
        const form = document.getElementById(formId);
        if (form) {
            form.reset();
        }
    }
}

/**
 * 会话管理增强版
 */
class EnhancedSessionManager {
    /**
     * 检查会话状态 - 带缓存
     */
    async checkSession(cached = true) {
        if (cached && this.cachedSession) {
            return this.cachedSession.logged_in;
        }

        try {
            const response = await fetch('/api/auth/check_session');
            const data = await response.json();

            // 缓存结果
            this.cachedSession = data;

            return data.logged_in;
        } catch (error) {
            console.error('Session check failed:', error);
            return false;
        }
    }

    /**
     * 登录
     */
    async login(credentials) {
        try {
            const response = await fetch('/api/auth/login', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(credentials)
            });

            const data = await response.json();

            if (data.success) {
                // 清除缓存
                delete this.cachedSession;
                return { success: true, data };
            } else {
                return { success: false, message: data.message };
            }
        } catch (error) {
            return { success: false, message: error.message };
        }
    }

    /**
     * 注册
     */
    async register(userData) {
        try {
            const response = await fetch('/api/auth/register', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(userData)
            });

            const data = await response.json();

            if (response.status === 201) { // Created
                return { success: true, data };
            } else {
                return { success: false, message: data.message };
            }
        } catch (error) {
            return { success: false, message: error.message };
        }
    }

    /**
     * 登出
     */
    async logout() {
        try {
            await fetch('/api/auth/logout', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                }
            });

            // 清除缓存
            delete this.cachedSession;

            window.location.href = '/login';
        } catch (error) {
            console.error('Logout failed:', error);
            window.location.href = '/login';
        }
    }

    /**
     * 验证并重定向
     */
    async validateAndRedirect(redirectUrl = '/login') {
        const isLoggedIn = await this.checkSession();
        if (!isLoggedIn) {
            window.location.href = redirectUrl;
        }
        return isLoggedIn;
    }
}

// 全局实例化
const apiClient = new OptimizedApiClient();
const industrialImageProcessor = new IndustrialImageProcessor();
const industrialFeatureProcessor = new IndustrialFeatureProcessor();
const resultVisualizer = new ResultVisualizer();
const enhancedUIManager = new EnhancedUIManager();
const enhancedSessionManager = new EnhancedSessionManager();

// 页面加载完成后执行验证
document.addEventListener('DOMContentLoaded', async () => {
    // 检查是否为登录页面，如果不是则验证会话
    if (!window.location.pathname.includes('/login')) {
        const isValid = await enhancedSessionManager.validateAndRedirect('/login');
        if (!isValid) {
            // 如果会话无效，显示错误消息
            enhancedUIManager.showMessage('请先登录以访问此页面', 'error', 3000);
        }
    }
});

// 导出工具类，如果在模块环境中
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        OptimizedApiClient,
        IndustrialImageProcessor,
        IndustrialFeatureProcessor,
        ResultVisualizer,
        EnhancedUIManager,
        EnhancedSessionManager
    };
}