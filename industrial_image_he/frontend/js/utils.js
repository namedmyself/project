/**
 * 前端API请求工具类
 */
class ApiClient {
    constructor(baseUrl = '') {
        this.baseUrl = baseUrl;
    }

    /**
     * 通用请求方法
     * @param {string} endpoint - API端点
     * @param {string} method - HTTP方法
     * @param {object} data - 请求数据
     * @returns {Promise} - 请求结果
     */
    async request(endpoint, method = 'GET', data = null) {
        const url = `${this.baseUrl}${endpoint}`;
        const config = {
            method,
            headers: {
                'Content-Type': 'application/json',
            },
        };

        if (data) {
            config.body = JSON.stringify(data);
        }

        try {
            const response = await fetch(url, config);

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            return await response.json();
        } catch (error) {
            console.error(`API request error for ${url}:`, error);
            throw error;
        }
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
}

/**
 * 图像处理工具类
 */
class ImageProcessor {
    /**
     * 将文件转换为Base64
     * @param {File} file - 图像文件
     * @returns {Promise<string>} - Base64字符串
     */
    static fileToBase64(file) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.onerror = reject;
            reader.readAsDataURL(file);
        });
    }

    /**
     * Base64转换为Blob
     * @param {string} base64Data - Base64数据
     * @param {string} contentType - MIME类型
     * @returns {Blob} - Blob对象
     */
    static base64toBlob(base64Data, contentType = '') {
        const sliceSize = 1024;
        const byteCharacters = atob(base64Data);
        const bytesLength = byteCharacters.length;
        const slicesCount = Math.ceil(bytesLength / sliceSize);
        const byteArrays = new Array(slicesCount);

        for (let sliceIndex = 0; sliceIndex < slicesCount; ++sliceIndex) {
            const begin = sliceIndex * sliceSize;
            const end = Math.min(begin + sliceSize, bytesLength);

            const bytes = new Array(end - begin);
            for (let offset = begin, i = 0; offset < end; ++i, ++offset) {
                bytes[i] = byteCharacters[offset];
            }
            byteArrays[sliceIndex] = new Uint8Array(bytes);
        }
        return new Blob(byteArrays, { type: contentType });
    }

    /**
     * 显示图像预览
     * @param {string} src - 图像源
     * @param {HTMLElement} container - 容器元素
     */
    static showImagePreview(src, container) {
        const img = document.createElement('img');
        img.src = src;
        img.style.maxWidth = '100%';
        img.style.maxHeight = '200px';
        img.style.borderRadius = '4px';

        container.innerHTML = '';
        container.appendChild(img);
    }

    /**
     * 批量处理图像文件
     * @param {FileList} files - 文件列表
     * @returns {Promise<Array>} - Base64图像数组
     */
    static async processImageFiles(files) {
        const base64Array = [];
        for (let i = 0; i < files.length; i++) {
            const base64 = await this.fileToBase64(files[i]);
            base64Array.push({
                filename: files[i].name,
                data: base64,
                type: files[i].type
            });
        }
        return base64Array;
    }
}

/**
 * 特征处理工具类
 */
class FeatureProcessor {
    /**
     * 格式化特征向量显示
     * @param {Array} features - 特征向量
     * @param {number} maxLength - 最大显示长度
     * @returns {string} - 格式化字符串
     */
    static formatFeatures(features, maxLength = 10) {
        if (!Array.isArray(features)) {
            return features.toString();
        }

        if (features.length <= maxLength) {
            return `[${features.join(', ')}]`;
        }

        return `[${features.slice(0, maxLength).join(', ')}, ...] (共${features.length}维)`;
    }

    /**
     * 计算特征向量维度
     * @param {Array} features - 特征向量
     * @returns {number} - 维度
     */
    static getFeatureDimension(features) {
        if (Array.isArray(features[0])) {
            // 矩阵情况
            return [features.length, features[0].length];
        }
        return features.length;
    }

    /**
     * 特征标准化
     * @param {Array} features - 原始特征
     * @returns {Array} - 标准化后的特征
     */
    static normalizeFeatures(features) {
        const flatFeatures = Array.isArray(features[0]) ?
            features.flat() : [...features];

        const mean = flatFeatures.reduce((sum, val) => sum + val, 0) / flatFeatures.length;
        const variance = flatFeatures.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / flatFeatures.length;
        const stdDev = Math.sqrt(variance);

        if (stdDev === 0) return flatFeatures.map(() => 0);

        return flatFeatures.map(val => (val - mean) / stdDev);
    }
}

/**
 * UI工具类
 */
class UIManager {
    /**
     * 显示加载状态
     * @param {string} elementId - 元素ID
     */
    static showLoading(elementId) {
        const element = document.getElementById(elementId);
        if (element) {
            element.style.display = 'block';
        }
    }

    /**
     * 隐藏加载状态
     * @param {string} elementId - 元素ID
     */
    static hideLoading(elementId) {
        const element = document.getElementById(elementId);
        if (element) {
            element.style.display = 'none';
        }
    }

    /**
     * 显示消息
     * @param {string} message - 消息内容
     * @param {'success'|'error'|'info'} type - 消息类型
     * @param {string} containerId - 容器ID
     */
    static showMessage(message, type = 'info', containerId = 'messageContainer') {
        const container = document.getElementById(containerId);
        if (!container) return;

        // 清除现有消息
        container.innerHTML = '';

        const messageDiv = document.createElement('div');
        messageDiv.className = `alert alert-${type}`;
        messageDiv.textContent = message;

        container.appendChild(messageDiv);

        // 自动隐藏成功消息
        if (type === 'success') {
            setTimeout(() => {
                container.innerHTML = '';
            }, 5000);
        }
    }

    /**
     * 创建结果卡片
     * @param {string} title - 标题
     * @param {string} content - 内容
     * @param {string} className - CSS类名
     * @returns {HTMLElement} - 卡片元素
     */
    static createResultCard(title, content, className = '') {
        const card = document.createElement('div');
        card.className = `card ${className}`;

        const titleEl = document.createElement('h4');
        titleEl.className = 'card-title';
        titleEl.textContent = title;

        const contentEl = document.createElement('div');
        contentEl.innerHTML = content;

        card.appendChild(titleEl);
        card.appendChild(contentEl);

        return card;
    }

    /**
     * 启用/禁用按钮
     * @param {string} buttonId - 按钮ID
     * @param {boolean} disabled - 是否禁用
     */
    static setButtonDisabled(buttonId, disabled) {
        const button = document.getElementById(buttonId);
        if (button) {
            button.disabled = disabled;
        }
    }
}

/**
 * 会话管理类
 */
class SessionManager {
    /**
     * 检查用户会话
     * @returns {Promise<boolean>} - 是否已登录
     */
    static async checkSession() {
        try {
            const response = await fetch('/api/auth/check_session');
            const data = await response.json();
            return data.logged_in;
        } catch (error) {
            console.error('Session check failed:', error);
            return false;
        }
    }

    /**
     * 登出用户
     */
    static async logout() {
        try {
            await fetch('/api/auth/logout', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                }
            });
            window.location.href = '/login';
        } catch (error) {
            console.error('Logout failed:', error);
            throw error;
        }
    }

    /**
     * 验证并重定向
     */
    static async validateAndRedirect(toPage = '/login') {
        const isLoggedIn = await this.checkSession();
        if (!isLoggedIn) {
            window.location.href = toPage;
        }
    }
}

// 导出工具类，如果在模块环境中
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        ApiClient,
        ImageProcessor,
        FeatureProcessor,
        UIManager,
        SessionManager
    };
}