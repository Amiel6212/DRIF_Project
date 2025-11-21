import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from scipy import stats
import torch
import torch.nn as nn
import torch.optim as optim
import warnings
warnings.filterwarnings("ignore")

class AttentionFusion(nn.Module):
    """轻量级注意力融合模块，用于动态学习两个子空间的权重"""
    def __init__(self, input_dim=2, hidden_dim=8, dropout_rate=0.2):
        super(AttentionFusion, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 2)
        self.tanh = nn.Tanh()
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, s1, s2):
        """
        Args:
            s1: 第一个子空间的分数（已Z-score标准化）(batch_size,)
            s2: 第二个子空间的分数（已Z-score标准化）(batch_size,)
        Returns:
            fused: 融合后的分数 (batch_size,)
            attn_weights: 注意力权重 (batch_size, 2)
        
        注意：s1/s2 已在 transform() 阶段完成 Z-score 标准化，此处不再重复归一化
        """
        # 将两个分数堆叠为 (batch_size, 2)
        x = torch.stack([s1, s2], dim=1)
        
        # 直接输入已标准化的分数，让注意力模块学习原始趋势
        # transform() 阶段已用 Z-score 平衡了尺度，无需再次归一化
        
        # 通过注意力网络计算权重（训练时使用dropout）
        hidden = self.tanh(self.fc1(x))
        hidden = self.dropout(hidden)  # 训练时添加dropout，防止过拟合固定模式
        attn_logits = self.fc2(hidden)
        attn_weights = torch.softmax(attn_logits, dim=1)
        
        # 加权融合
        fused = attn_weights[:, 0] * s1 + attn_weights[:, 1] * s2
        return fused, attn_weights

class ResidualBlock:
    def __init__(self, input_dim):
        self.input_dim = input_dim
        self.scaler1 = RobustScaler(quantile_range=(1, 99))
        self.scaler2 = RobustScaler(quantile_range=(1, 99))
        self.pca1 = PCA(n_components=0.999)
        self.pca2 = PCA(n_components=0.999)
        self.is_fitted = False
    
    def _extract_features(self, X):
        """提取统计特征"""
        # 确保 X 是2D数组
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # 添加更多统计特征
        X_stats = np.concatenate([
            X,
            np.mean(X, axis=1, keepdims=True),
            np.std(X, axis=1, keepdims=True),
            np.max(X, axis=1, keepdims=True),
            np.min(X, axis=1, keepdims=True),
            np.median(X, axis=1, keepdims=True),
            np.percentile(X, 25, axis=1, keepdims=True),
            np.percentile(X, 75, axis=1, keepdims=True),
            # 添加差分特征
            np.diff(X, axis=0, prepend=X[0:1]),
            # 添加滑动窗口统计特征
            np.convolve(X.mean(axis=1), np.ones(5)/5, mode='same').reshape(-1, 1),
            np.convolve(X.std(axis=1), np.ones(5)/5, mode='same').reshape(-1, 1),
            # 添加新的统计特征
            np.var(X, axis=1, keepdims=True),
            stats.skew(X, axis=1, keepdims=True),
            stats.kurtosis(X, axis=1, keepdims=True),
            # 添加趋势特征
            np.gradient(X, axis=0),
            np.gradient(np.gradient(X, axis=0), axis=0)
        ], axis=1)
        
        return X_stats
        
    def fit(self, X):
        # 提取特征
        X_stats = self._extract_features(X)
        
        # 第一层变换
        X_scaled1 = self.scaler1.fit_transform(X_stats)
        X_pca1 = self.pca1.fit_transform(X_scaled1)
        
        # 计算残差
        X_reconstructed = self.scaler1.inverse_transform(self.pca1.inverse_transform(X_pca1))
        residual = X_stats - X_reconstructed
        
        # 第二层变换
        X_scaled2 = self.scaler2.fit_transform(residual)
        self.pca2.fit(X_scaled2)
        
        self.is_fitted = True
        self.n_features = X.shape[1]
        
    def transform(self, X):
        if not self.is_fitted:
            raise ValueError("ResidualBlock must be fitted before transform")
        
        # 提取特征（使用相同的方法确保一致性）
        X_stats = self._extract_features(X)
            
        # 第一层变换
        X_scaled1 = self.scaler1.transform(X_stats)
        X_pca1 = self.pca1.transform(X_scaled1)
        
        # 计算残差
        X_reconstructed = self.scaler1.inverse_transform(self.pca1.inverse_transform(X_pca1))
        residual = X_stats - X_reconstructed
        
        # 第二层变换
        X_scaled2 = self.scaler2.transform(residual)
        X_pca2 = self.pca2.transform(X_scaled2)
        
        return X_pca1, X_pca2, residual

class DRIF:
    def __init__(self, n_layers=2, n_estimators=200, contamination=0.0001, 
                 original_ratio=0.3, confi_limit=0.99, fault_intro=160,
                 lambda_score=0.1, mu_offset=0.0, use_attention=True,
                 use_percentile_norm=False):
        """
        lambda_score: 分数层拉格朗日一致性约束强度
                      0 表示关闭该约束，0.05~0.2 一般比较稳
        mu_offset: 贝叶斯权重计算的偏移量参数μ（仅当use_attention=False时使用）
                   控制权重整体规模，一般使用默认值0.0即可
        use_attention: 是否使用注意力机制融合（推荐True）
                      True: 使用注意力机制动态学习权重
                      False: 使用贝叶斯加权融合
        use_percentile_norm: 是否使用动态百分位归一化（默认False，保留Z-score分布信息）
                            True: 在transform结尾执行百分位归一化
                            False: 仅保留Z-score标准化结果
        """
        self.n_layers = n_layers
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.original_ratio = original_ratio
        self.confi_limit = confi_limit
        self.fault_intro = fault_intro
        self.lambda_score = lambda_score
        self.mu_offset = mu_offset
        self.use_attention = use_attention
        self.use_percentile_norm = use_percentile_norm

        # 初始化模型组件
        self.residual_blocks = []
        self.if_models = []
        self.priors = []
        
        # 初始化注意力融合模块（每层一个）
        if self.use_attention:
            self.attention_modules = [AttentionFusion(input_dim=2, hidden_dim=8, dropout_rate=0.2) 
                                     for _ in range(self.n_layers)]
            # 将模块设置为评估模式
            for attn in self.attention_modules:
                attn.eval()
        
    def _create_isolation_forest(self):
        return IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=42,
            max_samples='auto',
            bootstrap=True,
            n_jobs=-1
        )
    
    def _apply_lagrangian_consistency(self, scores1, scores2, prior_stats):
        """
        应用拉格朗日一致性约束
        
        Args:
            scores1: 第一个子空间的异常分数
            scores2: 第二个子空间的异常分数
            prior_stats: 先验统计量字典（包含 std1 等）
        
        Returns:
            scores1_adjusted: 调整后的 scores1
            scores2_adjusted: 调整后的 scores2
        """
        if self.lambda_score <= 0:
            return scores1, scores2
        
        # 分数差
        score_diff = scores1 - scores2
        # 去掉整体偏移，只约束"相对差异"
        mean_diff = np.mean(score_diff)
        # 使用训练时的std来缩放调整幅度，使调整与训练时的分数范围匹配
        std1_ref = max(prior_stats['std1'], 1e-8)
        # 调整幅度：lambda_score * std1_ref 来匹配分数范围
        adjust = self.lambda_score * std1_ref * (score_diff - mean_diff)
        
        # 主空间向残差稍微靠一点，残差空间也向主空间靠一点
        scores1_adjusted = scores1 - adjust
        scores2_adjusted = scores2 + adjust
        
        return scores1_adjusted, scores2_adjusted
    
    def _train_attention_module(self, layer, scores1, scores2, prior_stats, n_epochs=50, lr=0.01):
        """
        改进的注意力模块训练方法
        
        改进点：
        1. 引入扰动和Dropout，学习"趋势"而非固定数值
        2. 使用对比损失，鼓励高异常得分样本获得更高注意力权重
        3. 弱化对固定贝叶斯目标的依赖，学习动态权重分配
        4. 每个epoch随机打乱数据顺序（bootstrap采样风格），增强对异常分布的泛化能力
        """
        if not self.use_attention:
            return
        
        attention_module = self.attention_modules[layer]
        attention_module.train()  # 启用dropout
        
        # 使用Z-score标准化（与transform中保持一致，替代Min-Max归一化）
        # 与拉格朗日约束中的σ₁和均值差保持一致
        std1 = max(prior_stats['std1'], 1e-8)
        std2 = max(prior_stats['std2'], 1e-8)
        mean1 = prior_stats['mean1']
        mean2 = prior_stats['mean2']
        
        # Z-score标准化：(x - mean) / std
        scores1_norm = (scores1 - mean1) / std1
        scores2_norm = (scores2 - mean2) / std2
        
        # 转换为tensor（保持原始顺序）
        s1_tensor_full = torch.FloatTensor(scores1_norm)
        s2_tensor_full = torch.FloatTensor(scores2_norm)
        
        # 计算异常强度指标（用于对比损失）
        anomaly_intensity = (scores1_norm + scores2_norm) / 2.0
        anomaly_intensity_tensor_full = torch.FloatTensor(anomaly_intensity)
        
        # 计算贝叶斯权重作为参考（用于引导而非硬约束）
        std1_adj = max(prior_stats['std1'], 1e-8)
        std2_adj = max(prior_stats['std2'], 1e-8)
        mean1 = prior_stats['mean1']
        mean2 = prior_stats['mean2']
        
        weight1_ref = np.exp(-self.mu_offset - (mean1 / std1_adj))
        weight2_ref = np.exp(-self.mu_offset - (mean2 / std2_adj))
        total_weight = weight1_ref + weight2_ref
        weight1_ref /= total_weight
        weight2_ref /= total_weight
        
        # 参考融合分数（贝叶斯加权）- 作为软引导，不是硬目标
        reference_fused = weight1_ref * scores1_norm + weight2_ref * scores2_norm
        reference_tensor_full = torch.FloatTensor(reference_fused)
        
        # 优化器
        optimizer = optim.Adam(attention_module.parameters(), lr=lr)
        mse_criterion = nn.MSELoss()
        n_samples = len(scores1_norm)
        
        # 训练循环
        for epoch in range(n_epochs):
            optimizer.zero_grad()
            
            # 每个epoch随机打乱数据顺序（bootstrap采样风格）
            # 这样可以增强对异常分布的泛化能力，减少对固定数据顺序的依赖
            shuffle_indices = torch.randperm(n_samples)
            s1_tensor = s1_tensor_full[shuffle_indices]
            s2_tensor = s2_tensor_full[shuffle_indices]
            reference_tensor = reference_tensor_full[shuffle_indices]
            anomaly_intensity_tensor = anomaly_intensity_tensor_full[shuffle_indices]
            
            # 在训练时添加轻微扰动（增强泛化能力）
            noise_scale = 0.02 * (1.0 - epoch / n_epochs)  # 逐渐减少扰动
            s1_noisy = s1_tensor + torch.randn_like(s1_tensor) * noise_scale
            s2_noisy = s2_tensor + torch.randn_like(s2_tensor) * noise_scale
            
            fused, attn_weights = attention_module(s1_noisy, s2_noisy)
            
            # 完整版损失函数：四个损失协同工作
            # 损失1：与参考融合分数的软对齐（降低权重，避免过拟合固定模式）
            loss_reference = mse_criterion(fused, reference_tensor) * 0.3
            
            # 损失2：对比损失 - 鼓励高异常得分样本获得更高的融合分数
            # 通过排序损失实现：高分样本的融合分数应该更高
            sorted_indices = torch.argsort(anomaly_intensity_tensor, descending=True)
            sorted_fused = fused[sorted_indices]
            # 创建期望的单调递减序列
            expected_order = torch.arange(len(sorted_fused), dtype=torch.float32)
            expected_order = torch.exp(-expected_order / (len(sorted_fused) * 0.1))  # 指数衰减
            expected_order = expected_order / expected_order.max()  # 归一化
            # 将融合分数归一化到[0,1]
            fused_normalized = (sorted_fused - sorted_fused.min()) / (sorted_fused.max() - sorted_fused.min() + 1e-8)
            loss_contrastive = mse_criterion(fused_normalized, expected_order) * 0.5
            
            # 损失3：权重平滑性正则（防止权重剧烈波动，保持训练稳定性）
            if len(attn_weights) > 1:
                weight_diff = torch.diff(attn_weights, dim=0)
                loss_smooth = torch.mean(weight_diff ** 2) * 0.1
            else:
                loss_smooth = torch.tensor(0.0)
            
            # 损失4：鼓励注意力权重的多样性（避免退化到固定权重，保持多子空间融合）
            attn_entropy = -torch.sum(attn_weights * torch.log(attn_weights + 1e-8), dim=1)
            loss_entropy = -torch.mean(attn_entropy) * 0.1  # 鼓励高熵（多样性）
            
            # 完整版：四个损失协同工作
            loss = loss_reference + loss_contrastive + loss_smooth + loss_entropy
            loss.backward()
            optimizer.step()
        
        # 设置为评估模式
        attention_module.eval()
    
    def fit(self, X):
        """训练模型"""
        current_data = X.copy()
        
        for layer in range(self.n_layers):
            print(f"\nTraining layer {layer + 1}/{self.n_layers}...")
            
            # 创建并拟合残差块
            residual_block = ResidualBlock(current_data.shape[1])
            residual_block.fit(current_data)
            self.residual_blocks.append(residual_block)
            
            # 特征变换
            X_pca1, X_pca2, residual = residual_block.transform(current_data)
            
            # 训练两个Isolation Forest模型
            if_model1 = self._create_isolation_forest()
            if_model2 = self._create_isolation_forest()
            
            if_model1.fit(X_pca1)
            if_model2.fit(X_pca2)
            
            self.if_models.append((if_model1, if_model2))
            
            # 计算先验概率（这里其实是统计量）
            scores1 = -if_model1.score_samples(X_pca1)
            scores2 = -if_model2.score_samples(X_pca2)
            
            # 计算统计量（只计算一次，避免重复计算）
            std1_adj = max(np.std(scores1), 1e-8)
            std2_adj = max(np.std(scores2), 1e-8)
            mean1 = np.mean(scores1)
            mean2 = np.mean(scores2)
            std1 = np.std(scores1)
            std2 = np.std(scores2)
            
            # 计算贝叶斯风格权重
            # 公式：w_i = exp(-μ - (s_i / limit_i))
            # s_i = mean(scores): 平均异常分数
            # limit_i = std(scores): 标准差，作为检测置信度的度量
            # μ = mu_offset: 偏移量参数，控制权重整体规模
            # 优势：能根据检测强度自适应调整，减少单层异常偶然影响，平滑检测趋势
            weight1 = np.exp(-self.mu_offset - (mean1 / std1_adj))
            weight2 = np.exp(-self.mu_offset - (mean2 / std2_adj))
            total_weight = weight1 + weight2
            weight1 /= total_weight
            weight2 /= total_weight
            
            # 构建先验统计量字典（合并计算，避免重复）
            prior_stats = {
                'mean1': mean1,
                'std1': std1,
                'mean2': mean2,
                'std2': std2,
                'weight1': weight1,
                'weight2': weight2
            }
            
            self.priors.append(prior_stats)
            
            # 训练注意力模块（如果启用）- 直接使用已计算的 prior_stats
            if self.use_attention:
                self._train_attention_module(layer, scores1, scores2, prior_stats)
            
            # 更新输入数据 -> 残差递归
            current_data = residual
    
    def transform(self, X):
        """异常检测：返回每一层的分数曲线"""
        all_scores = []
        current_data = X.copy()
        
        for layer in range(self.n_layers):
            # 获取当前层的组件
            residual_block = self.residual_blocks[layer]
            if_model1, if_model2 = self.if_models[layer]
            prior_stats = self.priors[layer]
            
            # 特征变换
            X_pca1, X_pca2, residual = residual_block.transform(current_data)
            
            # 计算原始异常分数
            scores1 = -if_model1.score_samples(X_pca1)
            scores2 = -if_model2.score_samples(X_pca2)
            
            # 应用拉格朗日一致性约束（先于Z-score标准化）
            scores1, scores2 = self._apply_lagrangian_consistency(scores1, scores2, prior_stats)
            
            # 使用Z-score标准化替代Min-Max归一化（与拉格朗日约束中的σ₁和均值差一致）
            # 拉格朗日约束已经实现了中心化（通过均值差）和尺度平衡（通过标准差）
            std1 = max(prior_stats['std1'], 1e-8)
            std2 = max(prior_stats['std2'], 1e-8)
            mean1 = prior_stats['mean1']
            mean2 = prior_stats['mean2']
            
            # Z-score标准化：(x - mean) / std
            # 这与拉格朗日约束使用的σ₁和均值差保持一致
            scores1_norm = (scores1 - mean1) / std1
            scores2_norm = (scores2 - mean2) / std2
            
            # ---------------- 注意力机制融合（替代贝叶斯加权） ----------------
            # 优势：动态学习权重、数据驱动、自动弱化噪声、增强故障敏感子空间
            if self.use_attention:
                # 转换为 torch tensor
                s1_tensor = torch.FloatTensor(scores1_norm)
                s2_tensor = torch.FloatTensor(scores2_norm)
                
                # 使用注意力模块融合
                with torch.no_grad():
                    layer_scores_tensor, attn_weights = self.attention_modules[layer](s1_tensor, s2_tensor)
                    layer_scores = layer_scores_tensor.numpy()
            else:
                # 使用贝叶斯权重融合（向后兼容）
                weight1 = prior_stats['weight1']
                weight2 = prior_stats['weight2']
                layer_scores = weight1 * scores1_norm + weight2 * scores2_norm
            # -------------------------------------------------------------------
            
            # 动态百分位归一化（可选，默认关闭以保留Z-score分布信息）
            if self.use_percentile_norm:
                dynamic_percentile = np.clip(100 - (layer + 1) * 1.5, 98, 99.5)
                low = np.percentile(layer_scores, 0.01)
                high = np.percentile(layer_scores, dynamic_percentile)
                denom = max(high - low, 1e-8)
                layer_scores = (layer_scores - low) / denom
            
            all_scores.append(layer_scores)
            
            # 更新输入数据：残差继续往下一层传
            current_data = residual
        
        return np.stack(all_scores)
    
    def decision_function(self, X):
        """决策函数：仍然以第一层为主，第二层少量辅助"""
        scores = self.transform(X)
        # 如果只有一层，直接返回第一层的分数
        if scores.shape[0] == 1:
            return scores[0]
        # 如果有多层，使用加权组合
        return 0.95 * scores[0] + 0.05 * scores[1]

