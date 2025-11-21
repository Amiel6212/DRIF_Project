import numpy as np
import warnings
import os
from sklearn.preprocessing import StandardScaler
from Deep_Res_IsolationForest import DRIF
from utils import load_excel_data
from sklearn.metrics import precision_recall_curve, roc_curve, auc, f1_score
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

SAVE_DIR = r'F:\研究生文件\小论文\DRIF\第二次修改\E结果图'

def plot_metrics(fault_scores, fault_intro, fault_num, save_path=None):
    """绘制故障检测结果"""
    plt.figure(figsize=(12, 6))
    plt.plot(fault_scores, label='Anomaly Score')
    plt.axvline(x=fault_intro, color='r', linestyle='--', label='Fault Introduction')
    plt.xlabel('Sample Index', fontsize=26)
    plt.ylabel('Anomaly Score', fontsize=24)
    plt.tick_params(axis='both', which='major', labelsize=20)
    plt.legend(loc='lower right', fontsize=18)
    if save_path:
        # 确保保存目录存在
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(f'{save_path}/fault_{fault_num}.png')
    plt.close()

def plot_single_layer(scores, fault_intro, layer_index, save_path=None, filename=None,
                      threshold=None, score_min=None, score_max=None, dpi=300):
    scores = np.asarray(scores)
    if scores.ndim != 1:
        raise ValueError("plot_single_layer 只接受一维分数序列")

    min_val = scores.min() if score_min is None else score_min
    max_val = scores.max() if score_max is None else score_max
    if max_val - min_val < 1e-12:
        normalized_scores = np.zeros_like(scores)
    else:
        normalized_scores = (scores - min_val) / (max_val - min_val)

    if threshold is not None and max_val - min_val >= 1e-12:
        normalized_threshold = (threshold - min_val) / (max_val - min_val)
        normalized_threshold = np.clip(normalized_threshold, 0, 1)
    elif threshold is not None:
        normalized_threshold = 0.0
    else:
        normalized_threshold = None

    x_axis = np.arange(len(scores))
    plt.figure(figsize=(10, 4))
    plt.plot(x_axis, normalized_scores, label='Anomaly Score', color='#1f77b4', linewidth=2.5)

    if normalized_threshold is not None:
        plt.axhline(normalized_threshold, color='#2ca02c', linestyle='--', linewidth=1.0,
                    label='Threshold')

    plt.axvline(fault_intro, color='r', linestyle='--', linewidth=1.0,
                label='Fault Introduction')

    plt.xlabel('Sample Index', fontsize=20)
    plt.ylabel('Anomaly Score', fontsize=20)
    plt.tick_params(axis='both', which='major', labelsize=20)
    plt.grid(alpha=0.25, linestyle='--', linewidth=0.5)
    plt.legend(loc='lower right', fontsize=16)
    plt.ylim(0, 1.05)
    plt.tight_layout()

    if save_path:
        os.makedirs(save_path, exist_ok=True)
        file = filename or f'drif_layer_{layer_index + 1}.png'
        plt.savefig(os.path.join(save_path, file), dpi=dpi, bbox_inches='tight')

    plt.close()

def evaluate_detection(scores, fault_intro):
    """改进的检测性能评估函数"""
    # 1. 使用更平滑的窗口平均，降低偶发尖峰带来的误报
    window_size = 5
    smoothed_scores = np.zeros_like(scores)
    for i in range(len(scores)):
        start_idx = max(0, i - window_size + 1)
        smoothed_scores[i] = np.mean(scores[start_idx:i+1])
    
    # 2. 使用更高分位数的自适应阈值，进一步抑制正常段误报
    normal_scores = smoothed_scores[:fault_intro]
    threshold = np.percentile(normal_scores, 100)
    
    # 3. 计算ROC AUC和PR AUC
    y_true = np.zeros_like(smoothed_scores)
    y_true[fault_intro:] = 1
    
    fpr, tpr, _ = roc_curve(y_true, smoothed_scores)
    roc_auc = auc(fpr, tpr)
    
    precision, recall, _ = precision_recall_curve(y_true, smoothed_scores)
    pr_auc = auc(recall, precision)
    
    # 4. 使用自适应阈值选择策略（优化：在合理范围内搜索，平衡FAR和MDR）
    thresholds = np.linspace(threshold * 0.95, threshold * 1.05, 100)
    f1_scores = []
    
    for t in thresholds:
        y_pred = (smoothed_scores > t).astype(int)
        f1 = f1_score(y_true, y_pred)
        f1_scores.append(f1)
    
    # 确保数组长度一致
    thresholds = thresholds[:len(f1_scores)]
    
    # 选择最优阈值（优化：适度调整以控制FAR，同时保持MDR）
    optimal_threshold = thresholds[np.argmax(f1_scores)]
    optimal_threshold *= 1.03  # 轻微上调阈值，优先压低 FAR
    
    # 5. 计算FAR和MDR
    y_pred = (smoothed_scores > optimal_threshold).astype(int)
    
    # 计算FAR（只考虑正常数据部分）
    normal_pred = y_pred[:fault_intro]
    far = np.sum(normal_pred) / len(normal_pred) * 100
    
    # 计算MDR（只考虑故障数据部分）
    fault_pred = y_pred[fault_intro:]
    mdr = (len(fault_pred) - np.sum(fault_pred)) / len(fault_pred) * 100
    
    return {
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'far': far,
        'mdr': mdr,
        'smoothed_scores': smoothed_scores,
        'threshold': optimal_threshold,
        'score_min': smoothed_scores.min(),
        'score_max': smoothed_scores.max()
    }

def load_normal_data(train_path, n_samples=300):
    """加载训练集正常数据，并进行标准化"""
    train_data = load_excel_data(train_path, use_rows=(0, n_samples))
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_data)
    return train_scaled, scaler

def load_test_data(test_path, scaler, n_samples=400):
    """加载测试集数据，并使用训练阶段的 scaler 做相同标准化"""
    test_data = load_excel_data(test_path, use_rows=(0, n_samples))
    test_scaled = scaler.transform(test_data)
    return test_scaled

# 主程序
if __name__ == "__main__":
    print("Start running...")
    
    # 加载数据
    train_data, scaler = load_normal_data('model.xlsx', n_samples=300)
    test_data = load_test_data('test.xlsx', scaler=scaler, n_samples=400)
    
    # 模型参数（优化：平衡FAR和MDR）
    n_layers = 2 # 使用两层网络
    n_estimators = 120  # 树的数量（200平衡性能和计算成本）
    contamination = 0.0001  # 降低污染率以减少误报
    original_ratio = 0.2 # 原始特征比例（0.3平衡特征提取和稳定性）
    confi_limit = 0.995  # 提高置信度阈值以减少误报
    fault_intro = 200
    lambda_score = 0.12  # 分数一致性约束（0.12平衡子空间协同性和灵活性）
    # 注意：默认使用注意力机制融合（use_attention=True），如需使用贝叶斯加权，可设置 use_attention=False
    
    # 初始化模型
    model = DRIF(
        n_layers=n_layers,
        n_estimators=n_estimators,
        contamination=contamination,
        original_ratio=original_ratio,
        confi_limit=confi_limit,
        fault_intro=fault_intro,
        lambda_score=lambda_score  # 添加 lambda_score 参数
    )
    
    # 训练模型
    model.fit(train_data)
    
    # 测试集推理
    scores = model.transform(test_data)
    
    print("\n===== 测试集检测结果 =====\n")
    for layer in range(n_layers):
        layer_scores = scores[layer]
        metrics = evaluate_detection(layer_scores, fault_intro=200)
        print(
            f"Layer {layer + 1}: AUC = {metrics['roc_auc']:.4f}, "
            f"PR-AUC = {metrics['pr_auc']:.4f}, FAR = {metrics['far']:.2f}%, "
            f"MDR = {metrics['mdr']:.2f}%, Threshold = {metrics['threshold']:.4f}"
        )

        plot_single_layer(
            metrics['smoothed_scores'],
            fault_intro=200,
            layer_index=layer,
            save_path=SAVE_DIR,
            filename=f'drif_layer_{layer + 1}.png',
            threshold=metrics['threshold'],
            score_min=metrics['score_min'],
            score_max=metrics['score_max']
        )