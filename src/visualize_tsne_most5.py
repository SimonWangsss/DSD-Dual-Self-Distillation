import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import silhouette_score
import seaborn as sns
import os
import argparse
import sys
from tqdm import tqdm
from pathlib import Path
from collections import Counter

# 路径设置
current_file = Path(__file__).resolve()
project_root = current_file.parents[1]
sys.path.insert(0, str(project_root))

from src.utils import initialize_config, LABELS
from src.training.lightningmodule.audio_tagging import AudioTagging

def get_features_and_labels(config_yaml, checkpoint_path, target_layer_idx, max_samples=3000):
    """
    加载模型并提取指定层的特征和对应的标签
    """
    from src.utils import parse_yaml
    configs = parse_yaml(config_yaml)
    
    # 实例化 DataModule
    data_module = initialize_config(configs['datamodule'])
    data_module.setup()
    val_loader = data_module.val_dataloader()
    
    print(f"Loading checkpoint: {checkpoint_path}")
    pl_model = AudioTagging.load_from_checkpoint(
        checkpoint_path,
        map_location='cpu',
        strict=False,
        **configs['lightning_module']['args']
    )
    pl_model.eval()
    pl_model.cuda()

    features = []
    
    def hook_fn(module, input, output):
        # output: [Batch, Tokens, Dim] -> Mean Pooling -> [Batch, Dim]
        if isinstance(output, torch.Tensor) and output.dim() == 3:
            feat = output[:, 1:, :].mean(dim=1) 
        else:
            feat = output
        features.append(feat.detach().cpu())

    # 注册 Hook
    if hasattr(pl_model.model, 'backbone'):
        target_module = pl_model.model.backbone.blocks[target_layer_idx]
    else:
        target_module = pl_model.model.blocks[target_layer_idx]
        
    handle = target_module.register_forward_hook(hook_fn)
    print(f"Hook registered on block {target_layer_idx}")

    collected_feats = []
    collected_labels = []
    label_list = LABELS[configs['datamodule']['args']['train_dataloader']['dataset']['args']['label_set']]
    
    print(f"Extracting features (Collecting all single-event samples)...")
    with torch.no_grad():
        for batch in tqdm(val_loader):
            waveform = batch['mixture'].cuda()
            labels = batch['label_vector']
            
            features.clear()
            
            pl_model.model({'waveform': waveform}) 
            
            if not features:
                continue

            batch_feats = features[0] # [B, Dim]
            
            # 筛选单事件样本
            for i in range(len(labels)):
                lbl = labels[i]
                if lbl.sum() == 1: 
                    class_idx = torch.argmax(lbl).item()
                    class_name = label_list[class_idx]
                    
                    # 策略修改：先收集所有单事件样本，不再硬编码过滤
                    collected_feats.append(batch_feats[i].numpy())
                    collected_labels.append(class_name)
            
            # 收集足够多的样本后再停止（为了后续能选出Top 5）
            if len(collected_feats) >= max_samples:
                break
    
    handle.remove()
    
    # --- 自动筛选 Top 5 类别 ---
    if not collected_labels:
        print("No single-event samples found!")
        return np.array([]), np.array([])

    # 统计类别数量
    counts = Counter(collected_labels)
    print(f"Class distribution found: {counts}")
    
    # 选出样本最多的 5 个类别（保证有数据且类别不同）
    top_classes = [cls for cls, count in counts.most_common(5)]
    print(f"Selecting Top 5 classes for t-SNE: {top_classes}")
    
    # 过滤数据
    final_feats = []
    final_labels = []
    for feat, label in zip(collected_feats, collected_labels):
        if label in top_classes:
            final_feats.append(feat)
            final_labels.append(label)
            
    print(f"Final samples for plotting: {len(final_feats)}")
    return np.array(final_feats), np.array(final_labels)

def evaluate_separability(features, labels):
    """计算 k-NN 准确率 和 轮廓系数"""
    if len(features) == 0:
        return 0.0, 0.0
    
    # --- 安全检查：如果只有一个类别，无法计算轮廓系数 ---
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        print(f"Warning: Only 1 class found ({unique_labels}), skipping metrics.")
        return 0.0, 0.0

    # 动态调整 k 值，防止样本过少报错
    n_neighbors = min(5, len(features) - 1)
    cv = min(5, len(features) // 2)
    
    if n_neighbors < 1 or cv < 2:
         return 0.0, 0.0

    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    acc_scores = cross_val_score(knn, features, labels, cv=cv)
    avg_acc = acc_scores.mean()
    sil_score = silhouette_score(features, labels, metric='cosine')
    return avg_acc, sil_score

def plot_tsne(features, labels, title, save_path):
    if len(features) == 0:
        print("No features to plot.")
        return

    # -------- 样式配置开始 --------
    # 1. 强制 Times New Roman 字体
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['axes.unicode_minus'] = False 
    
    # 2. 基础字号
    plt.rcParams['font.size'] = 24
    plt.rcParams['axes.labelsize'] = 24
    plt.rcParams['xtick.labelsize'] = 20
    plt.rcParams['ytick.labelsize'] = 20
    # -------- 样式配置结束 --------

    print(f"Running t-SNE on {len(features)} samples...")
    # perplexity 调小一点适应较少的数据点
    perp = min(30, len(features) - 1)
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto', perplexity=perp)
    X_embedded = tsne.fit_transform(features)
    
    # 画布大小
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 绘图参数调整
    sns.scatterplot(
        x=X_embedded[:,0], 
        y=X_embedded[:,1], 
        hue=labels, 
        palette='Set1', # 鲜艳的配色
        style=labels,   # 不同类别不同形状
        s=200,          # 点的大小进一步加大
        alpha=0.9,      # 透明度
        ax=ax,
        edgecolor='k',  # 给点加个黑边
        linewidth=0.5
    )
    
    # 边框加粗
    for spine in ax.spines.values():
        spine.set_linewidth(2.5)
        spine.set_color('black')

    # 刻度线加粗
    ax.tick_params(width=2.5, length=6)

    # 标题
    ax.set_title(title, fontsize=28, weight='bold', pad=20, fontname='Times New Roman')
    
    # 图例优化
    plt.legend(
        bbox_to_anchor=(1.02, 1), 
        loc=2, 
        borderaxespad=0., 
        fontsize=18, 
        title_fontsize=20,
        frameon=False
    )
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {save_path}")
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("--ckpt_proposed", type=str, required=True)
    parser.add_argument("--ckpt_baseline", type=str, required=True)
    parser.add_argument("--layer", type=int, default=10)
    args = parser.parse_args()

    # 1. Proposed
    feats_p, labels_p = get_features_and_labels(args.config, args.ckpt_proposed, args.layer)
    acc_p, sil_p = evaluate_separability(feats_p, labels_p)
    print(f"Proposed Layer {args.layer} -> k-NN Acc: {acc_p:.4f}, Silhouette: {sil_p:.4f}")
    
    plot_tsne(feats_p, labels_p, 
              f"Proposed (Layer {args.layer})\nAcc: {acc_p:.2f}, Sil: {sil_p:.2f}", 
              f"tsne_proposed_layer{args.layer}.png")

    # 2. Baseline
    feats_b, labels_b = get_features_and_labels(args.config, args.ckpt_baseline, args.layer)
    acc_b, sil_b = evaluate_separability(feats_b, labels_b)
    print(f"Baseline Layer {args.layer} -> k-NN Acc: {acc_b:.4f}, Silhouette: {sil_b:.4f}")

    plot_tsne(feats_b, labels_b, 
              f"Baseline (Layer {args.layer})\nAcc: {acc_b:.2f}, Sil: {sil_b:.2f}",
              f"tsne_baseline_layer{args.layer}.png")