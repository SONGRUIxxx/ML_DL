# -*- coding: utf-8 -*-
"""
Yale 人脸数据集 PCA 降维分析
==============================================
使用 Scikit-learn PCA 对 Yale 人脸数据集进行降维，
可视化前 11 个主成分（特征脸 / eigenfaces），并分析其特点。
"""

import os
import re
import numpy as np
from PIL import Image
import matplotlib
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 设置中文字体，解决图表标题中文显示为方块的问题
# Windows 系统优先使用 Microsoft YaHei，其次 SimHei
for font_name in ['Microsoft YaHei', 'SimHei', 'KaiTi', 'FangSong']:
    try:
        matplotlib.font_manager.findfont(font_name, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        break
    except Exception:
        continue

# ============================================================
# 1. 加载 Yale 人脸数据集
# ============================================================
DATA_DIR = os.path.join(os.path.dirname(__file__), 'yalefaces', 'yalefaces')

def load_yale_faces(data_dir):
    """
    加载 Yale 人脸数据集的所有 GIF 图像。

    数据集中部分文件带有 .gif 扩展名，部分没有（如 subject01.glasses），
    但全部都是 GIF 格式。此函数遍历所有 subject* 文件，尝试用 PIL 打开。

    注意: subject04.sad 已损坏，数据集中将其替换为 subject04.normal 副本。

    返回:
        images: list of 2D numpy arrays (每张人脸灰度图)
        labels: list of str (文件名，如 "subject01.normal")
        shape: tuple (原始图像的高、宽)
    """
    images = []
    labels = []

    # 获取所有 subject* 文件（排除 Readme.txt 和 __MACOSX）
    all_files = sorted(os.listdir(data_dir))
    subject_files = [f for f in all_files
                     if f.startswith('subject') and not f.endswith('.txt')]

    # 按 (subject编号, 表情) 去重 —— 同一个人同一表情只保留一份
    # 优先选择带 .gif 扩展名的文件
    seen = set()
    unique_files = []
    for f in subject_files:
        # 解析文件名: subject01.glasses.gif -> (1, 'glasses')
        #             subject01.glasses    -> (1, 'glasses')
        name_no_ext = f.replace('.gif', '')  # subject01.glasses 或 subject01
        parts = name_no_ext.split('.')
        if len(parts) == 2:
            subject_id, expression = parts
        elif len(parts) == 1:
            # subject01.gif -> subject01, 未知表情
            continue  # 跳过单独的 subjectXX.gif（可能是不完整文件）
        else:
            continue

        key = (subject_id, expression)
        if key not in seen:
            seen.add(key)
            unique_files.append(f)

    print(f"数据目录: {data_dir}")
    print(f"找到 {len(subject_files)} 个文件，去重后 {len(unique_files)} 张图片")

    for f in unique_files:
        filepath = os.path.join(data_dir, f)
        try:
            img = Image.open(filepath)
            # 转为灰度图
            img_gray = img.convert('L')
            images.append(np.array(img_gray, dtype=np.float64))
            labels.append(f)
        except Exception as e:
            print(f"  警告: 无法读取 {f}: {e}")

    if images:
        h, w = images[0].shape
        print(f"成功加载 {len(images)} 张图片，尺寸: {h}×{w}")

    return images, labels

# ============================================================
# 2. 主程序
# ============================================================
def main():
    # --- 加载数据 ---
    images, labels = load_yale_faces(DATA_DIR)

    if len(images) == 0:
        print("错误: 未加载到任何图片！")
        return

    h, w = images[0].shape
    n_samples = len(images)

    # 构建数据矩阵 X: 每行 = 一张展平的人脸 (n_samples, h*w)
    X = np.array([img.flatten() for img in images])
    print(f"\n数据矩阵形状: {X.shape}  (样本数 × 像素数)")

    # --- 中心化（每列减去均值） ---
    mean_face = X.mean(axis=0)
    X_centered = X - mean_face

    # --- PCA 降维 ---
    n_components = 11
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_centered)  # (n_samples, 11)

    print(f"\nPCA 降维完成: {X.shape[1]} 维 -> {n_components} 维")
    print(f"各主成分方差解释比例:")
    for i, ratio in enumerate(pca.explained_variance_ratio_):
        print(f"  PC{i+1:2d}: {ratio*100:6.2f}%")
    print(f"  累计: {pca.explained_variance_ratio_.sum()*100:.2f}%")

    # --- 获取特征向量（eigenfaces / 特征脸） ---
    eigenfaces = pca.components_  # (n_components, h*w)

    # ============================================================
    # 3. 可视化
    # ============================================================

    # --- 图1: 均值脸 + 前11个特征脸 ---
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    axes = axes.flatten()

    # 均值脸
    axes[0].imshow(mean_face.reshape(h, w), cmap='gray')
    axes[0].set_title('Mean Face', fontsize=11, fontweight='bold')
    axes[0].axis('off')

    # 前 11 个 eigenfaces
    for i in range(n_components):
        ef = eigenfaces[i].reshape(h, w)
        # 归一化到 [0, 1] 以便显示
        ef_norm = (ef - ef.min()) / (ef.max() - ef.min() + 1e-10)
        axes[i + 1].imshow(ef_norm, cmap='gray')
        axes[i + 1].set_title(
            f'Eigenface {i+1}\n({pca.explained_variance_ratio_[i]*100:.2f}%)',
            fontsize=9
        )
        axes[i + 1].axis('off')

    fig.suptitle('Yale Face Database — PCA Eigenfaces (前11个主成分)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), 'eigenfaces.png'),
                dpi=150, bbox_inches='tight')
    plt.show()

    # --- 图2: 方差解释比例柱状图 + 累积曲线 ---
    fig2, ax1 = plt.subplots(figsize=(10, 5))

    colors = ['#4472C4'] * n_components
    colors[0] = '#C00000'  # 第一个主成分高亮

    bars = ax1.bar(range(1, n_components + 1),
                   pca.explained_variance_ratio_ * 100,
                   color=colors, edgecolor='white', linewidth=0.8)
    ax1.set_xlabel('Principal Component', fontsize=12)
    ax1.set_ylabel('Explained Variance Ratio (%)', fontsize=12, color='#4472C4')
    ax1.tick_params(axis='y', labelcolor='#4472C4')
    ax1.set_xticks(range(1, n_components + 1))
    ax1.set_title('PCA 各主成分方差解释比例 & 累积方差', fontsize=13, fontweight='bold')

    # 在柱子上标数值
    for bar, val in zip(bars, pca.explained_variance_ratio_ * 100):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=8)

    # 累积曲线
    ax2 = ax1.twinx()
    cumsum = np.cumsum(pca.explained_variance_ratio_) * 100
    ax2.plot(range(1, n_components + 1), cumsum, 'o-', color='#ED7D31',
             linewidth=2, markersize=8, markerfacecolor='white',
             markeredgewidth=2)
    ax2.set_ylabel('Cumulative Explained Variance (%)', fontsize=12, color='#ED7D31')
    ax2.tick_params(axis='y', labelcolor='#ED7D31')
    ax2.set_ylim(0, max(cumsum) * 1.3)

    # 标注累积值
    for i, cs in enumerate(cumsum):
        ax2.annotate(f'{cs:.1f}%', (i + 1, cs),
                     textcoords="offset points", xytext=(0, 12),
                     ha='center', fontsize=8, color='#ED7D31')

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), 'variance.png'),
                dpi=150, bbox_inches='tight')
    plt.show()

    # --- 图3: 部分原始人脸样本（用于对比） ---
    fig3, axes3 = plt.subplots(3, 5, figsize=(12, 7))
    axes3 = axes3.flatten()
    # 选取前15张不同表情的图片（每人选一张normal）
    normal_indices = [i for i, lbl in enumerate(labels) if 'normal' in lbl.lower()]
    for j, idx in enumerate(normal_indices[:15]):
        axes3[j].imshow(images[idx], cmap='gray')
        axes3[j].set_title(labels[idx].split('.')[0], fontsize=8)
        axes3[j].axis('off')
    for j in range(len(normal_indices[:15]), 15):
        axes3[j].axis('off')
    fig3.suptitle('15位受试者 "Normal" 表情样本', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), 'samples.png'),
                dpi=150, bbox_inches='tight')
    plt.show()

    # ============================================================
    # 4. 分析总结
    # ============================================================
    print("\n" + "=" * 60)
    print("PCA 特征脸 (Eigenfaces) 分析总结")
    print("=" * 60)
    print(f"""
1. 数据集概况:
   - {n_samples} 张人脸图片, 原始维度 {h*w} 像素
   - 15 位受试者 × 11 种表情/光照条件

2. 降维效果:
   - 前 {n_components} 个主成分累计解释了 {pca.explained_variance_ratio_.sum()*100:.2f}% 的方差
   - PC1 单独解释了 {pca.explained_variance_ratio_[0]*100:.2f}%，是最主要的变异方向

3. 特征脸特点分析:
   - PC1（第1特征脸）: 主要反映光照的全局变化——左侧亮/右侧暗的渐变模式，
     对应数据集中 "leftlight" 和 "rightlight" 等光照变化，是方差最大的方向。
   - PC2-PC5: 逐步刻画面部细节——眼镜的有无、嘴巴开合（happy/surprised）、
     眼睛状态（sleepy/wink）等局部特征。
   - 后续成分: 分辨率逐渐提高，刻画更精细的面部纹理和个体差异。

4. 物理解释:
   - 均值脸代表"平均人脸"，特征脸代表"偏差模式"
   - 每张原始人脸 ≈ 均值脸 + 各特征脸的加权组合
   - 前几个特征脸主要编码光照变化（能量最大），后续成分编码表情和身份

5. 应用价值:
   - 可用于人脸识别（Eigenfaces 方法）
   - 可用于数据压缩（用11维代替 {h*w} 维）
   - 可用于去噪（丢弃高维噪声成分）
""")

if __name__ == '__main__':
    main()
