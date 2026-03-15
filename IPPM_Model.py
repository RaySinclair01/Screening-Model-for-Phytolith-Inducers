import pandas as pd    
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso

# ==========================================
# 1. 数据处理 (保持您的逻辑不变)
# ==========================================
experimental_data = {
    'Molecule': ['Acetohydroxamic', 'HDS', 'Protocatechuic', 'Tannic', 'Citric', 'Succinic',
                 'Sarcosine', 'Quercetin', 'Procyanidin', 'DHBZ', 'DMAB'],
    'MW': [75.07, 560.68, 154.12, 1701.18, 192.12, 118.09, 271.39, 302.23, 578.52, 135.16, 165.19],
    'LogP': [-1.16, -1.65, 0.89, 0.48, -1.72, -0.59, 3.32, 1.48, 1.12, 1.15, 1.42],
    'OsNAC4': [0.6877, 1.0, 1.4076, 2.8513, 0.7219, 2.6573, 0.8970, 4.9473, 2.6913, 1.2730, 4.0982],
    'WRKY62': [3.1748, 1.0, 3.6050, 2.2501, 3.5635, 1.7111, 1.0138, 1.8467, 3.0737, 2.4966, 31.1249],
    'OsCCR13': [0.6070, 1.0, 4.8065, 3.9449, 0.8970, 0.7295, 0.4697, 2.0420, 0.4579, 11.3398, 0.9427],
    'OsCesA1': [1.9453, 1.0, 3.0419, 1.2127, 2.1559, 1.7838, 1.3149, 1.4657, 1.1006, 3.1565, 5.8563],
    'OsLTP1.17': [1.0754, 1.0, 1.3644, 1.6838, 1.8403, 1.2760, 1.3676, 2.6207, 1.7552, 1.7962, 1.7230],
    'NH_OH': [1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    'COOH': [0, 0, 1, 0, 3, 2, 1, 0, 0, 0, 1],
    'Ph_OH': [0, 0, 2, 25, 0, 0, 0, 4, 6, 0, 0]
}
df = pd.DataFrame(experimental_data)

# PCA 提取 BII
genes = ['OsNAC4', 'WRKY62', 'OsCCR13', 'OsCesA1', 'OsLTP1.17']
Y_std = StandardScaler().fit_transform(np.log2(df[genes]))
pca = PCA(n_components=1)
df['BII'] = pca.fit_transform(Y_std).ravel()
if pca.components_[0].mean() < 0: df['BII'] = -df['BII']
pca_loadings = pd.Series(pca.components_[0], index=['OsNAC4', 'WRKY62', 'OsCCR13', 'OsCesA1', 'OsLTP1.17'])

# Lasso 回归
df['LogP_Match'] = 1.5 - abs(df['LogP'] - 1.5)
descriptors = ['LogP_Match', 'Ph_OH', 'COOH', 'NH_OH', 'MW']
X_std = StandardScaler().fit_transform(df[descriptors])
reg = Lasso(alpha=0.01, positive=True) 
reg.fit(X_std, df['BII'])
weights = pd.Series(reg.coef_, index=descriptors).sort_values(ascending=True)

# ==========================================
# 2. SCI 绘图配置 (ES&T 标准)
# ==========================================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['axes.linewidth'] = 1.2  # 边框粗细

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), dpi=300)
plt.subplots_adjust(wspace=0.4)

# --- Panel A: PCA Loadings (Gene Contributions) ---
colors_pca = sns.color_palette("viridis", len(genes))
bars1 = ax1.barh(pca_loadings.index, pca_loadings.values, color=colors_pca, edgecolor='black', linewidth=1, height=0.6)
ax1.set_xlabel('PCA Loadings on PC1', fontsize=12, fontweight='bold')
ax1.set_title('A. Biomineralization Induction Index', fontsize=13, fontweight='bold', loc='left', pad=15)
ax1.tick_params(axis='both', labelsize=10)
ax1.axvline(0, color='black', linewidth=0.8)
ax1.set_xlim(0, 0.6)

# --- Panel B: Lasso Standardized Weights (Descriptor Importance) ---
# 剔除权重为0的 (如 MW)，让图表更简洁
weights_plot = weights[weights > 0]
colors_lasso = sns.color_palette("magma", len(weights_plot))
bars2 = ax2.barh(weights_plot.index, weights_plot.values, color=colors_lasso, edgecolor='black', linewidth=1, height=0.6)
ax2.set_xlabel('Standardized Coefficients', fontsize=12, fontweight='bold')
ax2.set_title('B. IPPM Descriptor Weighting', fontsize=13, fontweight='bold', loc='left', pad=15)
ax2.tick_params(axis='both', labelsize=10)
ax2.axvline(0, color='black', linewidth=0.8)

# 为每个条形图添加数值标签 (SCI 常用风格)
for ax in [ax1, ax2]:
    for bar in ax.patches:
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{bar.get_width():.2f}', va='center', fontsize=9, fontweight='bold')

# 移除冗余的上、右边框
for ax in [ax1, ax2]:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', linestyle='--', alpha=0.3)

plt.tight_layout()

# 保存高质量图像
# plt.savefig('IPPM_Weight_Logic.pdf', bbox_inches='tight') # 投稿建议用PDF
plt.show()