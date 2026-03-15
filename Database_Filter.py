import pandas as pd 
import numpy as np
from rdkit import Chem
import os

# =========================================================
# 1. 核心模型参数：基于正向约束回归的最优权重 (Final IPPM Model)
# =========================================================
IPPM_WEIGHTS = {
    'LogP_Match': 1.6773,  # 第一驱动力：穿膜与生物有效性
    'COOH': 0.8886,        # 第二驱动力：高效螯合/诱导位点
    'NH_OH': 0.3652,       # 异羟肟酸特征位点 (Hydroxamic acid)
    'Ph_OH': 0.0678,       # 酚羟基位点
    'MW': 0.0,             # 物理体积 (回归系数为0，仅作过滤)
    'TPSA': -0.0195        # 极性表面积微弱惩罚
}

# 理想 LogP 中心点 (根据回归模型设定为 1.5)
LOGP_CENTER = 1.5 

# 文件路径设置
input_file = r'E:\Smetana_Analyses\Phytolith\COCONUT_Natural_Products.csv'
out_rice = r'E:\Smetana_Analyses\Phytolith\IPPM_Rice_Endogenous_Top500.csv'
out_microbe = r'E:\Smetana_Analyses\Phytolith\IPPM_Rhizosphere_Microbe_Top500.csv'

# =========================================================
# 2. 化学结构定义 (精准 SMARTS 匹配)
# =========================================================
SMARTS_PATTERNS = {
    # 酚羟基：连接在芳香环上的羟基
    'Ph_OH': Chem.MolFromSmarts('[OX2H1][c]'), 
    
    # 羧基：包含中性(COOH)和阴离子形式(COO-)，确保生理pH兼容性
    'COOH': Chem.MolFromSmarts('[CX3](=O)[O;H1,-1]'),
    
    # 异羟肟酸 (Hydroxamic Acid)：[C(=O)N-OH] 特征结构
    # 匹配 C(=O)NH-OH 或 C(=O)NR-OH，这是铁载体类物质的核心螯合基团
    'NH_OH': Chem.MolFromSmarts('[CX3](=[OX1])[NX3][OX2H1]') 
}

def analyze_molecule(smiles):
    """
    对单个 SMILES 进行化学特征提取与过滤
    """
    if pd.isna(smiles) or str(smiles).strip() == "": 
        return False, 0, 0, 0
    
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None: 
        return False, 0, 0, 0
    
    # 无卤化过滤 (Environmental Friendly Filter: Cl, Br, I)
    # ES&T 准则：排除潜在持久性有机污染物
    if any(atom.GetSymbol() in {'Cl', 'Br', 'I'} for atom in mol.GetAtoms()):
        return False, 0, 0, 0
    
    # 官能团计数
    nh_oh_count = len(mol.GetSubstructMatches(SMARTS_PATTERNS['NH_OH']))
    ph_oh_count = len(mol.GetSubstructMatches(SMARTS_PATTERNS['Ph_OH']))
    cooh_count = len(mol.GetSubstructMatches(SMARTS_PATTERNS['COOH']))
    
    return True, nh_oh_count, ph_oh_count, cooh_count

# =========================================================
# 3. 分块扫描全库 (Memory-Efficient Chunking)
# =========================================================
print(f"正在启动 IPPM 全库扫描...")
print(f"设定参数：LogP 中心 = {LOGP_CENTER}, MW 范围 = 150-1200")

# 预检列名映射 (解决不同编码导致的 ï»¿ 等前缀问题)
temp_df = pd.read_csv(input_file, sep=',', nrows=1, encoding='latin1')
def clean_col(c): return str(c).replace('ï»¿', '').replace('\ufeff', '').strip()
actual_columns = [clean_col(c) for c in temp_df.columns]
target_cols = ['canonical_smiles', 'name', 'molecular_weight', 'alogp', 'topological_polar_surface_area', 'organisms']

mapping = {}
for target in target_cols:
    for actual in temp_df.columns:
        if target.lower() == clean_col(actual).lower():
            mapping[target] = actual
            break

# 分块读取数据
reader = pd.read_csv(input_file, sep=',', chunksize=50000, encoding='latin1', 
                     engine='python', on_bad_lines='skip', usecols=list(mapping.values()))

rice_candidates = []
microbe_candidates = []

for i, chunk in enumerate(reader):
    chunk = chunk.rename(columns={v: k for k, v in mapping.items()})
    
    # 1. 强制数值转换
    chunk['molecular_weight'] = pd.to_numeric(chunk['molecular_weight'], errors='coerce')
    chunk['alogp'] = pd.to_numeric(chunk['alogp'], errors='coerce')
    chunk['topological_polar_surface_area'] = pd.to_numeric(chunk['topological_polar_surface_area'], errors='coerce')
    
    # 2. 基础物理筛选 (根据模型训练域设定)
    mask_physic = (chunk['molecular_weight'] >= 150) & (chunk['molecular_weight'] <= 1200) & \
                  (chunk['alogp'] >= -3.0) & (chunk['alogp'] <= 5.0)
    
    sub_chunk = chunk[mask_physic].dropna(subset=['organisms', 'name', 'canonical_smiles']).copy()
    if sub_chunk.empty: continue

    # 3. 执行化学结构分析 (异羟肟酸、羧基、酚羟基)
    res = [analyze_molecule(s) for s in sub_chunk['canonical_smiles']]
    sub_chunk['is_valid'] = [r[0] for r in res]
    sub_chunk['NH_OH'] = [r[1] for r in res] # 此处代表异羟肟酸数量
    sub_chunk['Ph_OH'] = [r[2] for r in res]
    sub_chunk['COOH'] = [r[3] for r in res]

    # 4. 活性位点硬过滤：至少具备一个有效的诱导官能团
    sub_chunk = sub_chunk[
        (sub_chunk['is_valid']) & 
        ((sub_chunk['Ph_OH'] > 0) | (sub_chunk['NH_OH'] > 0) | (sub_chunk['COOH'] > 0))
    ].copy()
    
    if sub_chunk.empty: continue

    # 5. 计算 IPPM 评分
    # 计算 LogP 匹配度分值
    sub_chunk['logp_match'] = LOGP_CENTER - abs(sub_chunk['alogp'] - LOGP_CENTER)
    
    # 综合模型得分
    sub_chunk['IPPM_Score'] = (
        sub_chunk['Ph_OH'] * IPPM_WEIGHTS['Ph_OH'] + 
        sub_chunk['NH_OH'] * IPPM_WEIGHTS['NH_OH'] + 
        sub_chunk['COOH'] * IPPM_WEIGHTS['COOH'] + 
        sub_chunk['logp_match'] * IPPM_WEIGHTS['LogP_Match'] + 
        sub_chunk['molecular_weight'] * IPPM_WEIGHTS['MW'] + 
        sub_chunk['topological_polar_surface_area'] * IPPM_WEIGHTS['TPSA']
    )
    
    # 6. 生物来源分类
    # 水稻内源
    mask_rice = sub_chunk['organisms'].str.contains('Oryza sativa|Oryza', case=False, na=False)
    # 根际微生物词簇
    microbe_terms = 'bacteria|fungi|streptomyces|bacillus|pseudomonas|rhizosphere|microb|actinomycete|mycelium|penicillium'
    mask_microbe = sub_chunk['organisms'].str.contains(microbe_terms, case=False, na=False)
    
    if any(mask_rice):
        rice_candidates.append(sub_chunk[mask_rice].copy())
    if any(mask_microbe):
        microbe_candidates.append(sub_chunk[mask_microbe].copy())
    
    if i % 10 == 0:
        print(f"已扫描 { (i+1)*50000 } 个分子...")

# =========================================================
# 4. 数据汇总、全局排序与结果导出
# ========================= ===============================
def finalize_export(candidates, path, label):
    if candidates:
        final_df = pd.concat(candidates)
        # 按照 SMILES 去重，确保结果唯一性
        final_df = final_df.drop_duplicates(subset=['canonical_smiles'])
        # 全局排序并截取 Top 500
        final_df = final_df.sort_values(by='IPPM_Score', ascending=False).head(500)
        
        # 移除辅助计算列
        cols_to_drop = ['is_valid', 'logp_match']
        final_df = final_df.drop(columns=[c for c in cols_to_drop if c in final_df.columns])
        
        # 保存为 UTF-8 with BOM 编码 (确保 Excel 打开不乱码)
        final_df.to_csv(path, index=False, encoding='utf-8-sig')
        print(f"\n[成功] {label} 名单已保存至: {path}")
        # 打印 Top 5 预览
        preview_cols = ['name', 'molecular_weight', 'alogp', 'COOH', 'NH_OH', 'Ph_OH', 'IPPM_Score']
        print(final_df[preview_cols].head(5))
    else:
        print(f"\n[警告] 未找到符合条件的 {label} 分子。")

# 执行导出
finalize_export(rice_candidates, out_rice, "水稻内源 IPPM 黑马")
finalize_export(microbe_candidates, out_microbe, "根际微生物 IPPM 黑马")

print("\n全库扫描任务已完成。")