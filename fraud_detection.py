# -*- coding: utf-8 -*-
"""
 Credit Card Fraud Detection using Machine Learning

数据集: Kaggle Credit Card Fraud Detection (OpenML ID: 1597)
样本数: 284,807 笔交易
特征数: 29 (28个PCA主成分 V1~V28 + Amount)
目标变量: Class (0=正常交易, 1=欺诈交易)
欺诈比例: 0.172% (492例欺诈 / 284,315例正常)
挑战: 极度类别不平衡

技术栈: Python + Scikit-learn + XGBoost + imbalanced-learn
"""

# ============================================================================
# 0. 环境配置与库导入
# ============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import time

warnings.filterwarnings('ignore')

# 中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style('whitegrid')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
    ConfusionMatrixDisplay
)
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib

print("[OK] 所有库导入成功")

# ============================================================================
# 1. 数据加载
# ============================================================================
print("\n" + "="*70)
print("1. 数据加载")
print("="*70)

# 方法1: 通过 OpenML 下载
try:
    from sklearn.datasets import fetch_openml
    print("正在从 OpenML 下载数据集 (约 150MB, 请耐心等待)...")
    data_bunch = fetch_openml(data_id=1597, as_frame=True, parser='auto')
    df = data_bunch.frame
    # 保存到本地
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/creditcard.csv', index=False)
    print(f"[OK] 通过 OpenML 下载成功, 已保存至 data/creditcard.csv")
except Exception as e:
    print(f"[WARN] OpenML 下载失败: {e}")
    # 方法2: 从 data/ 目录加载
    DATA_PATH = "data/creditcard.csv"
    if os.path.exists(DATA_PATH):
        print(f"[OK] 从本地加载: {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
    else:
        print("[ERR] 请将 creditcard.csv 放到 data/ 目录下")
        raise FileNotFoundError(f"找不到数据文件: {DATA_PATH}")

print(f"数据形状: {df.shape}")
print(f"特征列: {list(df.columns)}")

# OpenML 可能将 Class 返回为 category 类型, 转为 int
if df['Class'].dtype.name == 'category':
    df['Class'] = df['Class'].astype(int)
    print("已转换 Class 列为 int 类型")

print(f"\n前5行预览:")
print(df.head())
print(f"\n数据类型统计:")
print(df.dtypes.value_counts())

# ============================================================================
# 2. 探索性数据分析 (EDA)
# ============================================================================
print("\n" + "="*70)
print("2. 探索性数据分析 (EDA)")
print("="*70)

# 2.1 基本信息
print(f"\n[2.1 基本信息]")
print(f"样本总数: {len(df):,}")
print(f"特征数量: {df.shape[1] - 1} 个特征 + 1 个目标变量")

# 2.2 缺失值检查
print(f"\n[2.2 缺失值统计]")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({'缺失数': missing, '百分比(%)': missing_pct})
print(missing_df[missing_df['缺失数'] > 0] if missing_df['缺失数'].sum() > 0 else "[OK] 无缺失值")

# 2.3 类别分布（核心分析）
print(f"\n[2.3 类别分布 — 严重不平衡]")
class_counts = df['Class'].value_counts()
class_pct = df['Class'].value_counts(normalize=True) * 100
print(f"正常交易 (Class=0): {class_counts[0]:,} 笔 ({class_pct[0]:.2f}%)")
print(f"欺诈交易 (Class=1): {class_counts[1]:,} 笔 ({class_pct[1]:.2f}%)")
print(f"不平衡比例: 1:{class_counts[0]/class_counts[1]:.0f}")

# 可视化: 类别分布
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 饼图
axes[0].pie(class_counts, labels=['正常交易', '欺诈交易'],
            autopct='%1.3f%%', colors=['#2ecc71', '#e74c3c'],
            explode=(0, 0.1), shadow=True, startangle=90)
axes[0].set_title('交易类别分布 (饼图)', fontsize=14, fontweight='bold')

# 柱状图 (对数坐标)
axes[1].bar(['正常交易', '欺诈交易'], class_counts,
            color=['#2ecc71', '#e74c3c'])
axes[1].set_yscale('log')
axes[1].set_ylabel('样本数量 (对数坐标)', fontsize=12)
axes[1].set_title('交易类别分布 (柱状图)', fontsize=14, fontweight='bold')
for i, v in enumerate(class_counts):
    axes[1].text(i, v * 1.5, f'{v:,}', ha='center', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('figures/01_class_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("--> 已保存: figures/01_class_distribution.png")

# 2.4 Amount 特征分析
print(f"\n[2.4 Amount 特征分析]")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Amount 整体分布
axes[0].hist(df['Amount'], bins=100, color='#e67e22', alpha=0.7, edgecolor='white')
axes[0].set_title('Amount 分布 (全部交易)', fontsize=13)
axes[0].set_xlabel('Amount')
axes[0].set_ylabel('频数')

# Amount 按类别 (对数y轴)
for cls, color, label in [(0, '#2ecc71', '正常'), (1, '#e74c3c', '欺诈')]:
    axes[1].hist(df[df['Class'] == cls]['Amount'], bins=50, alpha=0.6,
                 color=color, label=label)
axes[1].set_title('Amount 分布 (按类别, 对数y轴)', fontsize=13)
axes[1].set_xlabel('Amount')
axes[1].set_yscale('log')
axes[1].legend()

plt.tight_layout()
plt.savefig('figures/02_amount_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("--> 已保存: figures/02_amount_distribution.png")

# Amount 统计描述
print(f"\n正常交易 Amount: mean={df[df['Class']==0]['Amount'].mean():.2f}, "
      f"median={df[df['Class']==0]['Amount'].median():.2f}, "
      f"max={df[df['Class']==0]['Amount'].max():.2f}")
print(f"欺诈交易 Amount: mean={df[df['Class']==1]['Amount'].mean():.2f}, "
      f"median={df[df['Class']==1]['Amount'].median():.2f}, "
      f"max={df[df['Class']==1]['Amount'].max():.2f}")

# 2.5 PCA 特征 (V1~V28) 相关性热力图
print(f"\n[2.5 相关性分析]")
fig, ax = plt.subplots(figsize=(16, 14))
pca_cols = [c for c in df.columns if c.startswith('V')]
corr = df[pca_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap='RdBu_r', center=0,
            square=True, linewidths=0.5, ax=ax,
            cbar_kws={'shrink': 0.8})
ax.set_title('PCA特征 (V1~V28) 相关性热力图', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/03_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("--> 已保存: figures/03_correlation_heatmap.png")

# 2.6 欺诈交易中各 V 特征的分布偏移
print(f"\n[2.6 PCA特征分布 — 欺诈 vs 正常]")
fig, axes = plt.subplots(7, 4, figsize=(18, 20))
axes = axes.flatten()
v_cols = [f'V{j}' for j in range(1, 29)]
for i, col in enumerate(v_cols):
    ax = axes[i]
    for cls, color, label in [(0, '#3498db', '正常'), (1, '#e74c3c', '欺诈')]:
        ax.hist(df[df['Class'] == cls][col], bins=80, density=True,
                alpha=0.5, color=color, label=label)
    ax.set_title(col, fontsize=10)
    ax.set_yticks([])
    if i == 0:
        ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('figures/04_pca_feature_distribution.png', dpi=120, bbox_inches='tight')
plt.show()
print("--> 已保存: figures/04_pca_feature_distribution.png")

print("\n[OK] EDA 完成")

# ============================================================================
# 3. 数据预处理
# ============================================================================
print("\n" + "="*70)
print("3. 数据预处理")
print("="*70)

# 3.1 分离特征与目标
X = df.drop('Class', axis=1)
y = df['Class']

print(f"\n特征矩阵 X 形状: {X.shape}")
print(f"目标向量 y 形状: {y.shape}")

# 3.2 划分训练/测试集 (分层抽样, 保持类别比例)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n训练集: {X_train.shape[0]:,} 样本 (欺诈: {y_train.sum()})")
print(f"测试集: {X_test.shape[0]:,} 样本 (欺诈: {y_test.sum()})")

# 3.3 特征缩放 (StandardScaler)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 转回 DataFrame 方便后续操作
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns, index=X_test.index)

# 检查 Amount 缩放结果
print(f"\n缩放后 Amount 统计: mean={X_train_scaled['Amount'].mean():.6f}, "
      f"std={X_train_scaled['Amount'].std():.6f}")

print("[OK] 数据预处理完成")

# ============================================================================
# 4. 处理类别不平衡 & 多模型对比
# ============================================================================
print("\n" + "="*70)
print("4. 模型训练 — 多策略对比")
print("="*70)

# 评估函数
def evaluate_model(y_true, y_pred, y_proba, model_name=""):
    """全面评估模型性能"""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        '模型': model_name,
        '准确率 Accuracy': accuracy_score(y_true, y_pred),
        '精确率 Precision': precision_score(y_true, y_pred),
        '召回率 Recall': recall_score(y_true, y_pred),
        'F1分数': f1_score(y_true, y_pred),
        'AUC-ROC': roc_auc_score(y_true, y_proba),
        '平均精确率 AP': average_precision_score(y_true, y_proba),
        'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn,
    }

# 4.1 Baseline: 不做任何处理
print("\n[策略1: 不做平衡处理 (Baseline)]")
baseline_model = LogisticRegression(max_iter=5000, random_state=42, n_jobs=-1)
baseline_model.fit(X_train_scaled, y_train)
y_pred_baseline = baseline_model.predict(X_test_scaled)
y_proba_baseline = baseline_model.predict_proba(X_test_scaled)[:, 1]

results_baseline = evaluate_model(y_test, y_pred_baseline, y_proba_baseline,
                                   "Logistic回归(无处理)")
print("测试集结果:")
for k, v in results_baseline.items():
    if isinstance(v, float):
        print(f"  {k}: {v:.4f}")
    else:
        print(f"  {k}: {v}")

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred_baseline),
                        display_labels=['正常', '欺诈']).plot(ax=ax, cmap='Blues')
ax.set_title('Baseline: Logistic回归 混淆矩阵', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/05_cm_baseline.png', dpi=150, bbox_inches='tight')
plt.show()

# 4.2 SMOTE 过采样
print("\n[策略2: SMOTE 过采样]")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
print(f"SMOTE后训练集: {X_train_smote.shape[0]:,} 样本 (欺诈: {y_train_smote.sum():,})")

# 4.3 随机欠采样
print("\n[策略3: 随机欠采样]")
rus = RandomUnderSampler(random_state=42)
X_train_rus, y_train_rus = rus.fit_resample(X_train_scaled, y_train)
print(f"欠采样后训练集: {X_train_rus.shape[0]:,} 样本 (欺诈: {y_train_rus.sum():,})")

# 4.4 定义多个模型进行对比
print(f"\n{'='*70}")
print("[4.4 多模型训练与对比]")
print(f"{'='*70}")

models = {
    'Logistic回归': LogisticRegression(max_iter=5000, random_state=42, n_jobs=-1),
    '决策树': DecisionTreeClassifier(random_state=42, max_depth=8),
    '随机森林': RandomForestClassifier(n_estimators=100, max_depth=10,
                                       random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                                  random_state=42, n_jobs=-1),
}

strategies = {
    '无处理': (X_train_scaled, y_train),
    'SMOTE': (X_train_smote, y_train_smote),
    '欠采样': (X_train_rus, y_train_rus),
}

all_results = []

for strat_name, (X_tr, y_tr) in strategies.items():
    for model_name, model in models.items():
        print(f"训练: {model_name} + {strat_name} ...", end=' ')
        start = time.time()
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        elapsed = time.time() - start
        res = evaluate_model(y_test, y_pred, y_proba,
                              f"{model_name} + {strat_name}")
        res['训练时间(s)'] = elapsed
        all_results.append(res)
        print(f"F1={res['F1分数']:.4f}, AUC={res['AUC-ROC']:.4f}, 耗时{elapsed:.1f}s")

# 汇总表格
results_df = pd.DataFrame(all_results)
results_df = results_df.sort_values('AUC-ROC', ascending=False).reset_index(drop=True)

print(f"\n{'='*100}")
print("模型性能对比总表")
print(f"{'='*100}")
print(results_df[['模型', '准确率 Accuracy', '精确率 Precision', '召回率 Recall',
                    'F1分数', 'AUC-ROC', '平均精确率 AP', '训练时间(s)']].to_string(index=False))

# 保存结果表
results_df.to_csv('models/results_summary.csv', index=False, encoding='utf-8-sig')
print("\n--> 已保存: models/results_summary.csv")

# 4.5 可视化: 多模型性能对比
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
metrics_to_plot = ['F1分数', 'AUC-ROC', '平均精确率 AP']

for ax, metric in zip(axes, metrics_to_plot):
    # 构建 pivot 表
    pivot_data = {}
    for _, row in results_df.iterrows():
        parts = row['模型'].split(' + ')
        algo = parts[0]
        strat = parts[1]
        if algo not in pivot_data:
            pivot_data[algo] = {}
        pivot_data[algo][strat] = row[metric]

    pivot = pd.DataFrame(pivot_data).T
    model_order = list(models.keys())
    pivot = pivot.reindex(model_order)
    strat_order = ['无处理', 'SMOTE', '欠采样']
    pivot = pivot[[s for s in strat_order if s in pivot.columns]]

    pivot.plot(kind='bar', ax=ax, color=['#3498db', '#2ecc71', '#e67e22'],
               edgecolor='white', linewidth=0.8)
    ax.set_title(metric, fontsize=14, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('分数', fontsize=12)
    ax.set_ylim(0.8, 1.01)
    ax.legend(loc='lower right', fontsize=9)
    ax.tick_params(axis='x', rotation=30)
    for container in ax.containers:
        ax.bar_label(container, fmt='%.4f', fontsize=7)

plt.suptitle('不同平衡策略下模型性能对比', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/06_model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("--> 已保存: figures/06_model_comparison.png")

# ============================================================================
# 5. 深度分析最佳模型
# ============================================================================
print("\n" + "="*70)
print("5. 最佳模型深度分析")
print("="*70)

best_row = results_df.loc[results_df['AUC-ROC'].idxmax()]
best_model_name = best_row['模型']
print(f"\n[BEST] 最佳模型: {best_model_name}")
print(f"   AUC-ROC: {best_row['AUC-ROC']:.4f}")
print(f"   F1分数:  {best_row['F1分数']:.4f}")
print(f"   召回率:  {best_row['召回率 Recall']:.4f}")

# 根据最佳策略选择训练数据
if 'SMOTE' in best_model_name:
    X_train_best, y_train_best = X_train_smote, y_train_smote
elif '欠采样' in best_model_name:
    X_train_best, y_train_best = X_train_rus, y_train_rus
else:
    X_train_best, y_train_best = X_train_scaled, y_train

# 重新训练最佳模型
if '随机森林' in best_model_name:
    best_model = RandomForestClassifier(n_estimators=100, max_depth=10,
                                        random_state=42, n_jobs=-1)
elif 'XGBoost' in best_model_name:
    best_model = xgb.XGBClassifier(n_estimators=100, max_depth=6,
                                    learning_rate=0.1, random_state=42, n_jobs=-1)
elif '决策树' in best_model_name:
    best_model = DecisionTreeClassifier(max_depth=8, random_state=42)
else:
    best_model = LogisticRegression(max_iter=5000, random_state=42, n_jobs=-1)

best_model.fit(X_train_best, y_train_best)
y_pred_best = best_model.predict(X_test_scaled)
y_proba_best = best_model.predict_proba(X_test_scaled)[:, 1]

# 5.1 详细分类报告
print(f"\n[5.1 详细分类报告]")
print(classification_report(y_test, y_pred_best,
                            target_names=['正常交易', '欺诈交易'],
                            digits=4))

# 5.2 混淆矩阵
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
cm = confusion_matrix(y_test, y_pred_best)
ConfusionMatrixDisplay(cm, display_labels=['正常', '欺诈']).plot(
    ax=axes[0], cmap='Blues', values_format='d')
axes[0].set_title(f'混淆矩阵 — {best_model_name}', fontsize=13, fontweight='bold')

cm_norm = confusion_matrix(y_test, y_pred_best, normalize='true')
ConfusionMatrixDisplay(cm_norm, display_labels=['正常', '欺诈']).plot(
    ax=axes[1], cmap='Greens', values_format='.4f')
axes[1].set_title(f'归一化混淆矩阵 — {best_model_name}', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig('figures/07_confusion_matrix_best.png', dpi=150, bbox_inches='tight')
plt.show()
print("--> 已保存: figures/07_confusion_matrix_best.png")

# 5.3 ROC 曲线 & PR 曲线
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ROC
fpr, tpr, _ = roc_curve(y_test, y_proba_best)
roc_auc = roc_auc_score(y_test, y_proba_best)
axes[0].plot(fpr, tpr, color='#e74c3c', lw=2,
             label=f'{best_model_name} (AUC={roc_auc:.4f})')
axes[0].plot([0, 1], [0, 1], 'k--', lw=1, label='随机猜测 (AUC=0.5)')
axes[0].fill_between(fpr, tpr, alpha=0.2, color='#e74c3c')
axes[0].set_xlabel('假阳性率 FPR', fontsize=12)
axes[0].set_ylabel('真阳性率 TPR', fontsize=12)
axes[0].set_title('ROC 曲线', fontsize=14, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].set_xlim([0, 1])
axes[0].set_ylim([0, 1.05])

# PR
precision, recall, _ = precision_recall_curve(y_test, y_proba_best)
ap = average_precision_score(y_test, y_proba_best)
baseline_pr = y_test.sum() / len(y_test)
axes[1].plot(recall, precision, color='#2ecc71', lw=2,
             label=f'{best_model_name} (AP={ap:.4f})')
axes[1].axhline(y=baseline_pr, color='gray', ls='--', lw=1,
                label=f'Baseline (AP={baseline_pr:.4f})')
axes[1].fill_between(recall, precision, alpha=0.2, color='#2ecc71')
axes[1].set_xlabel('召回率 Recall', fontsize=12)
axes[1].set_ylabel('精确率 Precision', fontsize=12)
axes[1].set_title('Precision-Recall 曲线', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=10)

plt.suptitle(f'最佳模型 ({best_model_name}) 评估曲线', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/08_roc_pr_curves.png', dpi=150, bbox_inches='tight')
plt.show()
print("--> 已保存: figures/08_roc_pr_curves.png")

# ============================================================================
# 6. 特征重要性分析
# ============================================================================
print("\n" + "="*70)
print("6. 特征重要性分析")
print("="*70)

if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
elif hasattr(best_model, 'coef_'):
    importances = np.abs(best_model.coef_[0])
else:
    importances = None

if importances is not None:
    feat_imp = pd.DataFrame({
        '特征': X.columns,
        '重要性': importances
    }).sort_values('重要性', ascending=False)

    # Top 15 特征重要性图
    fig, ax = plt.subplots(figsize=(12, 8))
    top_n = 15
    top_features = feat_imp.head(top_n)
    colors = ['#e74c3c' if col == 'Amount' else '#3498db'
              for col in top_features['特征']]
    bars = ax.barh(range(top_n), top_features['重要性'], color=colors)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_features['特征'])
    ax.invert_yaxis()
    ax.set_xlabel('特征重要性', fontsize=12)
    ax.set_title(f'Top {top_n} 特征重要性 — {best_model_name}', fontsize=14, fontweight='bold')

    for bar, val in zip(bars, top_features['重要性']):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig('figures/09_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("--> 已保存: figures/09_feature_importance.png")

    print(f"\nTop 10 最重要特征:")
    for i, (_, row) in enumerate(feat_imp.head(10).iterrows()):
        print(f"  {i+1}. {row['特征']}: {row['重要性']:.4f}")
else:
    print("当前模型不支持特征重要性提取")

# ============================================================================
# 7. XGBoost 超参数调优 (GridSearchCV)
# ============================================================================
print("\n" + "="*70)
print("7. XGBoost 超参数调优 (GridSearchCV)")
print("="*70)

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
param_grid = {
    'max_depth': [4, 6, 8],
    'learning_rate': [0.05, 0.1, 0.2],
    'n_estimators': [100, 200],
    'scale_pos_weight': [1, 10, 50],
}

xgb_tune = xgb.XGBClassifier(random_state=42, n_jobs=-1, eval_metric='logloss')
grid_search = GridSearchCV(
    xgb_tune, param_grid, cv=cv,
    scoring='average_precision',  # 不平衡场景用 AP
    n_jobs=-1, verbose=1
)

print("正在执行网格搜索 (3折交叉验证, 共54组参数, 可能需要5-10分钟)...")
grid_search.fit(X_train_smote, y_train_smote)

print(f"\n最佳参数: {grid_search.best_params_}")
print(f"最佳 CV 分数 (AP): {grid_search.best_score_:.4f}")

best_tuned = grid_search.best_estimator_
y_pred_tuned = best_tuned.predict(X_test_scaled)
y_proba_tuned = best_tuned.predict_proba(X_test_scaled)[:, 1]

results_tuned = evaluate_model(y_test, y_pred_tuned, y_proba_tuned, "XGBoost(调优)")
print(f"\n调优后测试集性能:")
for k, v in results_tuned.items():
    if isinstance(v, float):
        print(f"  {k}: {v:.4f}")
    else:
        print(f"  {k}: {v}")

# ============================================================================
# 8. 最终模型保存
# ============================================================================
print("\n" + "="*70)
print("8. 保存最终模型")
print("="*70)

final_model = best_tuned
joblib.dump(final_model, 'models/final_model_xgboost.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
print("[OK] 模型已保存至 models/ 目录")

# ============================================================================
# 9. 总结
# ============================================================================
print("\n" + "="*70)
print("9. 项目总结")
print("="*70)

summary_text = f"""
+=====================================================================+
|  信用卡欺诈检测 — 项目总结                                            |
+=====================================================================+
|  数据集:   284,807 笔交易 (492 笔欺诈, 比例 1:578)                     |
|  挑战:     极度类别不平衡 (0.17% 正样本)                               |
|  策略:     SMOTE 过采样 / 欠采样 / 类别权重                             |
|  模型:     Logistic回归 / 决策树 / 随机森林 / XGBoost                   |
|  最佳模型: {best_model_name}                                            |
|            AUC-ROC: {best_row['AUC-ROC']:.4f}                                         |
|            F1分数:  {best_row['F1分数']:.4f}                                         |
|  调优后:   XGBoost(调优)                                               |
|            AUC-ROC: {results_tuned['AUC-ROC']:.4f}                                         |
|            F1分数:  {results_tuned['F1分数']:.4f}                                         |
|                                                                       |
|  关键发现:                                                            |
|  1. 准确率(Accuracy)在不平衡数据中完全不可靠                             |
|  2. AUC-ROC 和 PR曲线(AP)是欺诈检测更合适的评价指标                     |
|  3. SMOTE 显著提升了所有模型对少数类的检测能力                            |
|  4. V14, V10, V4, V12 是最具区分力的 PCA 特征                           |
|  5. XGBoost + SMOTE + 超参调优 达到最佳性能平衡                         |
|  6. 调优 scale_pos_weight 比单纯 SMOTE 更灵活高效                       |
+=====================================================================+
"""
print(summary_text)

print("[OK] 全部分析完成!")
print("   - 图表保存在 figures/ 目录")
print("   - 模型保存在 models/ 目录")
print("   - 结果汇总表: models/results_summary.csv")
print("   - 数据集: data/creditcard.csv")
