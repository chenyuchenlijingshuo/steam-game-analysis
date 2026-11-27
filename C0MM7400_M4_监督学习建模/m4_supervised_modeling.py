# -*- coding: utf-8 -*-
"""
C0MM7400 · M4 监督学习建模 (Q3 成功密码: 什么特征决定好评)
---------------------------------------------------------
输入: M1 清洗成果 steam_games_cleaned_m1_full.csv (6,548 款 2021-2025 活跃游戏)
目标: target_high_rating_90 = 好评率 > 90% ("神作线", 正类 34.0%)
模型: 逻辑回归 (基线) + 随机森林 + SVM·RBF 核 (对齐课程 Lecture 9-11)
防泄漏: 特征仅含"发售前可知"的结构性特征, 排除一切评分派生列与事后热度列
输出: 指标 CSV + 特征重要性 CSV + 混淆矩阵 CSV + 4 张 Tufte 极简风图表
课件对齐:
  - L9: 训练/测试划分、K 折交叉验证、混淆矩阵(行=预测,列=实际)、Acc/P/R/F1、类不平衡
  - L10: 决策树 Gini 不纯度 → 随机森林集成; 线性模型 → 逻辑回归
  - L11: SVM (C 与 gamma 以交叉验证选定)
  - L7: Tufte 数据墨水比 — 去顶/右边框、弱化网格、直接标注数值
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, confusion_matrix)
from sklearn.inspection import permutation_importance
from sklearn.base import clone

# ---------- 0. 路径与全局风格 (Tufte 极简) ----------
BASE = r"d:\bnbu课程\7400数据分析与可视化工作坊"
M1_DIR = os.path.join(BASE, r"C0MM7400_M1_ 数据与预处理\C0MM7400_M1_ 数据与预处理")
OUT = os.path.join(BASE, r"steam-game-analysis\C0MM7400_M4_监督学习建模")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

INK, MUTED, BRAND, ACCENT, GOOD, BAD = "#1a202c", "#4a5568", "#2b6cb0", "#c05621", "#276749", "#c53030"

for f in font_manager.fontManager.ttflist:
    if f.name in ("Microsoft YaHei", "SimHei"):
        plt.rcParams["font.sans-serif"] = [f.name, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#cbd5e0", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#edf2f7", "grid.linewidth": 0.7,
    "font.size": 11, "axes.titlesize": 13.5, "axes.labelsize": 11,
})


def style_ax(ax, xgrid=False, ygrid=True):
    if ygrid:
        ax.grid(axis="y", zorder=0)
    if xgrid:
        ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------- 1. 读取 M1 成果 ----------
df = pd.read_csv(os.path.join(M1_DIR, "steam_games_cleaned_m1_full.csv"))
TARGET = "target_high_rating_90"
ALT_TARGET = "target_high_rating_80"

# ---------- 2. 特征体系: 5 组 33 个"发售前可知"结构特征 ----------
FEATURE_GROUPS = {
    "定价与商业化": ["price", "is_free", "dlc_count", "required_age"],
    "品类结构": ["genre_Indie", "genre_Action", "genre_Casual", "genre_Adventure",
                "genre_Strategy", "genre_Simulation", "genre_RPG", "genre_Early_Access",
                "genre_Free_to_Play", "genre_Sports", "genre_count", "tag_count", "category_count"],
    "平台与语言": ["platform_windows", "platform_mac", "platform_linux", "platform_count",
                "english", "supports_chinese"],
    "功能模式": ["cat_Single_player", "cat_Multi_player", "cat_Co_op", "cat_Steam_Achievements",
             "cat_Steam_Trading_Cards", "cat_In_App_Purchases", "cat_Controller_Support", "achievements"],
    "发行时机": ["release_year", "release_month"],
}
FEATURES = [c for cols in FEATURE_GROUPS.values() for c in cols]
assert all(c in df.columns for c in FEATURES), "特征列缺失"

X, y = df[FEATURES], df[TARGET]
print(f"样本 {X.shape[0]} | 特征 {X.shape[1]} | 正类(>90%) {y.sum()} ({y.mean():.1%})")

# ---------- 3. 分层划分 80/20 (L9: Dataset Separation) ----------
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
print(f"训练 {len(X_tr)} | 测试 {len(X_te)} | 测试集正类占比 {y_te.mean():.1%}")

# ---------- 4. 四个模型: 逻辑回归 / 随机森林 / SVM / KNN ----------
# 4.1 逻辑回归 (L10 线性模型延伸, 标准化 + L2 正则, 5 折 CV 选 C)
lr_pipe = Pipeline([("scaler", StandardScaler()),
                    ("lr", LogisticRegression(max_iter=5000, class_weight="balanced"))])
lr_grid = GridSearchCV(lr_pipe, {"lr__C": [0.05, 0.1, 0.3, 1, 3]},
                       cv=StratifiedKFold(5, shuffle=True, random_state=42),
                       scoring="roc_auc", n_jobs=-1)
lr_grid.fit(X_tr, y_tr)
lr_best = lr_grid.best_estimator_
print("LR 最优 C =", lr_grid.best_params_["lr__C"])

# 4.2 随机森林 (L10 决策树集成; 每棵树按 Gini 不纯度选分裂点)
rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42, class_weight="balanced_subsample", n_jobs=-1),
    {"n_estimators": [400], "max_depth": [10, 14, 18, None],
     "min_samples_leaf": [1, 3, 8]},
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    scoring="roc_auc", n_jobs=-1)
rf_grid.fit(X_tr, y_tr)
rf_best = rf_grid.best_estimator_
print("RF 最优参数 =", rf_grid.best_params_)

# 4.3 SVM·RBF 核 (L11: C 与 gamma 以交叉验证选定)
svm_pipe = Pipeline([("scaler", StandardScaler()),
                     ("svm", SVC(probability=True, class_weight="balanced"))])
svm_grid = GridSearchCV(svm_pipe, {"svm__C": [0.3, 1, 3, 10],
                                   "svm__gamma": ["scale", 0.01, 0.05]},
                        cv=StratifiedKFold(5, shuffle=True, random_state=42),
                        scoring="roc_auc", n_jobs=-1)
svm_grid.fit(X_tr, y_tr)
svm_best = svm_grid.best_estimator_
print("SVM 最优参数 =", svm_grid.best_params_)

# 4.4 KNN (L9 重点讲授: 以交叉验证选最优 K, 标准化后计算距离)
from sklearn.neighbors import KNeighborsClassifier
knn_pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
knn_grid = GridSearchCV(knn_pipe,
                        {"knn__n_neighbors": [5, 11, 21, 31, 51, 101],
                         "knn__weights": ["uniform", "distance"]},
                        cv=StratifiedKFold(5, shuffle=True, random_state=42),
                        scoring="roc_auc", n_jobs=-1)
knn_grid.fit(X_tr, y_tr)
knn_best = knn_grid.best_estimator_
print("KNN 最优参数 =", knn_grid.best_params_)

# 4.5 过拟合证据 (L9/L10: 树越深训练越好、测试变差): 单棵决策树深度曲线
from sklearn.tree import DecisionTreeClassifier
depths = list(range(1, 25))
tr_acc, te_acc = [], []
for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42,
                                class_weight="balanced").fit(X_tr, y_tr)
    tr_acc.append(accuracy_score(y_tr, dt.predict(X_tr)))
    te_acc.append(accuracy_score(y_te, dt.predict(X_te)))
best_d = depths[int(np.argmax(te_acc))]
print(f"单棵决策树: 测试集最优深度 = {best_d}, 该深度训练/测试准确率 = "
      f"{tr_acc[best_d - 1]:.3f} / {te_acc[best_d - 1]:.3f}")

# ---------- 5. 测试集评估 (L9: Acc / Precision / Recall / F1, AUC 为补充) ----------
def evaluate(name, model):
    p = model.predict(X_te)
    prob = model.predict_proba(X_te)[:, 1]
    return {"model": name,
            "accuracy": accuracy_score(y_te, p),
            "precision": precision_score(y_te, p),
            "recall": recall_score(y_te, p),
            "f1": f1_score(y_te, p),
            "roc_auc": roc_auc_score(y_te, prob)}

rows = [evaluate("逻辑回归 Logistic Regression", lr_best),
        evaluate("随机森林 Random Forest", rf_best),
        evaluate("支持向量机 SVM (RBF)", svm_best),
        evaluate("K 近邻 KNN", knn_best)]
perf = pd.DataFrame(rows).round(4)
perf.to_csv(os.path.join(OUT, "m4_model_performance.csv"), index=False, encoding="utf-8-sig")
print(perf.to_string(index=False))

# 基准: 全预测为负类 (L9: Why Accuracy Alone Is Not Enough)
baseline_acc = 1 - y_te.mean()
print(f"全预测负类基准准确率 = {baseline_acc:.4f}")

# ---------- 6. 混淆矩阵 (随机森林; 课件约定: 行=预测, 列=实际) ----------
cm = confusion_matrix(y_te, rf_best.predict(X_te))          # sklearn: 行=实际, 列=预测
cm_course = cm.T                                             # 转为课件方向: 行=预测, 列=实际
cm_df = pd.DataFrame(cm_course,
                     index=["预测:非神作(≤90%)", "预测:神作(>90%)"],
                     columns=["实际:非神作", "实际:神作"])
cm_df.to_csv(os.path.join(OUT, "m4_confusion_matrix.csv"), encoding="utf-8-sig")
print(cm_df.to_string())

# ---------- 7. 特征重要性 (RF 不纯度 MDI + 置换重要性校验) ----------
mdi = pd.Series(rf_best.feature_importances_, index=FEATURES).sort_values(ascending=False)
perm = permutation_importance(rf_best, X_te, y_te, scoring="roc_auc",
                             n_repeats=10, random_state=42, n_jobs=-1)
perm_mean = pd.Series(perm.importances_mean, index=FEATURES)
perm_std = pd.Series(perm.importances_std, index=FEATURES)
gmap = {c: g for g, cols in FEATURE_GROUPS.items() for c in cols}

imp = pd.DataFrame({
    "rf_importance": mdi,
    "perm_auc_drop_mean": perm_mean.round(5),
    "perm_auc_drop_std": perm_std.round(5),
}).sort_values("rf_importance", ascending=False)
imp["feature_group"] = [gmap[c] for c in imp.index]
imp.to_csv(os.path.join(OUT, "m4_feature_importance.csv"), encoding="utf-8-sig")

# ---------- 8. 逻辑回归系数 (优势比 OR) ----------
coefs = pd.Series(lr_best.named_steps["lr"].coef_[0], index=FEATURES)
or_df = pd.DataFrame({"logit_coef": coefs.round(4),
                      "odds_ratio": np.exp(coefs).round(3)})
or_df["odds_ratio"] = or_df["odds_ratio"].apply(lambda v: f"×{v:.2f}")
or_df = or_df.sort_values("logit_coef", ascending=False)
or_df.to_csv(os.path.join(OUT, "m4_logreg_odds_ratios.csv"), encoding="utf-8-sig")

# ---------- 9. 稳健性: 80% 特别好评线 ----------
X2_tr, X2_te, y2_tr, y2_te = train_test_split(X, df[ALT_TARGET], test_size=0.2,
                                               stratify=df[ALT_TARGET], random_state=42)
lr2 = clone(lr_best).fit(X2_tr, y2_tr)
rf2 = clone(rf_best).fit(X2_tr, y2_tr)
svm2 = clone(svm_best).fit(X2_tr, y2_tr)
knn2 = clone(knn_best).fit(X2_tr, y2_tr)
rob = {"逻辑回归 AUC (目标>90%)": roc_auc_score(y_te, lr_best.predict_proba(X_te)[:, 1]),
       "随机森林 AUC (目标>90%)": roc_auc_score(y_te, rf_best.predict_proba(X_te)[:, 1]),
       "SVM AUC (目标>90%)": roc_auc_score(y_te, svm_best.predict_proba(X_te)[:, 1]),
       "KNN AUC (目标>90%)": roc_auc_score(y_te, knn_best.predict_proba(X_te)[:, 1]),
       "逻辑回归 AUC (目标>=80%)": roc_auc_score(y2_te, lr2.predict_proba(X2_te)[:, 1]),
       "随机森林 AUC (目标>=80%)": roc_auc_score(y2_te, rf2.predict_proba(X2_te)[:, 1]),
       "SVM AUC (目标>=80%)": roc_auc_score(y2_te, svm2.predict_proba(X2_te)[:, 1]),
       "KNN AUC (目标>=80%)": roc_auc_score(y2_te, knn2.predict_proba(X2_te)[:, 1])}
with open(os.path.join(OUT, "m4_robustness_check.json"), "w", encoding="utf-8") as f:
    json.dump({k: round(v, 4) for k, v in rob.items()}, f, ensure_ascii=False, indent=2)

# ---------- 10. 图表 (Tufte 极简风, L7 数据墨水比) ----------
CN = {"price": "定价 (USD)", "is_free": "免费模式", "dlc_count": "DLC 数量",
      "required_age": "年龄限制", "achievements": "成就数量",
      "genre_Indie": "独立游戏", "genre_Action": "动作", "genre_Casual": "休闲",
      "genre_Adventure": "冒险", "genre_Strategy": "策略", "genre_Simulation": "模拟",
      "genre_RPG": "RPG", "genre_Early_Access": "抢先体验", "genre_Free_to_Play": "免费游玩",
      "genre_Sports": "体育", "genre_count": "品类数", "tag_count": "标签数",
      "category_count": "功能类别数", "platform_windows": "Windows", "platform_mac": "Mac",
      "platform_linux": "Linux", "platform_count": "跨平台数", "english": "支持英语",
      "supports_chinese": "支持中文", "cat_Single_player": "单人模式", "cat_Multi_player": "多人模式",
      "cat_Co_op": "合作模式", "cat_Steam_Achievements": "Steam 成就",
      "cat_Steam_Trading_Cards": "集换卡牌", "cat_In_App_Purchases": "应用内购",
      "cat_Controller_Support": "手柄支持", "release_year": "发行年份", "release_month": "发行月份"}

# 图 1: 特征重要性 (双面板: 左 MDI Top 12, 右 置换重要性 Top 12)
fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8))
GROUP_COLOR = {"定价与商业化": BRAND, "品类结构": ACCENT, "功能模式": "#718096",
               "平台与语言": MUTED, "发行时机": "#2f855a"}
for ax, series, title, xlabel in [
        (axes[0], mdi.head(12)[::-1],
         "(a) 随机森林不纯度重要性 MDI", "特征重要性 (不纯度减少占比)"),
        (axes[1], perm_mean.sort_values(ascending=False).head(12)[::-1],
         "(b) 置换重要性 (更稳健)", "移除该特征后 AUC 平均下降量")]:
    labels = [CN.get(c, c) for c in series.index]
    colors = [GROUP_COLOR[gmap[c]] for c in series.index]
    ax.barh(labels, series.values, color=colors, height=0.62, zorder=3)
    style_ax(ax, xgrid=True, ygrid=False)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_title(title, fontsize=11.5, loc="left", pad=10)
    vmax = series.values.max()
    for i, v in enumerate(series.values):
        ax.text(v + vmax * 0.012, i, f"{v:.3f}" if vmax < 1 else f"{v:.4f}",
                va="center", fontsize=8.5, color=MUTED)
from matplotlib.patches import Patch
for a in axes:   # 两板同色分组, 图例各放一份, 单独截图也自明
    a.legend(handles=[Patch(fc=GROUP_COLOR[g], label=g) for g in GROUP_COLOR],
             frameon=False, fontsize=8.5, loc="lower right")
fig.suptitle("图1 · 决定「神作」口碑的结构特征 — 两种特征重要性度量 (Top 12)",
             x=0.02, ha="left", fontsize=13.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(FIG, "m4_fig1_feature_importance.png"), dpi=200)
plt.close(fig)

# 图 2: 混淆矩阵 (课件约定: 行=预测, 列=实际; 测试集 1,310 款)
fig, ax = plt.subplots(figsize=(7.2, 5.2))
norm_true = cm / cm.sum(axis=1, keepdims=True)   # 按实际类归一: 对角线即各类召回率
TAG = {(0, 0): "TN", (0, 1): "FN", (1, 0): "FP", (1, 1): "TP"}
for i_pred in range(2):
    for j_true in range(2):
        ok = (i_pred == j_true)
        tone = "#f0fff4" if ok else "#fff5f5"
        ydisp = 1 - i_pred   # 预测:非神作(第一行)显示在顶部
        ax.add_patch(plt.Rectangle((j_true - .5, ydisp - .5), 1, 1,
                                   fc=tone, ec="#e2e8f0", lw=1.5))
        n = cm_course[i_pred, j_true]
        pct = norm_true[j_true, i_pred]
        ax.text(j_true, ydisp + 0.10, f"{n:,} 款", ha="center", va="center",
                fontsize=16, color=INK, fontweight="bold")
        ax.text(j_true, ydisp - 0.22, f"({pct:.1%})", ha="center", va="center",
                fontsize=11, color=MUTED)
        ax.text(j_true - 0.36, ydisp + 0.36, TAG[(i_pred, j_true)],
                fontsize=9, color="#a0aec0", fontweight="bold")
ax.set_xlim(-0.62, 1.62); ax.set_ylim(-0.62, 1.62)
ax.set_xticks([0, 1]); ax.set_xticklabels(["实际: 非神作 (≤90%)", "实际: 神作 (>90%)"], fontsize=11)
ax.set_yticks([1, 0]); ax.set_yticklabels(["预测: 非神作", "预测: 神作"], fontsize=11)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("图2 · 随机森林混淆矩阵（测试集 1,310 款，行=预测，列=实际）", pad=14, loc="left")
fig.tight_layout()
fig.subplots_adjust(bottom=0.13)
fig.text(0.54, 0.015,
         f"注：括号内为按该列（实际类）归一占比；对角线为各类正确识别率（神作召回率 {norm_true[1,1]:.1%}，非神作特异度 {norm_true[0,0]:.1%}）",
         fontsize=8.5, color=MUTED, ha="center")
fig.savefig(os.path.join(FIG, "m4_fig2_confusion_matrix.png"), dpi=200)
plt.close(fig)

# 图 3: ROC 曲线对比 (四模型, 覆盖课件讲授的全部监督算法)
fpr_lr, tpr_lr, _ = roc_curve(y_te, lr_best.predict_proba(X_te)[:, 1])
fpr_rf, tpr_rf, _ = roc_curve(y_te, rf_best.predict_proba(X_te)[:, 1])
fpr_sv, tpr_sv, _ = roc_curve(y_te, svm_best.predict_proba(X_te)[:, 1])
fpr_kn, tpr_kn, _ = roc_curve(y_te, knn_best.predict_proba(X_te)[:, 1])
auc_lr = roc_auc_score(y_te, lr_best.predict_proba(X_te)[:, 1])
auc_rf = roc_auc_score(y_te, rf_best.predict_proba(X_te)[:, 1])
auc_sv = roc_auc_score(y_te, svm_best.predict_proba(X_te)[:, 1])
auc_kn = roc_auc_score(y_te, knn_best.predict_proba(X_te)[:, 1])
fig, ax = plt.subplots(figsize=(6.8, 5.4))
ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color="#a0aec0")
ax.text(0.465, 0.42, "随机猜测 (AUC=0.50)", fontsize=9, color="#a0aec0", rotation=38)
ax.plot(fpr_rf, tpr_rf, color=BRAND, lw=2, label=f"随机森林 (AUC = {auc_rf:.3f})")
ax.plot(fpr_sv, tpr_sv, color="#2f855a", lw=2, label=f"SVM·RBF核 (AUC = {auc_sv:.3f})")
ax.plot(fpr_lr, tpr_lr, color=ACCENT, lw=2, label=f"逻辑回归 (AUC = {auc_lr:.3f})")
ax.plot(fpr_kn, tpr_kn, color="#805ad5", lw=2, ls=(0, (4, 2)), label=f"KNN (AUC = {auc_kn:.3f})")
style_ax(ax, xgrid=True, ygrid=True)
ax.set_xlabel("假正率 FPR"); ax.set_ylabel("真正率 TPR")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.set_title("图3 · ROC 曲线: 四模型对比 (测试集)", pad=14, loc="left")
ax.legend(frameon=False, fontsize=10, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "m4_fig3_roc_curves.png"), dpi=200)
plt.close(fig)

# 图 5: 过拟合证据 (L9/L10): 单棵决策树深度 vs 训练/测试准确率
fig, ax = plt.subplots(figsize=(7.4, 4.8))
ax.plot(depths, tr_acc, color="#c53030", lw=2, marker="o", ms=3.5, label="训练集准确率")
ax.plot(depths, te_acc, color=BRAND, lw=2, marker="o", ms=3.5, label="测试集准确率")
ax.axvline(best_d, color="#718096", lw=1.1, ls="--")
ax.text(best_d + 0.4, min(tr_acc) + 0.02, f"测试最优深度 = {best_d}", fontsize=9.5, color=MUTED)
style_ax(ax, xgrid=True, ygrid=True)
ax.set_xlabel("单棵决策树的最大深度 (模型复杂度)")
ax.set_ylabel("准确率")
ax.set_ylim(0.5, 1.0)
ax.set_title("图5 · 过拟合的证据: 树越深, 训练越好, 测试先升后平 (L9/L10)", pad=14, loc="left")
ax.legend(frameon=False, fontsize=10, loc="center right")
ax.annotate("训练-测试差距 = 过拟合间隙\n(随机森林用限深/集成把它压住)",
            xy=(depths[-1], te_acc[-1]), xytext=(depths[-8], te_acc[-1] - 0.09),
            fontsize=9.5, color=MUTED,
            arrowprops=dict(arrowstyle="->", color="#a0aec0", lw=0.9))
fig.tight_layout()
fig.savefig(os.path.join(FIG, "m4_fig5_overfitting_curve.png"), dpi=200)
plt.close(fig)

# 图 4: 品类优势比 (逻辑回归 OR, 取品类/商业化二值特征)
bin_feats = [c for c in FEATURES if set(df[c].unique()) <= {0, 1} and c.startswith(("genre_", "cat_", "platform_", "is_"))]
or_bin = coefs[bin_feats].sort_values()
show = pd.concat([or_bin.head(7), or_bin.tail(7)])
vals = np.exp(show.values)
fig, ax = plt.subplots(figsize=(8.6, 6.0))
cols = [BAD if v < 1 else GOOD for v in vals]
# 哑铃式: 条形从 1.0 基线延伸至优势比, 避免从 0 起点的误读
ax.barh([CN.get(c, c) for c in show.index], np.abs(vals - 1.0),
        left=np.minimum(vals, 1.0), color=cols, height=0.62, zorder=3)
ax.axvline(1, color="#718096", lw=1.2, ls="--")
style_ax(ax, xgrid=True, ygrid=False)
ax.set_xscale("log")
ax.set_xlim(0.62, 1.55)
ax.set_xticks([0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4])
ax.set_xticklabels(["×0.70", "×0.80", "×0.90", "×1.00", "×1.10", "×1.20", "×1.30", "×1.40"])
ax.set_xlabel("优势比 Odds Ratio (相对 ×1.00 基线, 该结构对神作几率的影响)")
ax.set_title('图4 · 逻辑回归优势比: 哪些结构让「神作」几率上升/下降', pad=14, loc="left")
for i, v in enumerate(vals):
    if v >= 1:
        ax.text(v * 1.025, i, f"×{v:.2f}", va="center", ha="left", fontsize=9.5, color=INK)
    else:
        ax.text(v * 0.975, i, f"×{v:.2f}", va="center", ha="right", fontsize=9.5, color=INK)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "m4_fig4_odds_ratios.png"), dpi=200)
plt.close(fig)

print("\n全部完成 →", OUT)
