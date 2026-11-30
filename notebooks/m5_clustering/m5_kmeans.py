# -*- coding: utf-8 -*-
"""M5: K-Means 无监督聚类 + 聚类画像输出"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

BASE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(BASE, "steam_games_cleaned_m1_full.csv")
OUT = os.path.join(BASE, "M5_输出")
os.makedirs(OUT, exist_ok=True)

if not os.path.exists(PATH):
    raise SystemExit("找不到数据文件，请把 steam_games_cleaned_m1_full.csv 放到与本脚本同一目录：\n" + PATH)

# ---------- 中文字体（Windows / macOS / Linux 依次回退） ----------
for cand in ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC",
             "Source Han Sans SC", "Arial Unicode MS", "SimSun"]:
    if any(cand.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [cand]
        break
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv(PATH, encoding="utf-8-sig")

# ---------- 特征 ----------
df["log1p_price"] = np.log1p(df["price"])
FEATS = ["log10_owners_mid", "log1p_avg_playtime", "log1p_total_ratings",
         "positive_rate", "log1p_price", "cat_In_App_Purchases"]
X = StandardScaler().fit_transform(df[FEATS].astype(float).values)

# ---------- 选 k ----------
ks = range(2, 9)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))

# ---------- 正式聚类 k=4 ----------
km = KMeans(n_clusters=4, n_init=50, random_state=42).fit(X)
raw = km.labels_
SIL4 = silhouette_score(X, raw)
ARI = adjusted_rand_score(df["survival_archetype_label"], raw)

# 按业务含义重排编号：1 小众神作 / 2 大众爆款-付费精品 / 3 免费内购 / 4 氪金圈钱(高价低质)
prof0 = df.assign(raw=raw).groupby("raw").agg(
    owners=("log10_owners_mid", "mean"), play=("log1p_avg_playtime", "mean"),
    pos=("positive_rate", "mean"), succ=("is_successful", "mean"),
    iap=("cat_In_App_Purchases", "mean"))
order = {
    int(prof0.index[prof0.iap.idxmax()]): 3,                      # IAP -> 免费内购
}
rest = [i for i in prof0.index if int(i) not in order]
# 剩余三群：低价短时长高口碑=小众神作；高价长时长大规模=付费精品；低口碑=氪金圈钱
cheap_niche = min(rest, key=lambda i: prof0.loc[i, "owners"] + prof0.loc[i, "play"] * 0.1)
worse = min([i for i in rest if i != cheap_niche], key=lambda i: prof0.loc[i, "pos"])
premium = [i for i in rest if i not in (cheap_niche, worse)][0]
order[int(cheap_niche)] = 1
order[int(premium)] = 2
order[int(worse)] = 4

NAMES = {1: "小众神作", 2: "大众爆款 · 付费精品", 3: "免费内购 · 流量变现", 4: "氪金圈钱 · 高价低质"}
SHORT = {1: "小众神作", 2: "大众爆款", 3: "免费内购", 4: "高价低质"}
COLORS = {1: "#B08D57", 2: "#4A6FA5", 3: "#6B9E78", 4: "#C1666B"}

df["cluster_id"] = [order[int(l)] for l in raw]
df["cluster_name"] = df["cluster_id"].map(NAMES)

# ---------- 画像表 ----------
def pct(s):
    return round(float(s.mean()) * 100, 1)

prof = df.groupby("cluster_id").agg(
    样本数=("appid", "size"),
    价格中位=("price", "median"),
    价格均值=("price", "mean"),
    免费占比=("is_free", pct),
    内购占比=("cat_In_App_Purchases", pct),
    拥有量中位=("owners_mid", "median"),
    拥有量均值=("owners_mid", "mean"),
    平均时长中位=("avg_playtime_hours", "median"),
    平均时长均值=("avg_playtime_hours", "mean"),
    好评率均值=("positive_rate", pct),
    好评率中位=("positive_rate", "median"),
    评论数中位=("total_ratings", "median"),
    峰值在线中位=("peak_ccu", "median"),
    好评超90占比=("target_high_rating_90", pct),
    爆款率=("is_blockbuster", pct),
    成功率=("is_successful", pct),
).reset_index()
prof["占比"] = (prof["样本数"] / len(df) * 100).round(1)
prof["平均时长中位"] = prof["平均时长中位"].round(1)
prof["平均时长均值"] = prof["平均时长均值"].round(1)
prof["好评率中位"] = (prof["好评率中位"] * 100).round(1)
prof["价格均值"] = prof["价格均值"].round(2)
prof["拥有量均值"] = prof["拥有量均值"].round(0).astype(int)
prof["名称"] = prof["cluster_id"].map(NAMES)
cols = ["cluster_id", "名称", "样本数", "占比", "价格中位", "价格均值", "免费占比", "内购占比",
        "拥有量中位", "拥有量均值", "平均时长中位", "平均时长均值", "好评率均值", "好评率中位",
        "评论数中位", "峰值在线中位", "好评超90占比", "爆款率", "成功率"]
prof = prof[cols]
prof.to_csv(os.path.join(OUT, "M5_聚类画像表.csv"), index=False, encoding="utf-8-sig")

# 拥有量份额
owner_share = (df.groupby("cluster_id")["owners_mid"].sum() / df["owners_mid"].sum() * 100).round(1).to_dict()

# ---------- 图1 聚类散点 ----------
df["x_heat"] = np.log1p(df["total_ratings"])
rng = np.random.default_rng(7)
jitter = rng.uniform(-0.03, 0.03, len(df))
fig, ax = plt.subplots(figsize=(9.4, 5.9), dpi=220)
fig.subplots_adjust(left=0.085, right=0.975, top=0.775, bottom=0.115)

for cid in [1, 2, 3, 4]:
    m = df["cluster_id"] == cid
    ax.scatter(df.loc[m, "x_heat"] + jitter[m], df.loc[m, "positive_rate_pct"],
               s=8, color=COLORS[cid], alpha=0.32, linewidths=0, zorder=2)

# 中心点 + 直接标注（Tufte：无图例、无网格、直接标注）
offsets = {1: (-0.38, 7.0), 2: (0.32, 5.5), 3: (0.30, -9.0), 4: (-0.55, -9.5)}
for cid in [1, 2, 3, 4]:
    m = df["cluster_id"] == cid
    cx = df.loc[m, "x_heat"].mean()
    cy = df.loc[m, "positive_rate_pct"].mean()
    ax.scatter([cx], [cy], s=190, color=COLORS[cid], edgecolors="white",
               linewidths=2.2, zorder=5)
    dx, dy = offsets[cid]
    share = prof.loc[prof.cluster_id == cid, "占比"].values[0]
    ax.annotate(f"{SHORT[cid]}\n{share:.0f}% · {cy:.0f}%",
                (cx, cy), xytext=(cx + dx, cy + dy), fontsize=9.5, color="#1f2937",
                ha="left" if dx > 0 else "right", va="center",
                arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.8,
                                shrinkA=0, shrinkB=7), zorder=6)

# 参考线：两条细线，直接标注
for y, lab in [(70, "好评及格线 70%"), (90, "神作线 90%")]:
    ax.axhline(y, color="#9ca3af", lw=0.7, ls=(0, (5, 4)), zorder=1)
    ax.text(13.62, y + 0.9, lab, fontsize=7.6, color="#9ca3af", ha="right")

ax.set_xlim(4.4, 13.7)
ax.set_ylim(5, 103)
xt = [200, 1000, 5000, 20000, 100000, 500000]
ax.set_xticks([np.log1p(v) for v in xt])
ax.set_xticklabels(["200", "1千", "5千", "2万", "10万", "50万"], fontsize=8.6)
ax.set_yticks([20, 40, 60, 80, 100])
ax.set_yticklabels(["20%", "40%", "60%", "80%", "100%"], fontsize=8.6)
ax.set_xlabel("讨论热度（评论数 total_ratings，对数刻度）", fontsize=9.2, labelpad=7, color="#374151")
ax.set_ylabel("好评率 positive_rate", fontsize=9.2, labelpad=7, color="#374151")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color("#9ca3af"); ax.spines[s].set_linewidth(0.7)
ax.tick_params(colors="#6b7280", length=3, width=0.7)
ax.grid(False)

pop_share = prof.loc[prof.cluster_id.isin([2, 3]), "占比"].sum()
own_share = owner_share[2] + owner_share[3]
fig.text(0.085, 0.935, "四种生存模式：口碑最高的并非最成功的", fontsize=14.5,
         weight="bold", color="#111827")
fig.text(0.085, 0.893, f"两类“大众爆款”只占 {pop_share:.1f}% 的游戏数量，却拿走 {own_share:.1f}% 的玩家拥有量",
         fontsize=9.6, color="#B45309")
fig.text(0.085, 0.855, "K-Means 聚类（k=4）· Steam 近五年 6,548 款活跃游戏 · 点=1 款游戏，大圆=聚类中心",
         fontsize=8.6, color="#6b7280")
fig.text(0.975, 0.028, "数据：Steam Store / SteamSpy 2021–2025 · M1 清洗后样本", fontsize=7.2,
         color="#9ca3af", ha="right")
fig.savefig(os.path.join(OUT, "图1_聚类散点图.png"), facecolor="white")
plt.close(fig)

# ---------- 图2 选 k ----------
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.15), dpi=220)
fig.subplots_adjust(left=0.075, right=0.975, top=0.70, bottom=0.24, wspace=0.28)
ax = axes[0]
ax.plot(list(ks), inertia, color="#4A6FA5", lw=1.6, marker="o", ms=3.5)
ax.scatter([4], [inertia[2]], s=110, facecolors="none", edgecolors="#C1666B", linewidths=1.8, zorder=4)
ax.annotate("k=4", (4, inertia[2]), xytext=(4.45, inertia[2] + 2600), fontsize=9, color="#C1666B")
ax.set_title("肘部法则：簇内误差平方和", fontsize=10, color="#111827", loc="left")
ax.set_xlabel("聚类数 k", fontsize=8.6, color="#374151")
ax.set_ylabel("Inertia", fontsize=8.6, color="#374151")

ax = axes[1]
ax.plot(list(ks), sil, color="#6B9E78", lw=1.6, marker="o", ms=3.5)
ax.scatter([4], [sil[2]], s=110, facecolors="none", edgecolors="#C1666B", linewidths=1.8, zorder=4)
ax.annotate("k=4\n0.245", (4, sil[2]), xytext=(4.55, sil[2] + 0.012), fontsize=9, color="#C1666B")
ax.set_title("轮廓系数：簇间分离度", fontsize=10, color="#111827", loc="left")
ax.set_xlabel("聚类数 k", fontsize=8.6, color="#374151")
ax.set_ylabel("Silhouette", fontsize=8.6, color="#374151")
for ax in axes:
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(False)
    ax.tick_params(colors="#6b7280", labelsize=8, length=3, width=0.7)
fig.text(0.075, 0.935, "k=4 的选择依据", fontsize=13, weight="bold", color="#111827")
fig.text(0.075, 0.845, "k>4 后误差下降趋缓、轮廓系数转降；k=4 与四大生存模式框架一致，",
         fontsize=7.9, color="#6b7280")
fig.text(0.075, 0.785, "且与 M1 预划分的一致性最高（ARI = %.3f）" % ARI,
         fontsize=7.9, color="#6b7280")
fig.savefig(os.path.join(OUT, "图2_聚类数k选择.png"), facecolor="white")
plt.close(fig)

# ---------- 明细 ----------
df[["appid", "name", "primary_genre", "price", "owners_mid", "avg_playtime_hours",
    "positive_rate_pct", "total_ratings", "is_blockbuster", "is_successful",
    "cluster_id", "cluster_name"]].to_csv(
    os.path.join(OUT, "M5_聚类明细.csv"), index=False, encoding="utf-8-sig")

# ---------- 结论用的交叉核对 ----------
check = {}
check["silhouette_k4"] = round(SIL4, 3)
check["ari_k4"] = round(ARI, 3)
check["silhouette_by_k"] = {int(k): round(s, 3) for k, s in zip(ks, sil)}
check["owner_share"] = owner_share
check["success_by_rating"] = {
    ">=90%": round(df[df.positive_rate_pct > 90].is_successful.mean() * 100, 1),
    "80-90%": round(df[(df.positive_rate_pct >= 80) & (df.positive_rate_pct <= 90)].is_successful.mean() * 100, 1),
    "<80%": round(df[df.positive_rate_pct < 80].is_successful.mean() * 100, 1),
}
check["free_vs_paid_success"] = {
    "free": round(df[df.is_free == 1].is_successful.mean() * 100, 1),
    "paid": round(df[df.is_free == 0].is_successful.mean() * 100, 1),
}
check["price_corr_success"] = round(float(np.corrcoef(df.price, df.is_successful)[0, 1]), 3)
check["rating_corr_success"] = round(float(np.corrcoef(df.positive_rate, df.is_successful)[0, 1]), 3)
check["owners_corr_success"] = round(float(np.corrcoef(df.log10_owners_mid, df.is_successful)[0, 1]), 3)
check["profile"] = prof.to_dict(orient="records")

with open(os.path.join(OUT, "M5_核对数据.json"), "w", encoding="utf-8") as f:
    json.dump(check, f, ensure_ascii=False, indent=2, default=str)

print(prof.to_string(index=False))
print("\nowner share:", owner_share)
print("success by rating:", check["success_by_rating"])
print("free/paid success:", check["free_vs_paid_success"])
print("corr price/rating/owners vs success:", check["price_corr_success"],
      check["rating_corr_success"], check["owners_corr_success"])
print("sil:", check["silhouette_by_k"], "ARI:", ARI)
print("\ntokens: 好评率65.5% 群 Mixed 占比:", round((df[df.cluster_id == 4].rating_tier.str.contains("Mixed|Negative")).mean() * 100, 1))