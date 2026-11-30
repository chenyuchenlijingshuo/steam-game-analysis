# -*- coding: utf-8 -*-
"""
Steam 游戏价格与口碑分析 · 做图脚本（对应 PPT 中用到的 5 张图）
================================================================
输入 : ../steam_games_cleaned_m1_full.csv（6,548 款 × 85 列，2021–2025 清洗后数据）
       可用命令行参数指定其他路径：python3 m2_price_reputation.py /path/to/data.csv
输出 : figures/fig1_price_vs_playtime.png    价格 vs 平均在线时长（散点 + 分箱中位数）
       figures/fig1b_price_vs_rating.png     价格 vs 好评率（散点 + 分箱中位数）
       figures/fig2_free_vs_paid.png         免费 vs 付费：拥有量 / 时长 / 口碑 / 成功率
       figures/fig3_price_tier_success.png   各价格档位的成功率与"神作率"
       figures/fig6_review_wordcloud.png     好评 / 差评关键词词云

运行 : python3 m2_price_reputation.py
依赖 : pandas  numpy  matplotlib  wordcloud
环境 : macOS 中文渲染使用 PingFang SC；其他系统请在 font.sans-serif 中补充本机中文字体。

风格：Tufte 极简——去多余边框与网格、数值直接标注、单一主色 + 橙色强调。
每张图顶部为结论式标题，底部有一行"看图提示"。
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from wordcloud import WordCloud

# ---------------------------------------------------------------- 路径与配色
BASE = Path(__file__).resolve().parent

# 数据是 M1 的清洗成果，依次尝试：命令行参数 → 小组仓库 data/ → 本地 M1 目录
DATA_CANDIDATES = [
    BASE.parents[1] / "data" / "steam_games_cleaned_m1_full.csv",  # 仓库 notebooks/m2_price_analysis 上两级
    BASE.parent / "steam_games_cleaned_m1_full.csv",               # 本地与 M1 工作目录同级
]
DATA_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else next(
    (p for p in DATA_CANDIDATES if p.exists()), DATA_CANDIDATES[0])
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)

INK = "#1f2933"      # 主文字 / 数据点
MUTED = "#6b7280"    # 次要文字
LIGHT = "#a8b8c8"    # 弱化数据系列（免费）
BRAND = "#1a365d"    # 深蓝（付费 / 主系列）
ACCENT = "#c05621"   # 橙色（趋势线 / 关键结论）
RED = "#9b2c2c"      # 暗红（差评）
GRID = "#e8e9ec"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["PingFang SC", "Hiragino Sans GB", "Microsoft YaHei",
                        "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.size": 10,
    "text.parse_math": False,   # 文本里的 "$" 是美元符号，不当作数学公式解析
})


# ---------------------------------------------------------------- 通用样式函数
def strip_tufte(ax, grid_axis=None):
    """Tufte 化：隐藏上/右边框、极淡参考线、去掉刻度短线。"""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(length=0, labelsize=9.5)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def header(fig, title, subtitle, x=0.08, title_y=0.965, sub_y=0.912):
    """图级中文标题 + 副标题：独立定位，避免与坐标轴标题互相压盖。"""
    fig.text(x, title_y, title, fontsize=15, fontweight="bold", ha="left", va="top")
    fig.text(x, sub_y, subtitle, fontsize=9.5, color=MUTED, ha="left", va="top")


def takeaway(fig, text, x=0.08, y=0.022):
    """图底部一句话"看图提示"，防止读者不知道这张图在说什么。"""
    fig.text(x, y, "看图提示：" + text, fontsize=9.5, color=ACCENT, ha="left", va="bottom")


def save(fig, name):
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  已生成 {name}")


# ---------------------------------------------------------------- 读取数据
if not DATA_PATH.exists():
    sys.exit(f"找不到数据文件：{DATA_PATH}\n"
             "需要 M1 清洗成果 steam_games_cleaned_m1_full.csv（6,548 款 × 85 列）。\n"
             "获取方式：① 运行 M1 的 notebooks/m1_data_preprocessing/m1_data_pipeline.py；\n"
             "          ② 或向 M1 索取后放入小组仓库 data/ 目录；\n"
             "          ③ 或用命令行参数指定：python3 m2_price_reputation.py /path/to/data.csv")

df = pd.read_csv(DATA_PATH)
free = df[df["price_type"] == "Free"]
paid = df[df["price_type"] == "Paid"]
X_MAX = 60                      # 横轴截断：高于 $60 的仅 11 款，不纳入散点图视野
capped = df[df["price"] <= X_MAX]
omitted = len(df) - len(capped)

# 价格分箱（两张散点图共用同一套区间，保证左右可对照）
edges = [-0.01, 0.01, 5, 10, 15, 20, 30, X_MAX]
labels = ["免费", "<5", "5–10", "10–15", "15–20", "20–30", "30+"]
price_bin = pd.cut(df["price"], bins=edges, labels=labels)


# ================================================================ 图 1 / 1b：价格散点图（共用模板）
def price_scatter(y_col, *, log, ylim, ylabel, label_fmt, ref_line, ref_label,
                  legend_label, title, subtitle, note, outfile):
    """价格 vs 任意指标的散点图 + 各价格区间中位数折线。fig1 与 fig1b 仅指标和刻度不同。"""
    binned = (
        df.assign(price_bin=price_bin)
          .groupby("price_bin", observed=True)
          .agg(x=("price", "median"), y=(y_col, "median"))
    )
    rho = df["price"].corr(df[y_col], method="spearman")

    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=220)
    fig.subplots_adjust(left=0.105, right=0.975, top=0.80, bottom=0.20)

    ax.scatter(capped["price"], capped[y_col],
               s=6, color=INK, alpha=0.12, linewidths=0, zorder=2)
    if log:
        ax.set_yscale("log")

    # 分箱中位数折线：趋势一眼可见（fig1 上升 / fig1b 几乎水平）
    ax.plot(binned["x"], binned["y"], color=ACCENT, linewidth=2.4, marker="o",
            markersize=5.5, zorder=4, label=legend_label)

    # 前两个点（免费、<$5）彼此太近、又压在密集点云上，只标注从 5–10 档开始
    for i, (xv, yv) in enumerate(zip(binned["x"], binned["y"])):
        if i < 2:
            continue
        ax.annotate(label_fmt.format(yv), (xv, yv), textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=8.5, color=ACCENT, zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))

    # 参考线：fig1 用 Steam 2 小时退款线；fig1b 用全局中位好评率
    ax.axhline(ref_line, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate(ref_label, (33 if log else 36, ref_line * 1.175 if log else ref_line + 0.4),
                fontsize=9, color=MUTED, style="italic")

    ax.set_xlim(-1.5, X_MAX + 1)
    ax.set_ylim(*ylim)
    ax.set_xlabel("游戏价格（美元）", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    if log:
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _: f"{v:g} 小时" if v < 1000 else f"{v / 1000:g} 千小时"))
    strip_tufte(ax, grid_axis="y")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")

    header(fig, title, subtitle, x=0.105, title_y=0.965, sub_y=0.905)
    takeaway(fig, note.format(rho=rho), x=0.105, y=0.015)
    save(fig, outfile)
    return rho


rho_play = price_scatter(
    "avg_playtime_hours", log=True, ylim=(0.5, 3000),
    ylabel="平均在线时长（小时，对数刻度）", label_fmt="{:.0f} 小时",
    ref_line=2, ref_label="Steam 2 小时退款线",
    legend_label="各价格区间的中位游玩时长",
    title="价格越贵的游戏，玩家反而玩得越久",
    subtitle=f"6,548 款 Steam 游戏（2021–2025）· 每个灰点 = 一款游戏 · 橙线 = 各价格区间的中位时长"
             f" · {omitted} 款高于 $60 未显示",
    note="价格与游玩时长中度正相关（ρ={rho:.2f}）——付费更像沉没成本，让玩家愿意多花时间。",
    outfile="fig1_price_vs_playtime.png",
)

rho_rating = price_scatter(
    "positive_rate_pct", log=False, ylim=(55, 102),
    ylabel="好评率（好评数 / 总评论数，%）", label_fmt="{:.1f}%",
    ref_line=df["positive_rate_pct"].median(),
    ref_label=f"全局中位 {df['positive_rate_pct'].median():.1f}%",
    legend_label="各价格区间的中位好评率",
    title="价格和好评率几乎没有关系",
    subtitle="6,548 款 Steam 游戏 · 每个灰点 = 一款游戏 · 橙线 = 各价格区间的中位好评率",
    note="Spearman ρ(价格, 好评率) = {rho:.2f} · 橙线几乎水平——定价不是口碑的决定因素。",
    outfile="fig1b_price_vs_rating.png",
)


# ================================================================ 图 2：免费 vs 付费
metrics = [
    ("拥有量中位数（份）", free["owners_mid"].median(), paid["owners_mid"].median(), "{:,.0f}"),
    ("游玩时长中位数（小时）", free["avg_playtime_hours"].median(), paid["avg_playtime_hours"].median(), "{:.1f}"),
    ("平均好评率（%）", free["positive_rate_pct"].mean(), paid["positive_rate_pct"].mean(), "{:.1f}"),
    ("成功率（%）", free["is_successful"].mean() * 100, paid["is_successful"].mean() * 100, "{:.1f}"),
]

fig, axes = plt.subplots(1, 4, figsize=(10.4, 4.7), dpi=220)
fig.subplots_adjust(left=0.04, right=0.985, top=0.70, bottom=0.20, wspace=0.3)
for ax, (title, v_free, v_paid, fmt) in zip(axes, metrics):
    bars = ax.bar([0, 1], [v_free, v_paid], width=0.52, color=[LIGHT, BRAND])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["免费\nn=243", "付费\nn=6,305"], fontsize=9)
    ax.set_title(title, fontsize=11, color=INK, pad=10)
    ax.set_ylim(0, max(v_free, v_paid) * 1.34)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for b, v in zip(bars, [v_free, v_paid]):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 5),
                    ha="center", fontsize=10, color=INK, fontweight="bold")
    strip_tufte(ax)

header(fig, "免费换来规模，付费换来口碑",
       "中位数；成功率与好评率取均值 · 成功率 = 拥有量≥10万 且 时长≥2小时 且 好评率≥70%",
       x=0.04, title_y=0.965, sub_y=0.885)
takeaway(fig, "免费游戏的拥有量中位数是付费的 4.3 倍，但好评率低 7.6 个百分点；"
              "付费玩家更愿意跨过 2 小时，也更容易给出好评。", x=0.04, y=0.02)
save(fig, "fig2_free_vs_paid.png")


# ================================================================ 图 3：价格档位 vs 成功 / 神作
tier_order = ["Free ($0)", "Low ($0.01-$9.99)", "Mid ($10.00-$29.99)", "High ($30.00+)"]
tier_label = ["免费\n$0", "$0.01–9.99", "$10–29.99", "$30 以上"]
tier_stat = df.groupby("price_tier").agg(
    n=("appid", "size"),
    success=("is_successful", "mean"),
    god=("target_high_rating_90", "mean"),
).reindex(tier_order)

fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.8), dpi=220)
fig.subplots_adjust(left=0.075, right=0.975, top=0.72, bottom=0.20, wspace=0.22)

for ax, col, title in [(axes[0], "success", "成功率（%）"),
                       (axes[1], "god", "好评率 >90% 的“神作”占比（%）")]:
    vals = tier_stat[col] * 100
    # 只把每个面板里最高的那根柱子染成橙色，避免"橙色 = 高价"的误读
    colors = [ACCENT if v == vals.max() else BRAND for v in vals]
    bars = ax.bar(range(4), vals, width=0.58, color=colors)
    ax.set_xticks(range(4))
    ax.set_xticklabels(tier_label, fontsize=9)
    ax.set_title(title, fontsize=11.5, pad=10)
    ax.set_ylim(0, max(vals) * 1.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for b, v, n in zip(bars, vals, tier_stat["n"]):
        ax.annotate(f"{v:.1f}%\nn={n:,}", (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=9, color=INK)
    strip_tufte(ax)

header(fig, "定价既不是越贵越好，也不是越便宜越好",
       "左：成功率（拥有量≥10万 + 时长≥2小时 + 好评率≥70%）· 右：好评率 >90% 的口碑顶尖游戏占比",
       x=0.075, title_y=0.965, sub_y=0.885)
takeaway(fig, "$30 以上档成功率最高（42.7%）但只有 117 款，是高风险赌注；"
              "$0–9.99 档成功率最低（23.3%），却最容易产出神作（35.1%）。", x=0.075, y=0.02)
save(fig, "fig3_price_tier_success.png")


# ================================================================ 图 6：好评 / 差评词云
# review_keywords 是商店页模板化关键词标签（非玩家自由文本）：
# 分号前是商店标签，分号后才是评价短语，这里只取后者。
POSITIVE_KW = {
    "Fun Gameplay", "Good Value", "Engaging", "Solid Mechanics", "Masterpiece",
    "Addictive Gameplay", "Great Soundtrack", "Highly Recommended", "Polished",
    "High Replayability", "Time Sink", "Worth Every Penny", "Fun With Friends",
    "Casual Fun", "Fair Cosmetics", "Free to Play",
}
NEGATIVE_KW = {
    "Repetitive", "Needs Polish", "Minor Bugs", "Short Campaign", "Dead Servers",
    "Pay to Win", "Microtransactions", "Poor Optimization",
}

pos_counts, neg_counts = {}, {}
for row in df["review_keywords"].dropna().astype(str):
    for p in [x.strip() for x in row.split(";")[1:]]:
        if p in POSITIVE_KW:
            pos_counts[p] = pos_counts.get(p, 0) + 1
        elif p in NEGATIVE_KW:
            neg_counts[p] = neg_counts.get(p, 0) + 1


def make_cloud(counts, color, seed=7):
    # 用平方根压缩极端频次差异，保证长尾词仍可见（仅改变字号，不改变排序）
    freq = {w: np.sqrt(c) for w, c in counts.items()}
    return WordCloud(
        width=1400, height=820, background_color="white", max_words=40,
        prefer_horizontal=1.0, relative_scaling=0.45, margin=8, max_font_size=112,
        color_func=lambda *a, **k: color, random_state=seed,
    ).generate_from_frequencies(freq)


fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.4, 4.7), dpi=220)
fig.subplots_adjust(left=0.02, right=0.98, top=0.70, bottom=0.13, wspace=0.05)
ax_l.imshow(make_cloud(pos_counts, BRAND), interpolation="bilinear")
ax_l.set_title("玩家夸什么", fontsize=13, fontweight="bold", loc="left", pad=10)
ax_r.imshow(make_cloud(neg_counts, RED), interpolation="bilinear")
ax_r.set_title("玩家骂什么", fontsize=13, fontweight="bold", loc="left", pad=10)
for ax in (ax_l, ax_r):
    ax.axis("off")

header(fig, "好评围着“好玩、超值”，差评围着“重复、没打磨”",
       f"来自 review_keywords 评论标签 · 好评标签 {sum(pos_counts.values()):,} 次 / "
       f"差评标签 {sum(neg_counts.values()):,} 次 · 字号按提及次数缩放",
       x=0.025, title_y=0.965, sub_y=0.905)
takeaway(fig, "差评侧最高频的是“重复玩法（Repetitive）”和“打磨不足（Needs Polish）”，"
              "说明玩家对内容量不买账——与 M5 的“氪金圈钱”画像呼应。", x=0.025, y=0.012)
save(fig, "fig6_review_wordcloud.png")


print(f"\n完成：5 张图 → {FIG_DIR}")
print(f"关键系数：ρ(价格, 时长) = {rho_play:.3f}；ρ(价格, 好评率) = {rho_rating:.3f}")
