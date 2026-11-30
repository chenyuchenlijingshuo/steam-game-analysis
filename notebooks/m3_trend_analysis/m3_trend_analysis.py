#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
  Q2-a  品类如何随时代兴衰？   → 图 4：历年品类趋势（数量份额 vs 注意力份额）
  Q2-b  爆款的生命周期长什么样？→ 图 5：在线热度随游戏年资的衰减曲线

口径说明（重要，写报告时要用）：
  * 原始数据是 2021–2025 年的横截面快照，没有逐日 CCU 时间序列。
    因此"生命周期"用**年资剖面（age profile）**近似：
    横轴 = 游戏上线至今的年数（0–4 年），纵轴 = 该年资队列在采集时点的
    中位峰值同时在线人数（peak_ccu）。这是一个队列对比，不是同一批游戏的追踪。
  * 2025 年只有 826 款通过 M1 的 120 条评论门槛（新游评论尚未积累），
    数量份额会偏低，图 4 中 2025 段用虚线表示"样本不完整"。
  * 品类是多标签字段（一款游戏可同属 Action;Adventure;Indie），
    注意力份额按品类求和会超过 100%，只用于比较相对变化。

输出：
  figures/fig4_genre_trend.png
  figures/fig5_lifecycle.png
  tables/fig4_genre_share.csv
  tables/fig5_lifecycle.csv

用法：
  python m3_trend_analysis.py --data ../../data/steam_games_cleaned_m1_full.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402


INK = "#1A1A1A"          # 主文字 / 主线
MUTED = "#8C8C8C"        # 次要文字、注释
GRID = "#E8E8E8"         # 万不得已的参考线
ACCENT = "#B03A2E"       # 强调色（爆款 / 重点）
SECONDARY = "#2C6E9B"    # 对照色（非爆款 / 基准）

CATEGORICAL = [
    "#1A1A1A",  # 黑  —— Indie
    "#B03A2E",  # 红  —— Action
    "#2C6E9B",  # 蓝  —— Adventure
    "#4B8B3B",  # 绿  —— Simulation
    "#C98A1B",  # 赭  —— RPG
    "#6B4C9A",  # 紫  —— Strategy
]

CN_FONT = "Microsoft YaHei"


def setup_style():
    """设置全局 matplotlib 样式。脚本开头调用一次即可。"""
    plt.rcParams.update(
        {
            "font.sans-serif": [CN_FONT, "SimHei", "SimSun", "DejaVu Sans"],
            "font.family": "sans-serif",
            "axes.unicode_minus": False,          # 负号正常显示
            "figure.dpi": 120,
            "savefig.dpi": 300,                   # 报告印刷用 300dpi
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.grid": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "text.color": INK,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 1.9,
            "lines.solid_capstyle": "round",
        }
    )


def tufte_axes(ax, left=True, bottom=True):
    """去掉上/右轴线，可选保留左/下。"""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    if not left:
        ax.tick_params(left=False, labelleft=False)
    if not bottom:
        ax.tick_params(bottom=False, labelbottom=False)
    return ax


def figure_title(fig, title, subtitle=None, x=0.012, y=0.985):
    """Tufte 式左对齐标题 + 灰色副标题。"""
    fig.text(x, y, title, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    if subtitle:
        fig.text(x, y - 0.062, subtitle, ha="left", va="top", fontsize=9.2, color=MUTED)


# =====================================================================
# 数据读取与指标构建
# =====================================================================

# 折线只画 6 个主流品类，避免 20 条线糊成一团
GENRES = ["Indie", "Action", "Adventure", "Simulation", "RPG", "Strategy"]

YEAR_MIN, YEAR_MAX = 2021, 2025
# 2025 年样本不完整，最后一段用虚线
PARTIAL_YEAR = 2025

GROUP_LABEL = {1: "爆款", 0: "非爆款"}
GROUP_COLOR = {"爆款": ACCENT, "非爆款": SECONDARY}


# ------------------------------------------------------------------ 数据
def load_data(path: str | Path) -> pd.DataFrame:
    """只读 M3 需要的列，减少内存占用。"""
    cols = [
        "appid",
        "name",
        "release_year",
        "game_age_years",
        "genres",
        "is_blockbuster",
        "peak_ccu",
        "avg_playtime_hours",
        "owners_mid",
        "positive_rate_pct",
        "total_ratings",
    ]
    df = pd.read_csv(path, usecols=lambda c: c in cols)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"数据缺少字段: {missing}")
    return df


def _explode_genres(df: pd.DataFrame) -> pd.DataFrame:
    """把 'Action;Adventure;Indie' 拆成长表，并只保留主流品类。"""
    g = df[["release_year", "genres", "owners_mid"]].copy()
    g["genres"] = g["genres"].fillna("").astype(str).str.split(";")
    g = g.explode("genres")
    g["genres"] = g["genres"].str.strip()
    return g[g["genres"].isin(GENRES)]


def build_genre_share(df: pd.DataFrame) -> pd.DataFrame:
    """图 4 数据：每年每个品类的「数量份额」与「注意力份额」。

    数量份额 = 该品类游戏数 / 当年游戏总数
    注意力份额 = 该品类拥有量中值之和 / 当年拥有量中值总和
    """
    year_total = df.groupby("release_year").size().rename("year_games")
    year_owners = df.groupby("release_year")["owners_mid"].sum().rename("year_owners")

    g = _explode_genres(df)
    cnt = g.groupby(["release_year", "genres"]).size().rename("games")
    own = g.groupby(["release_year", "genres"])["owners_mid"].sum().rename("owners")

    out = pd.concat([cnt, own], axis=1)
    out["count_share_pct"] = out["games"] / out.index.get_level_values(0).map(year_total) * 100
    out["attention_share_pct"] = out["owners"] / out.index.get_level_values(0).map(year_owners) * 100
    out.index.names = ["release_year", "genre"]
    return out.round(3)


def build_lifecycle(df: pd.DataFrame) -> pd.DataFrame:
    """图 5 数据：按游戏年资 × 是否爆款，统计中位峰值同时在线。"""
    rows = []
    for age, sub in df.groupby("game_age_years"):
        for flag in (1, 0):
            s = sub[sub["is_blockbuster"] == flag]
            if s.empty:
                continue
            rows.append(
                {
                    "game_age_years": int(age),
                    "group": GROUP_LABEL[flag],
                    "n": len(s),
                    "median_peak_ccu": float(s["peak_ccu"].median()),
                    "median_playtime_hours": float(s["avg_playtime_hours"].median()),
                    "median_positive_rate_pct": float(s["positive_rate_pct"].median()),
                }
            )
    out = pd.DataFrame(rows).set_index(["game_age_years", "group"]).sort_index()
    # 留存指数：以各组 age=0 为 100%
    base = out.xs(0, level="game_age_years")["median_peak_ccu"]
    out["retention_pct"] = out["median_peak_ccu"] / out.index.get_level_values(1).map(base) * 100
    return out.round(2)


# ------------------------------------------------------------------ 绘图工具
def _spread_labels(ys, gap):
    """线端标签防重叠：按 y 排序后把过近的往上推。"""
    ys = np.asarray(ys, dtype=float)
    order = np.argsort(ys)
    out = ys.copy()
    for i in range(1, len(order)):
        prev, cur = order[i - 1], order[i]
        if out[cur] - out[prev] < gap:
            out[cur] = out[prev] + gap
    return out


def _year_series(ax, years, values, color, lw=1.9):
    """2021–2024 画实线，2024→2025 画虚线（样本不完整）。"""
    years = np.asarray(years, dtype=float)
    values = np.asarray(values, dtype=float)
    ax.plot(years[:-1], values[:-1], color=color, lw=lw, zorder=3)
    ax.plot(years[-2:], values[-2:], color=color, lw=lw, ls=(0, (4, 2)), zorder=3)


def _source_note(fig, text, y=0.012):
    fig.text(0.012, y, text, ha="left", va="bottom", fontsize=7.4, color=MUTED)


def _place_end_labels(ax, pairs, x_point, x_text, gap):
    """线端直接标注：按 y 排序防重叠，用细引导线连回数据点。

    pairs: [(label, y_value, color), ...]
    """
    pairs = sorted(pairs, key=lambda p: p[1])
    ys = [p[1] for p in pairs]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < gap:
            ys[i] = ys[i - 1] + gap
    for (label, y0, color), y in zip(pairs, ys):
        ax.annotate(
            label,
            xy=(x_point, y0),
            xytext=(x_text, y),
            color=color,
            fontsize=8.8,
            va="center",
            ha="left",
            annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.6, shrinkA=1, shrinkB=2),
        )


# ------------------------------------------------------------------ 图 4
def plot_fig4(share: pd.DataFrame, out_path: Path):
    """历年品类趋势：左=数量份额，右=注意力份额。"""
    setup_style()
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.6, 4.5))

    years = list(range(YEAR_MIN, YEAR_MAX + 1))
    labels_l, labels_r = [], []
    for i, genre in enumerate(GENRES):
        color = CATEGORICAL[i % len(CATEGORICAL)]
        for ax, col in ((ax_l, "count_share_pct"), (ax_r, "attention_share_pct")):
            vals = [share.loc[(y, genre), col] if (y, genre) in share.index else np.nan
                    for y in years]
            _year_series(ax, years, vals, color)
        labels_l.append((genre, share.loc[(years[-1], genre), "count_share_pct"], color))
        labels_r.append((genre, share.loc[(years[-1], genre), "attention_share_pct"], color))

    # 线端直接标注（2025 之后留一列，引导线回指数据点）
    _place_end_labels(ax_l, labels_l, x_point=years[-1] + 0.03, x_text=years[-1] + 0.13, gap=3.4)
    _place_end_labels(ax_r, labels_r, x_point=years[-1] + 0.03, x_text=years[-1] + 0.13, gap=3.4)

    for ax in (ax_l, ax_r):
        tufte_axes(ax, left=True, bottom=True)
        ax.set_xlim(YEAR_MIN - 0.1, YEAR_MAX + 1.05)
        ax.set_xticks(years)
        ax.set_xticklabels([str(y) for y in years])
        ax.set_xlabel("上线年份", color=MUTED, labelpad=8)

    ax_l.set_ylim(0, 78)
    ax_l.set_yticks([0, 20, 40, 60])
    ax_l.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_l.set_title("新游数量份额", loc="left", fontsize=10.5, color=INK, pad=10)

    ax_r.set_ylim(0, 90)
    ax_r.set_yticks([0, 20, 40, 60, 80])
    ax_r.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_r.set_title("玩家注意力份额（按拥有量）", loc="left", fontsize=10.5, color=INK, pad=10)

    figure_title(
        fig,
        "图 4 · 五年品类结构：数量格局稳固，注意力向 Action 集中",
        "多标签品类，份额可加总超过 100%；2025 年新游评论尚未积累，末段虚线仅供参考",
    )
    fig.subplots_adjust(left=0.065, right=0.945, top=0.80, bottom=0.14, wspace=0.22)
    _source_note(
        fig,
        "数据：Steam 2021–2025 年 6,548 款活跃游戏（评论数 ≥ 120、平均时长 > 0），M1 清洗版",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ 图 5
def plot_fig5(life: pd.DataFrame, out_path: Path):
    """爆款生命周期：左=绝对热度（对数），右=留存指数。"""
    setup_style()
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.4, 4.5))

    ages = sorted(life.index.get_level_values(0).unique())
    for color, label in ((GROUP_COLOR["爆款"], "爆款"), (GROUP_COLOR["非爆款"], "非爆款")):
        abs_v = [life.loc[(a, label), "median_peak_ccu"] for a in ages]
        rel_v = [life.loc[(a, label), "retention_pct"] for a in ages]

        ax_l.plot(ages, abs_v, color=color, lw=2.0, marker="o", ms=4.5,
                  mfc="white", mew=1.4, zorder=3, label=label)
        ax_r.plot(ages, rel_v, color=color, lw=2.0, marker="o", ms=4.5,
                  mfc="white", mew=1.4, zorder=3, label=label)

        ax_l.text(ages[-1] + 0.12, abs_v[-1], label, color=color, fontsize=9.5,
                  va="center", ha="left")
        ax_r.text(ages[-1] + 0.12, rel_v[-1], label, color=color, fontsize=9.5,
                  va="center", ha="left")

    # 左图：对数轴，直接标注起点/两年后的数值
    ax_l.set_yscale("log")
    ax_l.set_yticks([2, 5, 10, 50, 100, 500, 1000, 2000])
    ax_l.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_l.yaxis.set_minor_formatter(NullFormatter())
    ax_l.set_ylim(1.5, 2600)
    ax_l.set_title("中位峰值同时在线（对数轴）", loc="left", fontsize=10.5, pad=10)
    ax_l.annotate(
        "1,307", xy=(0, 1307), xytext=(0.28, 1750), fontsize=8.5, color=ACCENT,
        arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.7),
    )
    ax_l.annotate(
        "17", xy=(0, 17), xytext=(0.28, 24), fontsize=8.5, color=SECONDARY,
        arrowprops=dict(arrowstyle="-", color=SECONDARY, lw=0.7),
    )

    # 右图：留存指数，50% 参考线
    ax_r.axhline(50, color=MUTED, lw=0.8, ls=(0, (2, 3)), zorder=1)
    ax_r.text(4.05, 51.5, "半衰线 50%", fontsize=8, color=MUTED, ha="right", va="bottom")
    ax_r.set_ylim(0, 112)
    ax_r.set_yticks([0, 25, 50, 75, 100])
    ax_r.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_r.set_title("热度留存指数（上线当年 = 100%）", loc="left", fontsize=10.5, pad=10)

    for ax in (ax_l, ax_r):
        tufte_axes(ax)
        ax.set_xlim(-0.25, 4.85)
        ax.set_xticks(ages)
        ax.set_xticklabels([f"{a} 年" for a in ages])
        ax.set_xlabel("游戏上线年资", color=MUTED, labelpad=8)

    figure_title(
        fig,
        "图 5 · 爆款的生命周期：两年内流失约三分之二的在线热度",
        "年资剖面（不同年份队列的截面快照），非同一批游戏的追踪；n = 各年资爆款 52–150 款",
    )
    fig.subplots_adjust(left=0.075, right=0.945, top=0.80, bottom=0.14, wspace=0.24)
    _source_note(fig, "数据：Steam 2021–2025 年 6,548 款活跃游戏；爆款定义：拥有量 ≥ 50 万 & 评论 ≥ 2,000 & 平均时长 ≥ 300 分钟")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ 入口
def run(data_path: str | Path, outdir: str | Path = "."):
    outdir = Path(outdir)
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    share = build_genre_share(df)
    life = build_lifecycle(df)

    share.to_csv(outdir / "tables" / "fig4_genre_share.csv", encoding="utf-8-sig")
    life.to_csv(outdir / "tables" / "fig5_lifecycle.csv", encoding="utf-8-sig")

    plot_fig4(share, outdir / "figures" / "fig4_genre_trend.png")
    plot_fig5(life, outdir / "figures" / "fig5_lifecycle.png")
    return share, life


def main(argv=None):
    ap = argparse.ArgumentParser(description="M3 品类趋势与生命周期分析")
    ap.add_argument("--data", default="../../data/steam_games_cleaned_m1_full.csv",
                    help="M1 清洗后的主数据 CSV")
    ap.add_argument("--outdir", default=".", help="输出目录（默认脚本所在目录）")
    args = ap.parse_args(argv)
    run(args.data, args.outdir)
    print(f"完成：图表已写入 {Path(args.outdir).resolve() / 'figures'}")


if __name__ == "__main__":
    main()
