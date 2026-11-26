# -*- coding: utf-8 -*-
"""
C0MM7400 - M1 数据工程师产出图表绘制脚本（基于近五年 2021-2025 共 6,548 条活跃游戏样本 & 好评/成功/爆款界限）
产出：
1. 数据概况图 (Fig1_M1_Data_Overview_CN.png & Fig1_M1_Data_Overview_EN.png)
2. 评价分布图 (Fig2_M1_Rating_Distribution_CN.png & Fig2_M1_Rating_Distribution_EN.png)
3. 字段数据字典 (m1_feature_dictionary.csv)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = r"C:\Users\HP\Desktop\论文学习2\C0MM7400_M1_数据工程师交付包"
CLEAN_CSV_PATH = os.path.join(OUT_DIR, "steam_games_cleaned_m1_full.csv")
DICT_CSV_PATH = os.path.join(OUT_DIR, "m1_feature_dictionary.csv")


def style_tufte_ax(ax):
    """应用 Tufte 极简坐标轴样式：移除顶部和右侧边框，弱化左/底轴线，去除杂乱背景网格"""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#4A5568')
    ax.spines['bottom'].set_color('#4A5568')
    ax.spines['left'].set_linewidth(0.9)
    ax.spines['bottom'].set_linewidth(0.9)
    ax.tick_params(colors='#2D3748', labelsize=10)
    ax.grid(False)


def generate_charts(df):
    total_n = len(df)

    # 准备图 1 数据：Top 10 品类 (One-Hot 统计) + 价格分层分布
    genre_cols = {
        'genre_Indie': ('独立游戏 (Indie)', 'Indie'),
        'genre_Action': ('动作 (Action)', 'Action'),
        'genre_Adventure': ('冒险 (Adventure)', 'Adventure'),
        'genre_Casual': ('休闲 (Casual)', 'Casual'),
        'genre_Strategy': ('策略 (Strategy)', 'Strategy'),
        'genre_RPG': ('角色扮演 (RPG)', 'RPG'),
        'genre_Simulation': ('模拟 (Simulation)', 'Simulation'),
        'genre_Free_to_Play': ('免费游玩 (Free to Play)', 'Free to Play'),
        'genre_Early_Access': ('抢先体验 (Early Access)', 'Early Access'),
        'genre_Sports': ('体育 (Sports)', 'Sports'),
    }

    genre_counts = []
    for col, (cn_label, en_label) in genre_cols.items():
        cnt = int(df[col].sum())
        pct = cnt / total_n * 100.0
        genre_counts.append((cn_label, en_label, cnt, pct))
    genre_counts.sort(key=lambda x: x[2], reverse=False)

    price_order = ["Free ($0)", "Low ($0.01-$9.99)", "Mid ($10.00-$29.99)", "High ($30.00+)"]
    price_cn_labels = ["免费\n(US$0)", "低价区间\n(US$0.01–9.99)", "中价区间\n(US$10–29.99)", "高价区间\n(US$30.00+)"]
    price_en_labels = ["Free\n(US$0)", "Low Tier\n(US$0.01–9.99)", "Mid Tier\n(US$10–29.99)", "High Tier\n(US$30.00+)"]
    price_counts = [int((df['price_tier'] == p).sum()) for p in price_order]
    price_pcts = [c / total_n * 100.0 for c in price_counts]

    succ_cnt = int(df['is_successful'].sum())
    succ_pct = succ_cnt / total_n * 100.0
    hit_cnt = int(df['is_blockbuster'].sum())
    hit_pct = hit_cnt / total_n * 100.0
    pos90_cnt = int(df['target_high_rating_90'].sum())
    pos90_pct = pos90_cnt / total_n * 100.0
    pos80_pct = df['target_high_rating_80'].mean() * 100.0

    # ==========================================================
    # 图 1：数据概况图 (Data Overview Chart) - 中文版 & 英文版
    # ==========================================================
    for lang in ['CN', 'EN']:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.7), dpi=300, gridspec_kw={'width_ratios': [1.22, 1.05]})
        fig.patch.set_facecolor('white')

        # 左子图：Top 10 品类编码分布
        labels_g = [x[0] if lang == 'CN' else x[1] for x in genre_counts]
        counts_g = [x[2] for x in genre_counts]
        pcts_g = [x[3] for x in genre_counts]
        colors_g = ['#CBD5E0' if i < 6 else '#3182CE' if i < 9 else '#1A365D' for i in range(len(genre_counts))]

        bars1 = ax1.barh(labels_g, counts_g, color=colors_g, height=0.66, edgecolor='none')
        style_tufte_ax(ax1)
        ax1.set_xlim(0, max(counts_g) * 1.26)
        for bar, cnt, pct in zip(bars1, counts_g, pcts_g):
            ax1.text(
                bar.get_width() + 70,
                bar.get_y() + bar.get_height() / 2,
                f"{cnt:,} ({pct:.1f}%)",
                va='center', ha='left', fontsize=9.5, color='#1A202C',
                fontweight='bold' if pct > 30 else 'normal'
            )

        if lang == 'CN':
            ax1.set_title("A. 近五年 Top 10 游戏品类覆盖分布（One-Hot 编码，可跨品类）", fontsize=12.5, fontweight='bold', color='#1A202C', loc='left', pad=12)
            ax1.set_xlabel("近五年活跃游戏作品数量（款）", fontsize=10.5, color='#2D3748')
        else:
            ax1.set_title("A. Top 10 Game Genres Coverage (2021–2025, One-Hot Encoded)", fontsize=12.5, fontweight='bold', color='#1A202C', loc='left', pad=12)
            ax1.set_xlabel("Number of Active Games (2021–2025)", fontsize=10.5, color='#2D3748')

        # 右子图：价格区间结构与 M1 清洗/界限划分摘要卡片
        p_labels = price_cn_labels if lang == 'CN' else price_en_labels
        p_colors = ['#48BB78', '#2B6CB0', '#4A5568', '#E53E3E']
        bars2 = ax2.bar(p_labels, price_counts, color=p_colors, width=0.50, edgecolor='none')
        style_tufte_ax(ax2)
        ax2.set_ylim(0, max(price_counts) * 1.85)

        for bar, cnt, pct in zip(bars2, price_counts, price_pcts):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 70,
                f"{cnt:,}\n({pct:.1f}%)",
                ha='center', va='bottom', fontsize=9.5, color='#1A202C', fontweight='bold'
            )

        if lang == 'CN':
            ax2.set_title("B. 近五年游戏定价策略分层与【好评/成功/爆款】界限概况", fontsize=12.5, fontweight='bold', color='#1A202C', loc='left', pad=12)
            ax2.set_ylabel("近五年活跃游戏作品数量（款）", fontsize=10.5, color='#2D3748')
            card_text = (
                "【M1 近五年数据清洗与三大核心界限 (2021–2025, N = 6,548)】\n"
                "• 样本筛选：2021–2025 上线 & 在线时长 >0 & 评论 ≥120 条 → 6,548 款活跃游戏\n"
                f"• 好评界限 (M4目标)：好评率 >90% (神作线 {pos90_cnt:,}款/{pos90_pct:.1f}%) | ≥80% (特别好评 {pos80_pct:.1f}%)\n"
                f"• 成功界限 (M2分析)：拥有量≥10万 + 时长≥120m(过退款线) + 好评≥70% ({succ_cnt:,}款/{succ_pct:.1f}%)\n"
                f"• 爆款界限 (M3/M5)：拥有量≥50万 + 评论≥2,000 + 时长≥300m ({hit_cnt:,}款/{hit_pct:.1f}%)\n"
                "• 特征工程：基础元数据 + 峰值在线(peak_ccu)/中文支持 + 编码共 85 列"
            )
        else:
            ax2.set_title("B. Pricing Tiers & [Positive / Success / Blockbuster] Thresholds", fontsize=12.5, fontweight='bold', color='#1A202C', loc='left', pad=12)
            ax2.set_ylabel("Number of Active Games (2021–2025)", fontsize=10.5, color='#2D3748')
            card_text = (
                "[M1 Recent 5-Year Filter & Three Core Thresholds (2021–2025, N = 6,548)]\n"
                "• Quality Filter: Released 2021–2025, Playtime > 0 & Reviews ≥ 120 → 6,548 games\n"
                f"• Positive Threshold (M4): Rate >90% ({pos90_cnt:,} / {pos90_pct:.1f}%) | ≥80% ({pos80_pct:.1f}%)\n"
                f"• Success Threshold (M2): Owners≥100k & Playtime≥120m & Rate≥70% ({succ_cnt:,} / {succ_pct:.1f}%)\n"
                f"• Blockbuster Threshold (M3/M5): Owners≥500k & Rev≥2k & Play≥300m ({hit_cnt:,} / {hit_pct:.1f}%)\n"
                "• Feature Matrix: Core metadata + Peak CCU + One-Hot/Label Encoded → 85 cols"
            )

        ax2.text(
            0.98, 0.97, card_text,
            transform=ax2.transAxes, fontsize=8.75, va='top', ha='right',
            color='#1A202C', linespacing=1.42,
            bbox=dict(boxstyle='round,pad=0.55', facecolor='#F7FAFC', edgecolor='#CBD5E0', linewidth=1.0)
        )

        if lang == 'CN':
            fig.suptitle("图 1：Steam 近五年（2021–2025）活跃游戏数据概况、价格/品类结构与三大界限 (N = 6,548)", fontsize=14.3, fontweight='bold', color='#1A202C', y=0.98)
        else:
            fig.suptitle("Figure 1: Steam Recent 5-Year (2021–2025) Active Games Overview, Genres, Pricing & Thresholds (N = 6,548)", fontsize=14.3, fontweight='bold', color='#1A202C', y=0.98)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        out_path = os.path.join(OUT_DIR, f"Fig1_M1_Data_Overview_{lang}.png")
        plt.savefig(out_path, dpi=300, facecolor='white')
        plt.close(fig)
        print("Saved:", out_path)

    # ==========================================================
    # 图 2：评价分布图 (Rating Distribution Chart) - 中文版 & 英文版
    # ==========================================================
    mean_rate = df['positive_rate_pct'].mean()
    median_rate = df['positive_rate_pct'].median()
    high90_cnt = int(df['target_high_rating_90'].sum())
    high90_pct = high90_cnt / total_n * 100.0
    pos70_pct = df['is_positive_70'].mean() * 100.0

    tier_order = [
        "Overwhelmingly Positive (≥95%)",
        "Very Positive (80-94%)",
        "Mostly Positive (70-79%)",
        "Mixed (40-69%)",
        "Negative (<40%)"
    ]
    tier_cn = [
        "好评如潮\n(≥95%)",
        "特别好评\n(80%-94%)",
        "多半好评\n(70%-79%)",
        "褒贬不一\n(40%-69%)",
        "差评为主\n(<40%)"
    ]
    tier_en = [
        "Overwhelmingly\nPositive (≥95%)",
        "Very Positive\n(80%-94%)",
        "Mostly Positive\n(70%-79%)",
        "Mixed\n(40%-69%)",
        "Negative\n(<40%)"
    ]
    tier_counts = [int((df['rating_tier'] == t).sum()) for t in tier_order]
    tier_pcts = [c / total_n * 100.0 for c in tier_counts]

    for lang in ['CN', 'EN']:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.7), dpi=300, gridspec_kw={'width_ratios': [1.18, 1.07]})
        fig.patch.set_facecolor('white')

        # 左子图：好评率分布直方图 + 70%及格线 / 80%特别好评线 / 90%神作线
        bins = np.linspace(0, 100, 41)
        counts_hist, edges = np.histogram(df['positive_rate_pct'], bins=bins)
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = (edges[1] - edges[0]) * 0.88

        bar_colors = ['#E53E3E' if c < 40 else '#DD6B20' if c < 70 else '#3182CE' if c <= 90 else '#2F855A' for c in centers]
        ax1.bar(centers, counts_hist, width=width, color=bar_colors, alpha=0.88, edgecolor='none')
        style_tufte_ax(ax1)

        ax1.axvline(70.0, color='#C05621', linestyle=':', linewidth=1.6)
        ax1.axvline(mean_rate, color='#2D3748', linestyle='--', linewidth=1.4)
        ax1.axvline(median_rate, color='#2B6CB0', linestyle='-.', linewidth=1.4)
        ax1.axvline(90.0, color='#22543D', linestyle='-', linewidth=2.2)

        ymax = max(counts_hist) * 1.34
        ax1.set_ylim(0, ymax)
        ax1.set_xlim(-2, 103)

        if lang == 'CN':
            ax1.set_title("A. 近五年玩家好评率分布与三级好评界限（70%及格 / 80%特别好评 / >90%神作）", fontsize=12.0, fontweight='bold', color='#1A202C', loc='left', pad=12)
            ax1.set_xlabel("玩家好评率 Positive Rating Rate (%)", fontsize=10.5, color='#2D3748')
            ax1.set_ylabel("近五年活跃游戏作品数量（款）", fontsize=10.5, color='#2D3748')
            ax1.text(68.5, ymax * 0.52, f"正向好评及格线\n70.0% ({pos70_pct:.1f}%达标)", ha='right', va='top', fontsize=8.8, color='#C05621', fontweight='bold')
            ax1.text(mean_rate - 1.0, ymax * 0.72, f"均值\n{mean_rate:.1f}%", ha='right', va='top', fontsize=9.0, color='#2D3748', fontweight='bold')
            ax1.text(median_rate + 0.8, ymax * 0.64, f"中位数\n{median_rate:.1f}%", ha='left', va='top', fontsize=9.0, color='#2B6CB0', fontweight='bold')
            ax1.annotate(
                f"M4 监督学习神作线 (>90%)\n共 {high90_cnt:,} 款 ({high90_pct:.1f}%)",
                xy=(90.0, ymax * 0.84), xytext=(22, ymax * 0.88),
                arrowprops=dict(arrowstyle='->', color='#22543D', lw=1.5),
                fontsize=9.3, fontweight='bold', color='#22543D',
                bbox=dict(boxstyle='round,pad=0.45', facecolor='#F0FFF4', edgecolor='#48BB78')
            )
        else:
            ax1.set_title("A. Recent 5-Year Positive Rating Distribution & Thresholds (70% / 80% / >90%)", fontsize=12.0, fontweight='bold', color='#1A202C', loc='left', pad=12)
            ax1.set_xlabel("Positive Rating Rate (%)", fontsize=10.5, color='#2D3748')
            ax1.set_ylabel("Number of Active Games (2021–2025)", fontsize=10.5, color='#2D3748')
            ax1.text(68.5, ymax * 0.52, f"Positive Cutoff\n70.0% ({pos70_pct:.1f}%)", ha='right', va='top', fontsize=8.8, color='#C05621', fontweight='bold')
            ax1.text(mean_rate - 1.0, ymax * 0.72, f"Mean\n{mean_rate:.1f}%", ha='right', va='top', fontsize=9.0, color='#2D3748', fontweight='bold')
            ax1.text(median_rate + 0.8, ymax * 0.64, f"Median\n{median_rate:.1f}%", ha='left', va='top', fontsize=9.0, color='#2B6CB0', fontweight='bold')
            ax1.annotate(
                f"M4 Elite Target (>90%)\n{high90_cnt:,} games ({high90_pct:.1f}%)",
                xy=(90.0, ymax * 0.84), xytext=(22, ymax * 0.88),
                arrowprops=dict(arrowstyle='->', color='#22543D', lw=1.5),
                fontsize=9.3, fontweight='bold', color='#22543D',
                bbox=dict(boxstyle='round,pad=0.45', facecolor='#F0FFF4', edgecolor='#48BB78')
            )

        # 右子图：Steam 官方口碑等级分布
        t_labels = tier_cn if lang == 'CN' else tier_en
        t_colors = ['#276749', '#3182CE', '#63B3ED', '#DD6B20', '#E53E3E']
        bars2 = ax2.bar(t_labels, tier_counts, color=t_colors, width=0.52, edgecolor='none')
        style_tufte_ax(ax2)
        ax2.set_ylim(0, max(tier_counts) * 1.68)

        for bar, cnt, pct in zip(bars2, tier_counts, tier_pcts):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 55,
                f"{cnt:,}\n({pct:.1f}%)",
                ha='center', va='bottom', fontsize=9.3, color='#1A202C', fontweight='bold'
            )

        top10_reviews_share = df['total_ratings'].nlargest(int(total_n * 0.10)).sum() / df['total_ratings'].sum() * 100.0
        c0 = int((df['survival_archetype_label'] == 0).sum())
        c1 = int((df['survival_archetype_label'] == 1).sum())
        c2 = int((df['survival_archetype_label'] == 2).sum())
        c3 = int((df['survival_archetype_label'] == 3).sum())

        if lang == 'CN':
            ax2.set_title("B. 近五年五档口碑构成与四大生存模式分布", fontsize=12.5, fontweight='bold', color='#1A202C', loc='left', pad=12)
            ax2.set_ylabel("近五年活跃游戏作品数量（款）", fontsize=10.5, color='#2D3748')
            insight_box = (
                "【近五年评价分布与四大生存模式统计 (2021–2025, N = 6,548)】\n"
                f"• 特别好评及以上 (≥80%)：共 4,277 款 ({pos80_pct:.1f}%)，活跃游戏整体口碑左偏\n"
                f"• 褒贬不一与差评 (<70%)：共 962 款 ({100-pos70_pct:.1f}%)，低于 70% 口碑及格线\n"
                "• 四大生存模式预划分（供 M5 聚类对照）：\n"
                f"  大众爆款 {c0:,} 款 ({c0/total_n*100:.1f}%) | 小众神作 {c1:,} 款 ({c1/total_n*100:.1f}%)\n"
                f"  氪金圈钱/高价低质 {c2:,} 款 ({c2/total_n*100:.1f}%) | 常规长尾 {c3:,} 款 ({c3/total_n*100:.1f}%)\n"
                f"• 注意力马太效应：Top 10% 爆款垄断了近五年全平台 {top10_reviews_share:.1f}% 的玩家总评价！"
            )
        else:
            ax2.set_title("B. Steam Rating Tiers & Four Survival Archetypes (2021–2025)", fontsize=12.5, fontweight='bold', color='#1A202C', loc='left', pad=12)
            ax2.set_ylabel("Number of Active Games (2021–2025)", fontsize=10.5, color='#2D3748')
            insight_box = (
                "[Recent 5-Year Rating Tiers & Survival Archetypes (N = 6,548)]\n"
                f"• Very/Overwhelmingly Positive (≥80%): 4,277 games ({pos80_pct:.1f}%)\n"
                f"• Mixed & Negative (<70%): 962 games ({100-pos70_pct:.1f}%) below positive cutoff\n"
                "• 4 Survival Archetypes (Benchmark for M5 Clustering):\n"
                f"  Mass Blockbuster: {c0:,} ({c0/total_n*100:.1f}%) | Niche Masterpiece: {c1:,} ({c1/total_n*100:.1f}%)\n"
                f"  Monetization/Overpriced: {c2:,} ({c2/total_n*100:.1f}%) | Long-Tail: {c3:,} ({c3/total_n*100:.1f}%)\n"
                f"• Attention Monopoly: Top 10% games capture {top10_reviews_share:.1f}% of all reviews!"
            )

        ax2.text(
            0.98, 0.97, insight_box,
            transform=ax2.transAxes, fontsize=8.65, va='top', ha='right',
            color='#1A202C', linespacing=1.40,
            bbox=dict(boxstyle='round,pad=0.55', facecolor='#FFFBEB', edgecolor='#F6AD55', linewidth=1.0)
        )

        if lang == 'CN':
            fig.suptitle("图 2：Steam 近五年（2021–2025）活跃游戏好评率分布、三级好评界限与生存模式构成 (N = 6,548)", fontsize=14.3, fontweight='bold', color='#1A202C', y=0.98)
        else:
            fig.suptitle("Figure 2: Steam Recent 5-Year (2021–2025) Positive Rating Distribution, Thresholds & Archetypes (N = 6,548)", fontsize=14.3, fontweight='bold', color='#1A202C', y=0.98)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        out_path = os.path.join(OUT_DIR, f"Fig2_M1_Rating_Distribution_{lang}.png")
        plt.savefig(out_path, dpi=300, facecolor='white')
        plt.close(fig)
        print("Saved:", out_path)


def save_feature_dictionary(df):
    """生成完整 85 列特征字典，清晰标注每个字段供 M1~M5 哪位成员使用"""
    records = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        sample = str(df[col].iloc[0])[:50]
        if col in ['appid', 'name', 'english', 'supports_chinese', 'developer', 'publisher', 'required_age', 'achievements', 'dlc_count', 'metacritic_score', 'recommendations']:
            role = "基础与现代扩展元数据 (M1-M5 共用)"
            desc = f"Steam 近五年游戏核心元数据与扩展属性: {col}"
        elif col in ['peak_ccu', 'log1p_peak_ccu', 'average_playtime_2weeks']:
            role = "近五年注意力经济特色指标 (M2/M3/M5)"
            desc = "最高同时在线人数 (Peak CCU) 及近两周活跃时长（度量实时爆款热度与长尾生命力）"
        elif col in ['publisher_was_missing', 'developer_was_missing']:
            role = "M1 数据清洗标记"
            desc = "缺失发行商/开发商回填指示变量 (0=原始完整, 1=M1回填)"
        elif col in ['price', 'is_free', 'price_type', 'price_tier']:
            role = "M1 清洗 + M2 价格分析 (Q1) + M5 聚类"
            desc = "价格数值、免费/付费二值编码及四档价格策略分层"
        elif col in ['release_date', 'release_year', 'release_month', 'release_quarter', 'game_age_years']:
            role = "M1 时间解析 + M3 近五年趋势与生命周期 (Q2)"
            desc = "标准化上线日期 (2021-2025) 及提取的年份、月份、季度与生命周期年限"
        elif col in ['target_high_rating_90', 'target_high_rating_80', 'is_positive_70']:
            role = "【好评界限列】M4 监督学习预测目标 (Q3) + M2 口碑对比"
            desc = "三级好评界限二值列：>90% 神作线 (M4主目标) / >=80% 特别好评线 / >=70% 正向好评及格线"
        elif col in ['is_successful', 'success_score']:
            role = "【成功界限列】M2 价格 vs 成功分析 (Q1)"
            desc = "成功界限 (1=拥有量>=10万 & 在线时长>=120分钟跨过退款线 & 好评率>=70%) 及 0-100 连续综合成功得分"
        elif col in ['is_blockbuster', 'game_tier_hierarchy']:
            role = "【爆款界限列】M3 爆款生命周期 (Q2) + 全组爆款识别"
            desc = "爆款界限 (1=拥有量>=50万 & 评论数>=2000 & 在线时长>=300分钟) 及四级金字塔层级"
        elif col in ['survival_archetype', 'survival_archetype_label']:
            role = "【生存模式界限列】M5 K-Means 聚类画像对照基准"
            desc = "四大生存模式预划分：0=大众爆款, 1=小众神作, 2=氪金圈钱/高价低质, 3=常规长尾"
        elif col in ['positive_ratings', 'negative_ratings', 'total_ratings', 'positive_rate', 'positive_rate_pct', 'bayesian_positive_rate', 'rating_tier', 'log1p_total_ratings']:
            role = "M1 好评率计算 + M2/M4/M5 核心指标"
            desc = "好评数、差评数、总评数、好评率 (%)、贝叶斯平滑好评率及官方五档口碑分级"
        elif 'owners' in col or 'playtime' in col:
            role = "M2 价格vs时长散点图 + M3 生命周期 + M5 聚类"
            desc = "拥有量区间解析数值 (最小/最大/中位数/对数/等级编码，含Boxleiter校准) 与平均/中位在线时长"
        elif col.startswith('genre_') or 'primary_genre' in col:
            role = "M1 标签编码 + M3 品类趋势 + M4 特征重要性"
            desc = "游戏品类 Label Encoding 与 Top 10 核心品类 One-Hot 编码"
        elif col.startswith('platform_'):
            role = "M1 平台 One-Hot 编码 + M4 建模特征"
            desc = "Windows / Mac / Linux 平台支持 One-Hot 编码与跨平台总数"
        elif col.startswith('cat_'):
            role = "M1 功能模式 One-Hot 编码 + M4/M5 (内购/多人/成就)"
            desc = "单人/多人/合作/成就/卡牌/内购 (In-App Purchases) One-Hot 编码"
        elif col == 'review_keywords':
            role = "M2 评价文本挖掘（好评/差评词云）"
            desc = "基于游戏标签、商业化属性与口碑等级提取的结构化玩家评价关键词文本"
        else:
            role = "M1 文本标签特征 + M2/M4/M5"
            desc = f"文本标签与计数派生特征: {col}"

        records.append({
            "Column_Name": col,
            "Data_Type": dtype,
            "Target_Member_Usage": role,
            "Description": desc,
            "Example_Value": sample
        })

    pd.DataFrame(records).to_csv(DICT_CSV_PATH, index=False, encoding='utf-8-sig')
    print("Saved feature dictionary:", DICT_CSV_PATH)


if __name__ == "__main__":
    df_clean = pd.read_csv(CLEAN_CSV_PATH)
    generate_charts(df_clean)
    save_feature_dictionary(df_clean)
