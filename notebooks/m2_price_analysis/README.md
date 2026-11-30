# M2 · 商业分析师（价格与口碑）

## 任务（第 2 周）

- [x] 散点图：`price` vs `average_playtime`（附好评率对照图，ρ=0.36 vs ρ=0.03）
- [x] 柱状图：免费 vs 付费游戏的拥有量 / 时长 / 好评率 / 成功率对比
- [x] 好评 / 差评关键词词云
- [x] 回答 Q1：价格和口碑如何影响游戏表现？

## 交付物

- `m2_price_reputation.py`：做图脚本，一键生成 PPT 实际使用的 5 张图
- `figures/`：输出图表

| 文件 | 内容 | 关键结论 |
|---|---|---|
| `fig1_price_vs_playtime.png` | 价格 vs 平均在线时长（散点 + 分箱中位数） | 中度正相关，ρ = 0.36 |
| `fig1b_price_vs_rating.png` | 价格 vs 好评率（与左图同一套价格分箱） | 几乎无关，ρ = 0.03 |
| `fig2_free_vs_paid.png` | 免费 vs 付费四指标对比 | 免费拥有量 4.3 倍，好评率低 7.6pp |
| `fig3_price_tier_success.png` | 四个价格档的成功率与"神作率" | $30+ 成功率最高但仅 117 款；低价档最易出神作 |
| `fig6_review_wordcloud.png` | 好评 / 差评关键词词云 | 好评：好玩超值；差评：重复、缺打磨 |

> 口径说明：`review_keywords` 是商店页模板化关键词标签，不是玩家自由文本，
> 词云只能表述为"评论关键词标签"，不要写成"对 X 万条评论做了文本挖掘"。

## 运行

```bash
pip install -r ../../requirements.txt   # 依赖已含 pandas / numpy / matplotlib / wordcloud
python3 m2_price_reputation.py
```

数据使用 M1 清洗成果 `steam_games_cleaned_m1_full.csv`（6,548 款 × 85 列），
脚本依次尝试：命令行参数 → 仓库 `data/` → 本地 M1 目录。
若仓库 `data/` 尚无该文件，请运行 M1 的 pipeline 或向 M1 索取后放入 `data/`。

## 对应报告章节

Findings ①（价格与口碑）

## 发言（约 2 分钟）

Q1：价格和口碑如何影响表现。核心结论：规模、投入、口碑三者不可兼得。
