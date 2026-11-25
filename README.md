<div align="center">

# 🎮 Steam 游戏的"爆款玄学"

**是什么决定了一款游戏的成功 —— 营销、价格，还是玩家口碑？**

![Course](https://img.shields.io/badge/Course-C0MM7400-blue)
![Data](https://img.shields.io/badge/Data-27%2C000%2B%20games-green)
![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![ML](https://img.shields.io/badge/ML-Supervised%20%26%20Clustering-orange)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

![游戏品类词云](assets/wordcloud_genres.png)

*上图：Steam 游戏品类词云（示例，M2 拿到真实数据后重新生成）*

</div>

---

## 📖 项目简介

在"注意力经济"时代，每年有上万款游戏上线 Steam，但绝大多数无人问津。本项目从 **Steam 数万款游戏的真实数据**出发，探究一个核心问题：

> **一款游戏的成功，究竟是靠营销、价格，还是玩家口碑？**

我们通过数据预处理、可视化与机器学习，拆解影响游戏表现的隐藏规律，并由此引申对**数字娱乐产业与创作者生态**的思考。

---

## 🎯 三个研究问题

| # | 问题 | 分析方向 |
|---|---|---|
| **Q1** | 价格和口碑如何影响游戏表现？ | 价格策略、免费 vs 付费、评价文本挖掘 |
| **Q2** | 品类如何随时代兴衰？爆款的生命周期长什么样？ | 时间趋势、生命周期分析 |
| **Q3** | 能否预测一款游戏是否"好评"？游戏有哪几种生存模式？ | 监督学习 + 无监督聚类 |

---

## 📊 数据源

- **来源**：Kaggle **"Steam Store Games Dataset"**
- **规模**：约 **27,000 款游戏**，满足课程 ≥ 3,000 条要求
- **放置**：原始 CSV 放入 `data/` 目录（已允许上传 GitHub，全队统一版本）

### 主要字段

| 字段 | 含义 | 类型 |
|---|---|---|
| `appid` | 游戏唯一 ID | 数值 |
| `name` | 游戏名称 | 文本 |
| `release_date` | 上线日期 | 时间 |
| `developer` / `publisher` | 开发商 / 发行商 | 文本（有缺失） |
| `price` | 价格（美元，0 = 免费） | 数值 |
| `genres` | 品类（如 `Action;RPG`） | 文本/列表 |
| `positive_ratings` / `negative_ratings` | 好评数 / 差评数 | 数值 |
| `average_playtime` / `median_playtime` | 平均 / 中位在线时长 | 数值 |
| `owners` | 拥有量区间 | 文本（需转数值） |

---

## 🧮 变量定义（操作化，全组统一）

| 新变量 | 定义 |
|---|---|
| `positive_rate`（好评率） | `positive_ratings / (positive_ratings + negative_ratings)` |
| `is_good`（是否好评） | `positive_rate > 0.90` |
| `year`（上线年份） | 从 `release_date` 提取 |
| `is_free`（是否免费） | `price == 0` |
| `owner_mid`（拥有量中值） | 从 `owners` 区间取中点 |

---

## 👥 团队分工（5 人，每人一条完整线）

| 成员 | 角色 | 核心职责 | 工作目录 |
|---|---|---|---|
| **M1** | 数据工程师 | 数据收集、清洗、缺失值、时间解析、文本编码、好评率计算 | `notebooks/m1_data_preprocessing` |
| **M2** | 商业分析师 | 价格 vs 成功分析 + 评价文本挖掘（词云） | `notebooks/m2_price_analysis` |
| **M3** | 趋势分析师 | 品类趋势 + 生命周期 + 图表风格统筹（Tufte） | `notebooks/m3_trend_analysis` |
| **M4** | 监督学习建模 | 随机森林 / 逻辑回归预测"好评" | `notebooks/m4_supervised_ml` |
| **M5** | 无监督 + 结论 | K-Means 聚类 + 结论讨论 + 贡献说明 | `notebooks/m5_clustering` |

> 每人对应：**分析 + 2 张图 + 一节报告 + 约 2 分钟发言**，工作量均衡。

---

## 📈 图表清单

| # | 图表 | 类型 | 负责人 |
|---|---|---|---|
| 1 | 价格 vs 平均在线时长 | 散点图 | M2 |
| 2 | 免费 vs 付费对比 | 柱状图 | M2 |
| 3 | 好评关键词 | 词云 | M2 |
| 4 | 历年游戏品类趋势 | 折线图 | M3 |
| 5 | 游戏生命周期 | 折线图（Tufte 极简） | M3 |
| 6 | 特征重要性 | 条形图 | M4 |
| 7 | 模型评估 | 混淆矩阵 | M4 |
| 8 | 游戏类型聚类 | 散点图 | M5 |
| 9 | 聚类画像 | 表格 / 雷达图 | M5 |
| 10 | 数据概况 / 评价分布 | 概况图 | M1 |

> 所有图表遵循 **Tufte 原则**：最大化 data-ink ratio、无 3D、无 chartjunk。

---

## ✅ 课程要求对照

| 要求 | 满足方式 |
|---|---|
| 团队 5 人 | 5 个角色一一对应 |
| 数据 ≥ 3,000 条 | 约 27,000 款游戏 |
| 报告 3–4 页 PDF | 结构见 `report/` |
| 报告无 Python 代码 | 仅图表 + 文字，模型只讲思路与结果 |
| 每人必须发言 | 每人约 2 分钟，共 10 分钟 |
| PPT 标讲者名 | 每页页脚标注 |
| 结论写每人贡献 | M5 统一撰写 |

---

## 🛠 技术栈

- **数据**：`pandas`、`numpy`
- **可视化**：`matplotlib`、`seaborn`、`plotly`、`wordcloud`
- **机器学习**：`scikit-learn`（随机森林、逻辑回归、K-Means）
- **环境**：Python 3.11 + Jupyter Notebook

---

## 📁 目录结构

```
steam-game-analysis/
├── README.md            # 本文件
├── requirements.txt     # 依赖
├── .gitignore           # 忽略规则（已允许上传数据）
├── data/                # 原始数据（全队统一）
├── assets/              # 图片等静态资源
├── docs/                # 数据字典等文档
├── notebooks/           # 每人一个分析目录
│   ├── m1_data_preprocessing/
│   ├── m2_price_analysis/
│   ├── m3_trend_analysis/
│   ├── m4_supervised_ml/
│   └── m5_clustering/
├── figures/             # 输出图表
├── report/              # 报告（3–4 页 PDF）
└── slides/              # 展示 PPT
```

---

## 🤝 协作规范

1. **分支策略**：每人一个分支（`m1`、`m2`…），完成后发 Pull Request，组长 review 后合并到 `main`。
2. **提交规范**：`[M1] 完成数据清洗` —— 标注成员 + 做了什么。
3. **图表命名**：`fig1_xxx.png`、`fig2_xxx.png`…，与图表清单一一对应。
4. **图表风格**：以 M3 定的模板为准（配色、字体、样式统一）。
5. **数据统一**：所有人使用 `data/` 里的同一份数据，不各自改。

---

## 🗓 里程碑

| 周 | 目标 | 交付物 |
|---|---|---|
| 第 1 周 | 选题 + 数据 | 数据字典 + 研究问题定稿 |
| 第 2 周 | 分析 + 初版图 | M2/M3/M5 初版图 + 图表风格模板 |
| 第 3 周 | 建模 + 统稿 | M4/M5 模型定型 + 报告初稿 |
| 第 4 周 | 展示准备 | PPT 定稿 + 彩排 + 打印 |

---

## 🚀 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/你的用户名/steam-game-analysis.git
cd steam-game-analysis

# 2. 安装依赖
pip install -r requirements.txt

# 3. 把 Steam 数据集放入 data/ 目录（命名为 steam.csv）

# 4. 打开自己的 notebook 开始干活
jupyter notebook
```

---

<div align="center">

**C0MM7400 · Data Analysis and Visualization Studio · Group Project**

</div>
