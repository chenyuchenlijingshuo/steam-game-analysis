# Steam 数据字典（Data Dictionary）

> M1 下载数据后，把每个字段的含义和类型填到下面，发给全组统一使用。

| 字段名 | 含义 | 类型 | 示例 / 备注 |
|---|---|---|---|
| appid | 游戏唯一 ID | 数值 | 570 = Dota 2 |
| name | 游戏名称 | 文本 | |
| release_date | 上线日期 | 时间 | 需解析成 `year` |
| developer | 开发商 | 文本 | |
| publisher | 发行商 | 文本 | 存在缺失，需处理 |
| price | 价格（美元） | 数值 | 0 = 免费 |
| genres | 品类 | 文本/列表 | 如 `Action;RPG`，需拆分编码 |
| positive_ratings | 好评数 | 数值 | |
| negative_ratings | 差评数 | 数值 | |
| average_playtime | 平均在线时长（分钟） | 数值 | |
| median_playtime | 中位在线时长（分钟） | 数值 | |
| owners | 拥有量区间 | 文本 | 如 `1,000,000 .. 2,000,000`，需转数值 |
| categories | 分类（单人/多人等） | 文本 | |

## 派生变量（操作化定义，全组统一）

| 新变量 | 公式 / 定义 |
|---|---|
| positive_rate（好评率） | `positive_ratings / (positive_ratings + negative_ratings)` |
| is_good（是否好评） | `positive_rate > 0.90` |
| year（上线年份） | 从 `release_date` 提取 |
| is_free（是否免费） | `price == 0` |
| owner_mid（拥有量中值） | 从 `owners` 区间取中点 |
