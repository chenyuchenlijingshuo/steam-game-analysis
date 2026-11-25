# 数据目录 data/

把 Steam Store Games 数据集放在这里，**全队使用同一份数据**。

## 怎么放

1. 从 Kaggle 下载 "Steam Store Games Dataset"
2. 把 CSV 放到本目录，建议命名为 `steam.csv`
3. 核对字段是否与 `docs/data_dictionary.md` 一致

## 怎么上传（数据已允许上传 GitHub）

```bash
git add data/steam.csv
git commit -m "[M1] 上传 Steam 数据集"
git push
```

其他成员 `git pull` 后即可拿到同一份数据。

> 注意：GitHub 单文件上限 100 MB。Steam 数据集通常 20–30 MB，没问题；若未来数据超过 100 MB，请改用网盘共享。
