# 03 表示与矩阵

把 `02_抓取POI/index.json` 里的「城市 → 词项计数」变成检索可用的矩阵。

## 输入与输出

| 输入 | 说明 |
|---|---|
| `01_城市清单/cities_1000.csv` | 冻结的 1000 座城市与名称/国家/人口/坐标 |
| `02_抓取POI/index.json` | 996 座城市的 `terms`（原始 `key=value → POI 数`） |

产物都在 `03_表示与矩阵/artifacts/`：

| 文件 | 内容 |
|---|---|
| `counts.npz` | `996 × 277` 的计数矩阵（float32） |
| `matrix_tfidf.npz` | 检索用 TF-IDF，行 L2 归一化 |
| `matrix_tfdf.npz` | 聚类用 TF-DF，行 L2 归一化 |
| `vocab.json` | 词项、df、idf、公式与参数 |
| `cities.csv` | 与矩阵行一一对应的城市表 |
| `meta.json` | 构建统计、丢弃计数、矩阵 sha256、校验结果 |

## 词项规范化

`index.json` 的键是原始 OSM 标签值，可能带大小写、空格、括号注释、分号多值甚至中文地名。`destimatch/terms.py` 做：

1. 只保留八个键：`tourism, historic, amenity, natural, leisure, shop, sport, aerialway`；
2. 值小写，去掉括号注释，按 `; , /` 拆多值；
3. 非字母数字压成 `_`，纯数字和空值丢弃；
4. 按抓取查询收窄值白名单（例如 `amenity` 只保留 restaurant/cafe/bar/…，`shop` 只保留 gift/souvenir/mall/…）；
5. 丢弃 `yes/no/abandoned/construction/disused/proposed/...` 这类状态值。

结果：原始 2760 → 规范化 1154 → `df≥5` 后 **277** 个词项。丢弃明细在 `meta.json` 的 `dropped_raw_terms`。

## 公式

```
tf(t,d)  = 1 + ln(count(t,d))          count>0
idf(t)   = ln((N+1)/(df(t)+1)) + 1     N=996
w(t,d)   = tf(t,d) * idf(t)
x(d)     = w(d) / ||w(d)||_2
```

- `tf` 用对数压制「一个城市有 4 万家餐厅」这种数量级；
- `idf` 加 1 保证高频词项权重仍为正；
- 每行 L2 归一化，余弦分数只由方向决定；
- `tfdf` 用 `(1+ln(count)) * ln(1+df)`，强调「共同设施」，供后续聚类；本阶段只落盘，不跑聚类。

## 校验

`meta.json` 记录并可复算：

- 矩阵 `996 × 277`，非零 49,157，密度 17.82%；
- 每城保留词项 min 1 / mean 49.35 / max 136；
- 全零行 0；行范数 0/1；
- TF 范围 1–51,867，df 范围 5–989；
- `matrix_tfidf_sha256`、`matrix_tfdf_sha256`、`counts_sha256`。

`build_matrix.py --verify` 会重新计算 TF-IDF 指纹并与 `meta.json` 比对：

```bash
python3 03_表示与矩阵/build_matrix.py --verify
# tfidf 指纹：一致
```

## 命令

```bash
python3 03_表示与矩阵/build_matrix.py
python3 03_表示与矩阵/build_matrix.py --min-df 5 --show-terms 30
python3 03_表示与矩阵/build_matrix.py --json     # 打印 meta.json
```

改 `--min-df` 会改变词表与矩阵；下游 04/05/06 必须重新跑，评测数字不可与旧结果直接比。

## 已知限制

- 4 座城市没有抓取成功（Moscow、Bimbo、Buenaventura、Lichinga），矩阵只含 996 行。
- 少数小城只有 1–5 个保留词项，向量很稀疏，检索时几乎只能靠 1–2 个词项。
- `df≥5` 会截掉 `natural=waterfall` 等真实但少见的旅行词项；这是覆盖度缺失，不是「这座城市没有瀑布」。
- 词项数量不等于质量：`historic=bomb_crater` 等标签会制造虚假相似性，06 的失败归因会单列。
