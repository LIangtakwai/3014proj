# 04 基线检索

在 03 的 TF-IDF 矩阵上做余弦检索：输入一座城市或一组偏好，输出 top-10、分数与共同词项。

## 查询

```bash
# 城市：取该城自己的计数向量，排除自身
python3 04_检索/retrieve.py --city "Venice"
python3 04_检索/retrieve.py --city 3164603

# 偏好：term:weight，逗号/分号分隔；也接受 JSON
python3 04_检索/retrieve.py --prefs "tourism=museum:3,natural=beach:2"
python3 04_检索/retrieve.py --prefs '{"tourism=museum":3,"natural=beach":2}'

# 对照
python3 04_检索/retrieve.py --prefs "..." --model binary
python3 04_检索/retrieve.py --prefs "..." --model bm25 --k1 1.2 --b 0.5
```

偏好里的词项必须在 03 词表内；`museum` 这种简写只有在值唯一时才会补成 `tourism=museum`，否则报错并给出候选。未知词项会给出 `difflib` 相近项，不会静默丢弃。

## 打分

```
q(t) = (1 + ln(weight(t))) * idf(t)
q    = q / ||q||_2
score(d) = x(d) · q
```

- 与文档矩阵同一份 idf、同一套对数词频、同样 L2 归一化；
- 城市查询排除自身，避免「自己最像自己」；
- 排序降序，同分按城市名（casefold）再按 geonameid，保证同一输入永远同一输出；
- 只返回 `score>0` 的命中，零证据不伪装成相关。

## 理由

每条结果取余弦点积里贡献最大的 3 个共同词项：

```
doc_weight × query_weight = product
```

例如 `tourism=museum 0.31×0.42=0.130`。这是实际参与打分的分项，不是事后解释；把 top-3 的 product 相加，可以核对分数的来源。

## 二值与 BM25 对照

- `--model binary`：文档和查询都取「词项是否出现」，二值余弦；
- `--model bm25`：`idf=ln(1+(N-df+0.5)/(df+0.5))`，`k1=1.2,b=0.75` 可调；文档长度用保留词项的 POI 总数，不是城市 POI 总数，保证和矩阵证据一致。

BM25 的 `k1/b` 在 06 的 validation 上扫描，04 只提供单次查询入口。

## 日志

默认追加到 `04_检索/logs/queries.jsonl`，每条含：

- 输入、来源（city/prefs）、模型（tfidf/binary/bm25）、k；
- 查询词项及权重；
- top-10 的 id/name/country/score/reasons；
- 耗时、矩阵指纹前缀、参数。

`--no-log` 关闭。日志按行追加，06 不直接读它；它的用途是复现单次查询与报告举例。

## 示例

```bash
python3 04_检索/retrieve.py --city "Venice" --no-log
```

会得到 Valencia、Verona、Bari、Nara-shi 等；主要共同词项可能是 `historic=wayside_shrine`、`historic=tomb` 这类威尼斯的高 IDF 标签。它们不一定符合「旅游直觉」，但确实解释了余弦分数——这正是 06 失败归因里「数量不等于质量」要讨论的。

## 已知限制

- 城市查询用整座城的 60–100 个词项，长查询会拉平余弦；罕见标签（墓碑、界石）权重高，可能压过博物馆/餐厅这类直觉标签。
- 二值对照在留一标签任务上与 TF-IDF 几乎持平，说明「是否出现」本身携带大量信号；不能只凭主模型分数宣称加权一定更好。
- 同一国家/地区的城市容易互相排前（Naples 的最近邻常是意大利城市），06 把 `same_country_bias` 单列为失败类型。
