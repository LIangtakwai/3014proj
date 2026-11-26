# DestiMatch · 06 评测报告

- 生成时间：2026-11-26 15:37:35
- 语料：996 座城市 × 277 个词项
- 划分：`test`；随机种子 `3014`；top-k=10
- 调参：BM25 k1=1.2, b=0.5；alpha=0.25（只在 validation 上选）

## 查询集

| suite | 查询数 | 说明 |
| --- | --- | --- |
| loo | 482 | 每城藏 5 个高 TF-IDF 词项，排除源城市，看藏起的词项能否被找回 |
| profiles | 15 | 人工 profile 中 15 条；国家是硬约束；相关性=命中预期词项比例 |
| multihop | 8 | 通用偏好 + 可机检条件；第二跳负责窄化/放宽 |

## 主结果

### 留一标签（loo）

| system | hidden_top1 | hidden_mrr | hidden_ndcg | hidden_recall@10 | n |
| --- | --- | --- | --- | --- | --- |
| binary | 0.6726 | 0.7409 | 0.777 | 0.8913 | 482 |
| bm25 | 0.8618 | 0.8988 | 0.9161 | 0.9697 | 482 |
| tfidf | 0.6651 | 0.7409 | 0.7765 | 0.888 | 482 |

`hidden_top1`：top-1 城市覆盖了多少藏起词项；`hidden_mrr`：每个藏起词项首次出现的平均倒数排名；`hidden_recall@10`：top-10 并集覆盖比例。源城市被排除，避免“查询是文档子集”的平凡命中。

### 人工 profile

| system | precision@10 | tag_precision@10 | mrr | ndcg@10 | n |
| --- | --- | --- | --- | --- | --- |
| bm25 | 1.0 | 0.9556 | 1.0 | 0.9961 | 15 |
| fused | 0.9667 | 0.9044 | 0.9333 | 0.9714 | 15 |
| nl_translate | 0.9 | 0.8367 | 0.9333 | 0.9479 | 15 |
| random_expansion | 0.96 | 0.8978 | 0.9333 | 0.9739 | 15 |
| structured_expand | 0.8733 | 0.8033 | 0.8651 | 0.9365 | 15 |
| tfidf | 0.96 | 0.9022 | 0.9333 | 0.9703 | 15 |
| truncation | 0.9533 | 0.8711 | 0.9667 | 0.976 | 15 |

`precision@10`：top-10 中满足“至少一半预期词项且国家正确”的比例；`tag_precision@10`：逐条结果的预期词项覆盖率的平均。

### 多跳

| system | gold_recall@10 | mrr | ndcg@10 | condition_satisfaction@10 | mean_shortfall | n |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.0 | 0.0 | 0.0 | 0.0375 | 0.0 | 8 |
| chain | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 8 |
| narrow | 0.0 | 0.0 | 0.0 | 0.0875 | 9.125 | 8 |
| relax | 0.75 | 0.2451 | 0.3596 | 0.6375 | 3.625 | 8 |

`baseline` 把条件直接拼进查询；`narrow` 在首跳前 30 名里过滤；`relax` 不足 10 条时先扩展、再退回“条件优先”检索；`chain` 用上一跳 top-1 词项继续扩展，用来看漂移。

## 配对重采样（vs 基线）

| suite | 比较 | 指标 | system | baseline | 均值差 | 95% CI | p(Holm) | 显著 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| loo | binary - tfidf | hidden_mrr | 0.7409 | 0.7409 | +0.0001 | [-0.0130, +0.0118] | 1.0 | 否 |
| loo | bm25 - tfidf | hidden_mrr | 0.8988 | 0.7409 | +0.1579 | [+0.1410, +0.1746] | 0.0 | 是 |
| profiles | bm25 - tfidf | precision@10 | 1.0 | 0.96 | +0.0400 | [+0.0067, +0.0867] | 0.128 | 否 |
| profiles | fused - tfidf | precision@10 | 0.9667 | 0.96 | +0.0067 | [+0.0000, +0.0200] | 1.0 | 否 |
| profiles | nl_translate - tfidf | precision@10 | 0.9 | 0.96 | -0.0600 | [-0.1000, -0.0200] | 0.0 | 是 |
| profiles | random_expansion - tfidf | precision@10 | 0.96 | 0.96 | +0.0000 | [-0.0200, +0.0200] | 1.0 | 否 |
| profiles | structured_expand - tfidf | precision@10 | 0.8733 | 0.96 | -0.0867 | [-0.2467, +0.0133] | 1.0 | 否 |
| profiles | truncation - tfidf | precision@10 | 0.9533 | 0.96 | -0.0067 | [-0.0267, +0.0133] | 1.0 | 否 |
| multihop | chain - baseline | gold_hit | 0.0 | 0.0 | +0.0000 | [+0.0000, +0.0000] | 1.0 | 否 |
| multihop | narrow - baseline | gold_hit | 0.0 | 0.0 | +0.0000 | [+0.0000, +0.0000] | 1.0 | 否 |
| multihop | relax - baseline | gold_hit | 0.75 | 0.0 | +0.7500 | [+0.3750, +1.0000] | 0.0 | 是 |

区间是同一批查询上的配对百分位 bootstrap；多组比较用 Holm 校正。

## 失败归因

共记录 14 条失败样本。归因规则：规则归因，只用于报告失败类型占比，不等同于人工逐条判定。

| 归因 | 数量 | 占比 |
| --- | --- | --- |
| other | 10 | 0.7143 |
| coverage_missing | 4 | 0.2857 |

- `loo:1526384` loo/tfidf → **other**；top3=[{'name': 'Johor Bahru', 'country': 'MY', 'score': 0.849061}, {'name': 'Zapopan', 'country': 'MX', 'score': 0.847131}, {'name': 'Guadalajara', 'country': 'MX', 'score': 0.845487}]
- `loo:2644688` loo/tfidf → **coverage_missing**；top3=[{'name': 'Glasgow', 'country': 'GB', 'score': 0.714591}, {'name': 'Melbourne', 'country': 'AU', 'score': 0.697277}, {'name': 'Liverpool', 'country': 'GB', 'score': 0.683284}]
- `loo:2964574` loo/tfidf → **other**；top3=[{'name': 'Fukuoka', 'country': 'JP', 'score': 0.794323}, {'name': 'Copenhagen', 'country': 'DK', 'score': 0.793561}, {'name': 'Valparaiso', 'country': 'CL', 'score': 0.779301}]
- `loo:3143244` loo/tfidf → **coverage_missing**；top3=[{'name': 'Budapest', 'country': 'HU', 'score': 0.652812}, {'name': 'The Hague', 'country': 'NL', 'score': 0.65061}, {'name': 'Sydney', 'country': 'AU', 'score': 0.637726}]
- `loo:315368` loo/tfidf → **other**；top3=[{'name': 'Bukhara', 'country': 'UZ', 'score': 0.685694}, {'name': 'Ardabil', 'country': 'IR', 'score': 0.674623}, {'name': 'Mersin', 'country': 'TR', 'score': 0.670635}]
- `loo:3173435` loo/tfidf → **other**；top3=[{'name': 'Valencia', 'country': 'ES', 'score': 0.766897}, {'name': 'Bologna', 'country': 'IT', 'score': 0.76475}, {'name': 'Sao Paulo', 'country': 'BR', 'score': 0.757801}]
- `loo:360502` loo/tfidf → **other**；top3=[{'name': 'Bahir Dar', 'country': 'ET', 'score': 0.814977}, {'name': 'Vinh', 'country': 'VN', 'score': 0.805832}, {'name': 'Hoi An', 'country': 'VN', 'score': 0.805768}]
- `loo:4930956` loo/tfidf → **other**；top3=[{'name': 'Brisbane', 'country': 'AU', 'score': 0.839518}, {'name': 'Florianopolis', 'country': 'BR', 'score': 0.830545}, {'name': 'Reykjavik', 'country': 'IS', 'score': 0.827002}]

## 复现

```bash
python3 03_表示与矩阵/build_matrix.py
python3 04_检索/retrieve.py --city "Venice"
python3 05_增强与多跳/enhance.py --query "romantic city with museums and beaches" --provider offline
python3 05_增强与多跳/two_hop.py --prefs "tourism=museum:3,natural=beach:2" --condition country=IT --condition "natural=beach>=5" --mode all
python3 06_评测/evaluate.py --split test
python3 06_评测/evaluate.py --verify
```

注意：

- 05/06 默认的规则增强在记录里标 `synthetic=true`；接上 `DESTIMATCH_LLM_KEY` 后，05 CLI 会走真实模型，并把提示词、原始响应和缓存指纹写进 `05_增强与多跳/logs/runs.jsonl`。
- 06 默认仍用规则增强，保证评测可重复；真实模型结果需要单独跑并在报告中标注。
- 源城市在 loo 中被排除；profile 的国家过滤对所有系统一致；多跳的条件在检索前校验源城市满足。

## 已知限制

- 词表按 df≥5 截断，`natural=waterfall` 等少数旅行词项不在词表内，属于覆盖度缺失。
- OSM 覆盖偏欧洲/北美，部分城市只有 1–5 个保留词项，矩阵行很稀疏。
- 数量不等于质量：`historic=bomb_crater` 等高频噪声会制造相似性；报告中的失败归因会统计这一类。
- BM25 在留一标签任务上显著优于 TF-IDF，说明长度归一化和词频饱和对“共享设施”更稳；这不等于 BM25 在所有查询上都更好，profile 结果接近。

