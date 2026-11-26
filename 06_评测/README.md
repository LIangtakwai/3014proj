# 06 评测

三组查询、统一指标、验证集调参、配对重采样与失败归因。默认只在测试集上报指标。

```bash
python3 06_评测/evaluate.py --split test
python3 06_评测/evaluate.py --suite multihop --split all
python3 06_评测/evaluate.py --verify
python3 06_评测/evaluate.py --split test --reproduce
```

## 查询集

| suite | 数量（test/all） | 构造 | 相关性 |
|---|---:|---|---|
| `loo` 留一标签 | 482 / 983 | 每城藏 TF-IDF 最高的 5 个词项，用剩余词项检索，**排除源城市** | 藏起的词项是否出现在 top-10；逐词项看首次出现的排名 |
| `profiles` 人工 profile | 15 / 30 | 30 条手写主题，`terms` 是结构化基线查询，`query` 是自然语言改写；国家作为硬约束 | top-10 城市命中预期词项的比例 |
| `multihop` 多跳 | 8 / 20 | 3–4 个通用偏好 + 可机检条件；条件词项不一定出现在首跳查询里 | 源城市是否召回 + top-10 满足条件的比例 |

查询输入冻结在 `06_评测/queries/profiles.json` 与 `multihop.json`；改它们会让指标不可比。

### 留一标签

对城市 `d`：

1. 取 `d` 的 TF-IDF 最高的 5 个词项 `H`；
2. 用剩余词项构造查询向量；
3. 检索 top-10，**排除 `d` 自己**；
4. 对每个 `h∈H`，找第一座包含 `h` 的城市，记排名 `r_h`；
5. 指标：
   - `hidden_top1`：top-1 城市覆盖了多少 `H`；
   - `hidden_mrr`：`mean(1/r_h)`；
   - `hidden_ndcg`：`mean(1/log2(r_h+1))`；
   - `hidden_recall@10`：top-10 并集覆盖 `H` 的比例。

排除源城市是刻意的：否则「查询是文档子集」，源城市几乎必然第一，指标没有区分度。

### 人工 profile

30 条主题覆盖博物馆、海滩、滑雪、城堡、美食、购物、夜生活、国家公园等。`terms` 是人工写的结构化查询（也是所有系统的输入基线），`query` 是自然语言改写，用于增强对照。

相关性：

```
tag_match(city) = |expect_terms ∩ city_terms| / |expect_terms|
relevance(city) = tag_match(city) if country_ok else 0
```

- `precision@10`：top-10 中 `relevance ≥ min_match`（默认 0.5）的比例；
- `tag_precision@10`：逐条 `relevance` 的平均；
- `mrr`：第一条满足 `min_match` 的排名的倒数；
- `ndcg@10`：用 `relevance` 作 graded gain。

国家过滤对所有系统一致（`scores` 里非目标国家置 0），否则「Italian city…」会被全球城市淹没，比较的是国家而不是设施。

### 多跳

每条查询给 3–4 个通用 `base_terms`（例如 `tourism=museum, natural=beach`）和一组条件（例如 `country=IT, natural=beach>=5`）。源城市必须满足自己的条件，否则加载时报错。

系统：

| 系统 | 做法 |
|---|---|
| `baseline` | 条件词项直接拼进查询，不强制过滤 |
| `narrow` | 首跳 top-30 里按条件过滤，保留前 10 |
| `relax` | 不足 10 条时用邻居词项放宽；仍不足则「条件优先」全表扫描，再按原查询重排 |
| `chain` | 每跳用上一跳 top-1 的两个词项扩展，记录 Jaccard 漂移 |

指标：`gold_recall@10`、`mrr`、`ndcg@10`、`condition_satisfaction@10`（分母固定 10，缺口也计入）、`mean_shortfall`。

## 调参

只在 validation 上做：

- BM25：`k1 ∈ {0.9,1.2,1.5,2.0}`，`b ∈ {0.5,0.75,1.0}`，按 `hidden_mrr` 选；
- 增强融合：`alpha ∈ {0.25,0.5,0.75,1.0}`，按 profile `precision@10` 选。

本次选出 `k1=1.2, b=0.5`，`alpha=0.25`。测试集只用于最终报告。

## 结果（test）

### 留一标签（n=482）

| 系统 | hidden_top1 | hidden_mrr | hidden_ndcg | hidden_recall@10 |
|---|---:|---:|---:|---:|
| TF-IDF | 0.6651 | 0.7409 | 0.7765 | 0.8880 |
| 二值余弦 | 0.6726 | 0.7409 | 0.7770 | 0.8913 |
| BM25 (1.2, 0.5) | **0.8618** | **0.8988** | **0.9161** | **0.9697** |

BM25 相对 TF-IDF 的 `hidden_mrr` 均值差 **+0.1579**，95% CI `[+0.1410, +0.1746]`，Holm 校正后显著。二值余弦与 TF-IDF 几乎持平，说明「是否出现」本身携带大量信号。

### 人工 profile（n=15）

| 系统 | precision@10 | tag_precision@10 | mrr | ndcg@10 |
|---|---:|---:|---:|---:|
| TF-IDF | 0.9600 | 0.9022 | 0.9333 | 0.9703 |
| BM25 | **1.0000** | **0.9556** | **1.0000** | **0.9961** |
| 规则增强+融合 | 0.9667 | 0.9044 | 0.9333 | 0.9714 |
| 仅 NL 翻译 | 0.9000 | 0.8367 | 0.9333 | 0.9479 |
| 结构化扩展 | 0.8733 | 0.8033 | 0.8651 | 0.9365 |
| 随机扩展（对照） | 0.9600 | 0.8978 | 0.9333 | 0.9739 |
| 截断（对照） | 0.9533 | 0.8711 | 0.9667 | 0.9760 |

规则增强+融合与基线持平；仅 NL 翻译显著更差（均值差 -0.06，Holm 后仍显著）。随机扩展也持平，说明在只有 2–3 个词项的短查询上，扩展很容易被通用词稀释。真实 LLM 结果需要单独跑，不能拿规则结果外推。

### 多跳（n=20，all）

| 系统 | gold_recall@10 | mrr | ndcg@10 | condition_satisfaction@10 | mean_shortfall |
|---|---:|---:|---:|---:|---:|
| 条件拼接 baseline | 0.00 | 0.00 | 0.00 | 0.030 | 0.00 |
| 前 30 窄化 narrow | 0.00 | 0.00 | 0.00 | 0.100 | 9.00 |
| 放宽 relax | **0.60** | **0.2448** | **0.3263** | **0.565** | 4.35 |
| 链式 chain | 0.00 | 0.00 | 0.00 | 0.010 | 0.00 |

`relax` 相对 `baseline` 的 `gold_recall@10` 均值差 **+0.75**，95% CI `[+0.375, +1.0]`，Holm 后显著。条件太严时满足条件的城市不足 10 条，`shortfall` 4.35 就是平均缺口，没有用不满足条件的城市填满。

## 失败归因

规则归因只用于报告占比，不等同于人工逐条判定：

- `coverage_missing`：城市保留词项 <12，或藏起词项平均 df<20；
- `count_distortion`：top-1 的最高分项贡献 ≥50% 分数；
- `same_country_bias`：top-10 中 ≥70% 与源城市同国；
- `wrong_expansion`：增强词项不在预期词项里；
- `hop_drift`：链式跳漂移大且源城市丢失。

test 当前记录 14 条失败（10 `other`、4 `coverage_missing`）。`other` 偏多，说明规则还没有覆盖「长查询拉平余弦」「同国偏差」等真实原因；报告里把它们作为待改进项，不强行归类。

## 产物

| 文件 | 内容 |
|---|---|
| `results/metrics_test.json` | 测试集指标、比较、调参网格、失败归因 |
| `results/per_query_test.jsonl` | 每条查询 × 每个系统的逐条指标与 top-3 |
| `results/failures_test.json` | 失败样本与归因 |
| `results/report_test.md` | 可直接读的报告 |
| `results/report_all.md` | 多跳 all 的补充报告 |
| `results/run_manifest.json` | 命令、语料指纹、调参、指标 sha256 |

`--verify` 从 `per_query_*.jsonl` 重新聚合，要求与 `metrics_*.json` 完全一致；`--reproduce` 同参数跑两遍，要求指标与比较完全一致。

## 复现

```bash
python3 03_表示与矩阵/build_matrix.py
python3 06_评测/evaluate.py --split test
python3 06_评测/evaluate.py --verify
python3 06_评测/evaluate.py --split test --reproduce
```

## 已知限制

- `natural=waterfall` 等词项因 `df<5` 不在词表，profile 里的「瀑布」只能落在 `hot_spring/cave_entrance` 等相近词上；这是覆盖度缺失。
- 30 条 profile 的 test 只有 15 条，bootstrap 区间较宽；报告不把「不显著」写成「没有效果」。
- 多跳的 `narrow` 在第一跳池不含条件城市时会全空；`relax` 是配套兜底，不是把 `narrow` 的结果美化。
- 06 默认规则增强，`synthetic=true`；真实模型输出需要单独跑，并保留提示词/响应/缓存指纹。
