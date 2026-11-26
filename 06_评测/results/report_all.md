# DestiMatch · 06 评测报告

- 生成时间：2026-11-26 15:37:33
- 语料：996 座城市 × 277 个词项
- 划分：`all`；随机种子 `3014`；top-k=10
- 调参：BM25 k1=1.2, b=0.5；alpha=0.25（只在 validation 上选）

## 查询集

| suite | 查询数 | 说明 |
| --- | --- | --- |
| multihop | 20 | 通用偏好 + 可机检条件；第二跳负责窄化/放宽 |

## 主结果

### 多跳

| system | gold_recall@10 | mrr | ndcg@10 | condition_satisfaction@10 | mean_shortfall | n |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.0 | 0.0 | 0.0 | 0.03 | 0.0 | 20 |
| chain | 0.0 | 0.0 | 0.0 | 0.01 | 0.0 | 20 |
| narrow | 0.0 | 0.0 | 0.0 | 0.1 | 9.0 | 20 |
| relax | 0.6 | 0.2448 | 0.3263 | 0.565 | 4.35 | 20 |

`baseline` 把条件直接拼进查询；`narrow` 在首跳前 30 名里过滤；`relax` 不足 10 条时先扩展、再退回“条件优先”检索；`chain` 用上一跳 top-1 词项继续扩展，用来看漂移。

## 配对重采样（vs 基线）

| suite | 比较 | 指标 | system | baseline | 均值差 | 95% CI | p(Holm) | 显著 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| multihop | chain - baseline | gold_hit | 0.0 | 0.0 | +0.0000 | [+0.0000, +0.0000] | 1.0 | 否 |
| multihop | narrow - baseline | gold_hit | 0.0 | 0.0 | +0.0000 | [+0.0000, +0.0000] | 1.0 | 否 |
| multihop | relax - baseline | gold_hit | 0.6 | 0.0 | +0.6000 | [+0.4000, +0.8000] | 0.0 | 是 |

区间是同一批查询上的配对百分位 bootstrap；多组比较用 Holm 校正。

## 失败归因

共记录 8 条失败样本。归因规则：规则归因，只用于报告失败类型占比，不等同于人工逐条判定。

| 归因 | 数量 | 占比 |
| --- | --- | --- |
| coverage_missing | 8 | 1.0 |

- `multihop:M10` multihop/relax → **coverage_missing**；top3=[{'name': 'Van', 'country': 'TR', 'score': 0.531495}]
- `multihop:M11` multihop/relax → **coverage_missing**；top3=[{'name': 'Kanazawa', 'country': 'JP', 'score': 0.350834}, {'name': 'Niigata', 'country': 'JP', 'score': 0.341463}, {'name': 'Kumamoto', 'country': 'JP', 'score': 0.337913}]
- `multihop:M14` multihop/relax → **coverage_missing**；top3=[{'name': 'Maceio', 'country': 'BR', 'score': 0.38502}, {'name': 'Sao Luis', 'country': 'BR', 'score': 0.455916}]
- `multihop:M16` multihop/relax → **coverage_missing**；top3=[{'name': 'Ras Al Khaimah', 'country': 'AE', 'score': 0.352272}, {'name': 'Sumgayit', 'country': 'AZ', 'score': 0.311771}, {'name': 'Maceio', 'country': 'BR', 'score': 0.303898}]
- `multihop:M17` multihop/relax → **coverage_missing**；top3=[{'name': 'Buraydah', 'country': 'SA', 'score': 0.454776}, {'name': 'Palembang', 'country': 'ID', 'score': 0.368245}, {'name': 'Medan', 'country': 'ID', 'score': 0.475183}]
- `multihop:M18` multihop/relax → **coverage_missing**；top3=[{'name': 'Tunis', 'country': 'TN', 'score': 0.269838}]
- `multihop:M19` multihop/relax → **coverage_missing**；top3=[{'name': 'Phra Nakhon Si Ayutthaya', 'country': 'TH', 'score': 0.346265}, {'name': 'Gyeongju', 'country': 'KR', 'score': 0.305143}, {'name': 'Plovdiv', 'country': 'BG', 'score': 0.280346}]
- `multihop:M20` multihop/relax → **coverage_missing**；top3=[{'name': 'Nagoya', 'country': 'JP', 'score': 0.242324}, {'name': 'Shanghai', 'country': 'CN', 'score': 0.238805}, {'name': 'Guangzhou', 'country': 'CN', 'score': 0.219489}]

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

