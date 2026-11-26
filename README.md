# DestiMatch — 城市 POI 检索系统

用 OpenStreetMap 的设施构成描述一座城市：输入「一座城市」或「一句偏好」，输出最像它的 10 座城市、分数与可核对的排序理由，并用实验数字说明 TF-IDF / 查询增强 / 两跳各自做了什么。

```
01_城市清单/    选出要研究的城市
02_抓取POI/     每座城市的设施数据
03_表示与矩阵/  标签 → 词项 → 计数矩阵 → TF-IDF / TF-DF
04_检索/        余弦打分、排序、理由、二值/BM25 基线
05_增强与多跳/  LLM 查询增强、两跳窄化/放宽
06_评测/        三组查询、指标、显著性与失败归因
07_界面/        本地 loopback UI（改编自作业 serve_app.py）
destimatch/       上述阶段共享的 Python 包
tests/            不依赖真实数据的确定性检查
```

## 当前进度

| 阶段 | 状态 | 产物 |
|---|---|---|
| 01 城市清单 | ✅ 完成 | `cities_1000.csv`（1000 座 / 166 国） |
| 02 抓取 POI | ✅ 996 / 1000 座 | `data/pois/*.json`（179 MB / 390 万 POI） |
| 03 表示与矩阵 | ✅ 完成 | `artifacts/`：词表、idf、计数、TF-IDF、TF-DF |
| 04 基线检索 | ✅ 完成 | top-10、理由、二值/BM25 对照、查询日志 |
| 05 增强与多跳 | ✅ 完成 | 查询增强（LLM/规则）、两跳窄化/放宽/链式 |
| 06 评测 | ✅ 完成 | 指标、配对 bootstrap、Holm、失败归因、报告 |
| 07 本地界面 | ✅ 完成 | 普通/多步检索页面；API Key 在页面密码框输入，loopback + nonce |

缺抓取的 4 座：Moscow (RU)、Bimbo (CF)、Buenaventura (CO)、Lichinga (MZ)；矩阵只纳入 index.json 里存在的 996 座。

## 快速开始

```bash
# 03 构建矩阵（可重复运行，产物在 03_表示与矩阵/artifacts/）
python3 03_表示与矩阵/build_matrix.py
python3 03_表示与矩阵/build_matrix.py --verify

# 04 基线检索：城市 / 偏好；可切二值或 BM25
python3 04_检索/retrieve.py --city "Venice"
python3 04_检索/retrieve.py --prefs "tourism=museum:3,natural=beach:2"
python3 04_检索/retrieve.py --prefs "tourism=museum:3" --model binary
python3 04_检索/retrieve.py --prefs "tourism=museum:3" --model bm25 --k1 1.2 --b 0.5

# 05 查询增强（无 key 时自动退回规则增强，输出会标 synthetic）
python3 05_增强与多跳/enhance.py --query "romantic Italian city with museums and beaches"
python3 05_增强与多跳/enhance.py --prefs "tourism=museum:3" --query "add beaches" --provider offline
python3 05_增强与多跳/enhance.py --clear-cache

# 05 两跳（条件里的 > 必须加引号，避免 shell 重定向）
python3 05_增强与多跳/two_hop.py \
  --prefs "tourism=museum:3,natural=beach:2,historic=castle:2" \
  --condition country=IT --condition "natural=beach>=5" --mode all
python3 05_增强与多跳/two_hop.py \
  --query "Italian city with beaches and castles" \
  --condition country=IT --condition "natural=beach>=5" --mode relax

# 07 本地 UI（改编自作业 serve_app.py，标题/字段/卡片改为 DestiMatch）
python3 07_界面/serve_app.py --port 8765
# 浏览器打开 http://127.0.0.1:8765/ ，在页面密码框输入 API Key 后才能查询

# 06 评测：验证集调参，测试集报指标
python3 06_评测/evaluate.py --split test
python3 06_评测/evaluate.py --suite multihop --split all
python3 06_评测/evaluate.py --verify
python3 06_评测/evaluate.py --split test --reproduce

# 确定性检查
python3 -m unittest discover -s tests -v
```

## 数据流

```
cities15000.txt ──pick_cities.py──> cities_1000.csv
cities_1000.csv ──fetch_pois.py──> data/pois/<geonameid>.json + crawl_log.jsonl
data/pois/*.json ──make_index.py──> index.json（城市×词项 计数）
index.json ──build_matrix.py──> counts.npz / matrix_tfidf.npz / matrix_tfdf.npz / vocab.json
matrix_* ──retrieve.py──> top-10 + 理由 + logs/queries.jsonl
matrix_* + llm.py ──enhance.py / two_hop.py──> 融合查询 + 两跳结果 + logs/runs.jsonl
全部 ──evaluate.py──> results/metrics_*.json / report_*.md
```

## 结果摘要（测试集）

调参只在 validation 上做：BM25 `k1=1.2, b=0.5`，增强融合 `alpha=0.25`。

| 组 | 系统 | 主指标 | 备注 |
|---|---|---:|---|
| 留一标签（n=482） | TF-IDF | hidden_mrr 0.741 | 主模型 |
| 留一标签 | 二值余弦 | hidden_mrr 0.741 | 与 TF-IDF 几乎持平 |
| 留一标签 | BM25 | hidden_mrr 0.899 | 显著优于 TF-IDF（Holm p<0.05） |
| 人工 profile（n=15） | TF-IDF | P@10 0.960 | 国家为硬约束 |
| 人工 profile | BM25 | P@10 1.000 | |
| 人工 profile | 规则增强+融合 | P@10 0.967 | 与基线持平 |
| 人工 profile | 仅 NL 翻译 | P@10 0.900 | 规则回退，显著低于基线 |
| 多跳（n=20，all） | 条件拼接 | gold 0.00 / 条件满足 0.030 | 条件不保证被满足 |
| 多跳 | 前 30 窄化 | gold 0.00 / 条件满足 0.100 | 候选池太窄，缺口 9.0 |
| 多跳 | 放宽/条件优先 | gold 0.60 / 条件满足 0.565 | 两跳真正起作用 |

完整表格与失败归因见 [`06_评测/results/report_test.md`](06_评测/results/report_test.md) 与 [`06_评测/results/report_all.md`](06_评测/results/report_all.md)。

## 设计选择

- **词项**：只保留八类标签；值做小写、去括号、拆分 `;`/`,`/`/`、非 ASCII 丢弃，再按抓取查询收窄值白名单。`index.json` 原始 2760 个词项，规范化后 1154 个，`df≥5` 后 277 个。
- **矩阵**：`tf=1+ln(count)`，`idf=ln((N+1)/(df+1))+1`，行向量 L2 归一化；另存 `tfdf=(1+ln(count))·ln(1+df)` 供聚类用（`03` 暂未做聚类，只落盘）。
- **检索**：余弦相似度，不是 BM25；同分按城市名再按 geonameid，保证可复现。BM25 作为对照与参数扫描，不替代主模型。
- **理由**：取余弦点积里贡献最大的 3 个共同词项，给出 `doc_weight × query_weight = product`，可直接手算核对。
- **增强**：模型只产出候选词项；Python 校验词表、截断权重到 1/2/3、去重、限 8 个。融合在向量层做 `normalize(q_orig + α·q_exp)`。
- **两跳**：第一跳 top-30；窄化后不足 10 条时，用邻居高权重词项放宽，仍不足则退回「条件优先」全表扫描再按原查询重排。
- **评测**：留一标签排除源城市，避免「查询是文档子集」的平凡命中；profile 的国家过滤对所有系统一致；多跳条件在检索前校验源城市满足。

## 代码来源

- 03/04/05/06 的矩阵、余弦、两跳、评测与报告为项目内实现，公式以课程课件为准。
- 05 的 LLM 客户端沿用 `LLM_IR_System_Assignment/assignment/llm_lab.py` 的 OpenAI 兼容请求形状、超时与安全错误处理；提示词、词表校验、融合、缓存和 synthetic 标记按 DestiMatch 重写。
- 没有直接复用 L21 的 BM25/reader：项目主模型是 TF-IDF 余弦，proposal 明确要求与 BM25 区分；BM25 只作为 06 的对照与参数扫描。

## 目录说明

- `destimatch/`：共享包。`corpus.py`（矩阵/IO）、`query.py`（查询向量）、`retrieval.py`（排序/理由/BM25）、`llm.py`（客户端/缓存）、`enhance.py`（提示词/校验/规则）、`hop.py`（两跳）、`metrics.py`、`evaluate.py`。
- `07_界面/`：本地 UI。复用作业 `serve_app.py` 的 loopback + nonce + `POST /ask` 骨架，页面与接口改为城市检索；见 [07_界面/README.md](07_界面/README.md)。
- 每个阶段目录下有自己的 `README.md`，写公式、输入输出与复现命令。
- `06_评测/queries/` 是人工 profile 与多跳查询的冻结输入；改它们会让指标不可比。

## 已知限制

- OSM 覆盖偏欧洲/北美，部分城市只有 1–5 个保留词项；`natural=waterfall` 等旅行词项因 `df<5` 被截掉，属于覆盖度缺失。
- 数量不等于质量：`historic=bomb_crater`、`historic=naval` 等高频噪声会制造相似性，报告里单列为失败类型。
- 规则增强不是模型输出：05/06 CLI 里都标 `synthetic=true`；07 UI 不走向规则回退，必须在页面输入 key，模型失败会直接报错。
- 多跳条件很严时，满足条件的城市可能不足 10 条，`shortfall` 就是这一缺口的均值；报告不把缺口藏起来。

## 环境

Python 3.12 + numpy；不依赖 scipy。代码只使用标准库和 numpy。模型调用是 OpenAI 兼容的 HTTPS Chat Completions。

- **07 UI**：API Key 在页面密码框输入，不写进代码、配置、日志、缓存、localStorage 或 URL；服务端不回显。
- **05/06 CLI**：可用 `DESTIMATCH_LLM_KEY` / `DEEPSEEK_API_KEY`，也可以 `--provider offline`；代码里没有默认 key。

`05_增强与多跳/llm_config.json` 只放 endpoint、模型名和生成参数，不放密钥；仓库中没有硬编码的 API Key。
