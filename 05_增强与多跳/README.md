# 05 增强与多跳

两部分，可整体关闭：

- **L15 查询增强**：把自然语言/结构化查询变成词表内词项，校验后与原查询融合；
- **L18 两跳**：先取候选池，再按可机检条件窄化；不足 10 条时放宽，并保留「条件拼接」与「链式漂移」两个对照。

## 05a 查询增强

LLM 客户端沿用 L21 `llm_lab.py` 的 OpenAI 兼容请求与安全错误处理方式；提示词、词表校验、融合和缓存按 DestiMatch 重写。

```bash
python3 05_增强与多跳/enhance.py --query "romantic Italian city with museums and beaches"
python3 05_增强与多跳/enhance.py --prefs "tourism=museum:3" --query "add beaches"
python3 05_增强与多跳/enhance.py --query "..." --provider offline
python3 05_增强与多跳/enhance.py --clear-cache
```

### 有 key / 无 key（CLI）

```bash
export DESTIMATCH_LLM_KEY=...     # 或 DEEPSEEK_API_KEY
```

- 有 key：默认走 `05_增强与多跳/llm_config.json` 里的 OpenAI 兼容 endpoint，`temperature=0`、`stream=false`；
- 无 key：`--provider auto` 自动退回 `offline-rules`，输出和日志都标 `synthetic=true`，不会把规则结果冒充成模型输出；
- `--provider llm` 在没有 key 时直接报错，不静默回退。

密钥只从环境变量读，不写进仓库；`llm_config.json` 只放 endpoint、模型名、token 参数和 `extra_body`。

**07 UI 不走这一节**：页面必须输入 key，自然语言查询失败会直接报错，不会回退到 `offline-rules`；key 不写盘、不回显。

### 提示词与校验

提示词版本 `destimatch-enhance-v1`，要求模型只返回：

```json
{"terms": [{"term": "tourism=museum", "weight": 2}]}
```

Python 侧强制：

- 词项必须在 03 词表内（大小写/空格归一化后再查）；不在词表 → 丢弃并计入 `dropped[].reason="not_in_vocab"`；
- 权重截断到 1/2/3 三档；
- 最多 8 个，去重，按权重降序；
- JSON 解析失败 → 记录 `invalid_json=true`，用正则兜底；仍无有效词项 → 退回规则增强，并写 `fallback_reason`。

### 融合

```
q_orig = 原查询的 TF-IDF 向量
q_exp  = 扩展词项的 TF-IDF 向量
q      = normalize(q_orig + α · q_exp)
```

α 默认 0.5，06 在 validation 上选（本次选出 0.25）。融合在向量层完成，最后仍用 04 的余弦检索；文档矩阵完全不动。

### 缓存

- 目录：`05_增强与多跳/cache/enhance/<sha256>.json`；
- 键包含：提示词版本、provider、模型名、查询文本、mode、矩阵指纹、词项数；
- 命中时记录 `cached=true`，不重复请求；
- `--no-cache` 跳过读写，`--clear-cache` 清空。

### 日志

追加到 `05_增强与多跳/logs/runs.jsonl`，每条含：查询、provider、mode、alpha、原始词项、扩展词项、被丢弃词项、融合后 top 词项、提示词 messages、原始 response、缓存键、命中与否、耗时、top-10。

`response` 可能为空（规则增强），这是有意的：记录要能区分真实模型输出和 synthetic。

## 05b 两跳

```bash
# 条件里的 > 必须加引号，否则 shell 会当成重定向
python3 05_增强与多跳/two_hop.py \
  --prefs "tourism=museum:3,natural=beach:2,historic=castle:2" \
  --condition country=IT --condition "natural=beach>=5" --mode all
```

也支持城市或自然语言入口：

```bash
python3 05_增强与多跳/two_hop.py --city "Venice" \
  --condition country=IT --condition "historic=castle>=3" --mode narrow

python3 05_增强与多跳/two_hop.py --query "Italian city with beaches and castles" \
  --condition country=IT --condition "natural=beach>=5" --mode relax
```

### 条件语法

| 写法 | 含义 |
|---|---|
| `country=IT` | 国家代码等于 IT（大小写不敏感） |
| `natural=beach>=5` | 该词项的计数至少 5 |
| `tourism=museum>10` | 大于 10 |
| `population<=500000` | 人口条件 |
| `pois>=1000` | POI 总数条件 |

多个条件用重复 `--condition` 或逗号分隔；词项必须在词表内，国家代码必须在语料中出现。

### 四种模式

| 模式 | 做法 | 输出 |
|---|---|---|
| `narrow` | 第一跳 TF-IDF top-30，按条件过滤，保留前 10 | `matched_in_pool`、`shortfall` |
| `relax` | 过滤不足 10 条：用候选池邻居高权重词项扩展查询再检索；仍不足则退回「条件优先」全表扫描，再按原查询重排 | `expanded_terms`、`source=condition-first`、`shortfall` |
| `baseline` | 把条件词项直接拼进查询，不强制过滤 | `satisfied`（top-10 中真正满足条件的条数） |
| `chain` | 每一跳用上一跳 top-1 的两个词项扩展，记录 Jaccard 与漂移 | `stages`、`drift` |

`relax` 的条件优先回退是必要的：条件城市可能在海滩数量上不占优，根本进不了「条件词项」的前 200；全表只有 996 行，直接扫描更可靠。

### 示例

```bash
python3 05_增强与多跳/two_hop.py \
  --prefs "tourism=museum:3,natural=beach:2,historic=castle:2" \
  --condition country=IT --condition "natural=beach>=5" --mode relax
```

首跳 top-30 全是全球海滩城市，意大利城市一个都没有；`narrow` 返回 0；`relax` 的条件优先回退返回 9 座满足 `country=IT + beach>=5` 的意大利城市（Palermo、Naples、Bari、Catania、Genoa、Trieste、Venice、Milan、Pisa）。这 9 条不是「更相关」，而是「先满足硬条件，再按原查询排序」；缺口 1 条如实保留。

## 与 06 的关系

- 06 默认用 `offline-rules` 做增强，保证评测可重复；真实模型结果需要单独跑并在报告中标注；
- 06 的两跳查询只给 3 个通用 `base_terms`，不把整座城市的指纹交给第一跳，因此 `narrow` 经常缺口很大、`relax` 才有效——这是有意的压力测试；
- 05 的日志和 06 的 per-query 记录可以互相对照，但不要混用「单次查询」与「批量评测」的耗时。

## 已知限制

- 规则增强只覆盖常见旅行词；`waterfall` 这类词项不在词表，规则也补不回来。
- 模型可能返回词表外词项；当前策略是丢弃并计数，不自动猜最近邻，避免把幻觉洗白。
- 两跳的 `narrow` 在第一跳池不含条件城市时会全空；这是方法本身的限制，不是 bug，`relax` 是配套的兜底。
- 条件太严时满足条件的城市不足 10 条，`shortfall` 如实报告，不用不满足条件的城市填满。
