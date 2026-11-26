# 07 本地界面

直接复用作业 `LLM_IR_System_Assignment/assignment/serve_app.py` 的本地 UI 骨架：

- `127.0.0.1` loopback + 随机 session nonce；
- 浏览器只发 `query / mode / country / condition`，不接触 API key；
- 一个本地 `ThreadingHTTPServer`，一次处理一个请求；
- 内存 TTL 缓存（默认 300 秒），缓存键含查询、模式、条件、矩阵指纹、提示词版本和模型。

页面与接口改成 DestiMatch 的城市检索：标题、按钮、状态、结果卡片、请求记录都重新命名；不再显示 L21 的 “Evidence Desk”，也不再渲染文档段落。

## 启动

```bash
python3 07_界面/serve_app.py --port 8765
# DestiMatch UI: http://127.0.0.1:8765/
```

当前已在 `http://127.0.0.1:8765/` 起了一个本地实例；关掉终端或 Ctrl+C 即停止。

## 页面

### 普通检索

![普通检索](<ui-ordinary.png>)

输入城市名、词项偏好或自然语言：

- `Venice` → 04 的城市查询，排除 Venice 自身；
- `tourism=museum:3,natural=beach:2` → 04 的偏好查询；
- `romantic city with museums and beaches` → L15 规则/LLM 增强，再走 04。

结果卡片显示排名、城市/国家、人口/POI 数、余弦分数，以及贡献最大的 3 个共同词项：

```
historic=tomb 0.179 × 0.209 = 0.037
```

这是实际参与余弦点积的分项，不是事后编的解释。

### 多步检索

![多步检索](<ui-multistep.png>)

多步模式至少给一个条件：

- 国家：`IT`；
- 附加条件：`natural=beach>=5`（页面里直接写 `>=`，不需要 shell 引号）。

执行 `hop.run_hop(..., mode="all")`：首跳 top-30 → 窄化 → 不足 10 条时放宽；放宽仍无匹配则退回「条件优先」全表扫描。页面显示：

- 首选城市、两跳返回条数、窄化在池内命中的条数、缺口；
- 是否退回条件优先；
- 每个候选是否满足条件。

## 与作业 UI 的差异

| 作业 `serve_app.py` | DestiMatch |
|---|---|
| 标题 `L21 · Evidence Desk` | `DestiMatch` |
| 问句 → L21 reader → answer + 文档段落 | 城市/偏好/自然语言 → TF-IDF/两跳 → 城市卡片 |
| `sources` 是 51 个 L21 chunk | `sources` 是 996 座城市的 top-10 |
| 必须有 API key 才能生成 | 普通检索不需要 key；多步的自然语言部分可选 LLM |
| 缓存 REVIEW 响应 | 缓存成功检索（含规则增强），不缓存错误/无结果 |

保留的部分是 shell 层面的：loopback 绑定、`secrets` nonce、`POST /ask` 只接受固定字段、请求大小上限、`Cache-Control: no-store`、每请求一把锁。

## 接口

`POST /ask`，需要页面里的 `X-Session` 头：

```json
{
  "query": "Venice",
  "mode": "ordinary",
  "country": "",
  "condition": ""
}
```

多步：

```json
{
  "query": "tourism=museum:3,natural=beach:2",
  "mode": "multistep",
  "country": "IT",
  "condition": "natural=beach>=5"
}
```

返回：

```json
{
  "status": "OK",
  "mode": "multistep",
  "provider": "two-hop",
  "synthetic": false,
  "answer": "...",
  "sources": [{"rank": 1, "name": "Palermo", "country": "IT", "score": 0.1847, "reasons": []}],
  "detail": {"conditions_text": "country=IT, natural=beach>=5", "narrow": {}, "relax": {}},
  "cache": "MISS",
  "latency_s": 0.003
}
```

错误用 400（参数/条件解析）或 403（nonce 不匹配），不会把异常堆栈或 key 回显到浏览器。

## 已知限制

- 普通模式的城市名只做**精确**匹配；要强制按城市查，写 `city:Venice`。长自然语言不会被误判成 “Mexico City” 这类包含 city 的名字。
- 多步模式的“条件优先”回退会返回所有满足条件的城市，再按原查询重排；条件太严时不足 10 条，缺口如实显示。
- 没有 `DESTIMATCH_LLM_KEY` 时，自然语言部分走 `offline-rules`，页面会标“规则结果”；接上 key 后才会走真实模型。
