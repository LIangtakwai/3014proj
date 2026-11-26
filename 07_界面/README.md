# 07 本地界面

复用作业 `LLM_IR_System_Assignment/assignment/serve_app.py` 的本地 UI 骨架：

- `127.0.0.1` loopback + 随机 session nonce；
- 浏览器只发 `query / mode / country / condition / api_key`；
- 一个本地 `ThreadingHTTPServer`，一次处理一个请求；
- 内存 TTL 缓存（默认 300 秒）；只缓存不调用模型的查询。

页面与接口改成 DestiMatch 的城市检索：标题、按钮、状态、结果卡片、请求记录都重新命名；不再显示 L21 的 “Evidence Desk”，也不再渲染文档段落。

## 启动

```bash
python3 07_界面/serve_app.py --port 8765
# DestiMatch UI: http://127.0.0.1:8765/
```

当前已在 `http://127.0.0.1:8765/` 起了一个本地实例；关掉终端或 Ctrl+C 即停止。

## API Key 规则

**页面里必须输入 API Key 才能查询。** 输入框是 `type="password"`，只显示圆点。

- 不写进代码、`llm_config.json`、日志、缓存、`localStorage`、cookie 或 URL；
- 每次查询通过本地 loopback 的 `POST /ask` 发给 Python 进程，进程用完即弃；
- 服务端不会把 key 回显到响应/请求记录里；
- 自然语言查询用这个 key 调模型；结构化城市/词项查询不调用模型，但仍要求 key 非空（前后端都校验）；
- **没有规则回退**：自然语言查询如果 key 无效或模型失败，页面直接显示错误，不会偷偷用 offline-rules 返回结果。

> 注意：key 在“浏览器内存 → 本机 loopback HTTP → Python 进程”这一段是可见的；这不是公网 HTTPS 部署，别把页面暴露到局域网/公网。

## 页面

### 普通检索

![普通检索](<ui-ordinary.png>)

输入城市名、词项偏好或自然语言：

- `Venice` → 04 的城市查询，排除 Venice 自身；
- `tourism=museum:3,natural=beach:2` → 04 的偏好查询；
- `romantic city with museums and beaches` → L15 模型增强，再走 04。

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
| 必须有 key 才能生成 | 必须有 key 才能查询；key 从页面输入，不写盘 |
| `getpass` / 环境变量拿 key | 页面密码框输入，服务端不回显 |
| 缓存 REVIEW 响应 | 缓存不调用模型的结构化查询；自然语言不缓存 |

保留的部分是 shell 层面的：loopback 绑定、`secrets` nonce、`POST /ask` 只接受固定字段、请求大小上限、`Cache-Control: no-store`、每请求一把锁。

## 接口

`POST /ask`，需要页面里的 `X-Session` 头：

```json
{
  "query": "Venice",
  "mode": "ordinary",
  "country": "",
  "condition": "",
  "api_key": "<用户输入，必填>"
}
```

多步：

```json
{
  "query": "tourism=museum:3,natural=beach:2",
  "mode": "multistep",
  "country": "IT",
  "condition": "natural=beach>=5",
  "api_key": "<用户输入，必填>"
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

错误用 400（参数/条件解析/模型失败）或 403（nonce 不匹配），不会把异常堆栈或 key 回显到浏览器。

## 缓存

- 城市名 / `key=value` 结构化查询：结果缓存 300 秒，缓存键只含查询、模式、条件、矩阵指纹、提示词版本；不含 key。
- 自然语言查询：**不缓存**（`cache=BYPASS`），每次都真的用当前输入的 key 调模型，避免用缓存绕过 key 校验。

## 已知限制

- 普通模式的城市名只做**精确**匹配；要强制按城市查，写 `city:Venice`。长自然语言不会被误判成 “Mexico City” 这类包含 city 的名字。
- 多步模式的“条件优先”回退会返回所有满足条件的城市，再按原查询重排；条件太严时不足 10 条，缺口如实显示。
- 结构化查询不调用模型，所以任意非空 key 都能跑；只有自然语言查询会真正验证 key。
- 没有 `DESTIMATCH_LLM_KEY` 的 CLI 规则回退仍然存在，但 **UI 不使用它**：UI 只认页面里输入的 key。
