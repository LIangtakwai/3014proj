#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from destimatch import config
from destimatch import corpus as corpus_io
from destimatch import enhance as enhance_lib
from destimatch import hop as hop_lib
from destimatch import query as query_lib
from destimatch import retrieval

PROMPT_VERSION = enhance_lib.PROMPT_VERSION
CACHE_TTL = 300.0
MAX_QUERY = 240

HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DestiMatch · 城市相似度检索</title>
<style>
:root{--ink:#183449;--navy:#16365d;--blue:#5c8dae;--paper:#f3f6f8;--line:#d7e0e6;--warn:#9a4428}
*{box-sizing:border-box}body{font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;color:var(--ink);background:linear-gradient(180deg,#eef4f7 0,#f7f9fa 260px)}
main{max-width:980px;margin:0 auto;padding:38px 22px 64px}
h1{font-size:38px;letter-spacing:-.04em;margin:0 0 4px}
.sub{color:#546677;margin:0 0 26px}
.card{background:#fff;border:1px solid var(--line);border-left:5px solid var(--blue);border-radius:10px;padding:18px 20px;margin:14px 0;box-shadow:0 4px 14px rgba(24,52,73,.04)}
form{display:grid;grid-template-columns:1fr 150px;gap:10px}
input,select,button{font:inherit;padding:12px 14px;border:1px solid #c7d3db;border-radius:8px;background:#fff;color:var(--ink)}
input:focus,select:focus{outline:2px solid #9dc0d5;border-color:transparent}
button{background:var(--navy);color:#fff;border:0;cursor:pointer;font-weight:600}
button:disabled{opacity:.55;cursor:wait}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin-top:10px}
.row label{font-size:13px;color:#546677}
#extra{display:none;grid-column:1/-1;border-top:1px dashed var(--line);padding-top:12px;margin-top:4px}
#extra .fields{display:grid;grid-template-columns:130px 1fr;gap:10px}
.keyrow{grid-column:1/-1;display:flex;gap:12px;align-items:center;margin-top:2px}
.keyrow input{flex:1;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:.02em}
.keyhint{font-size:12px;color:#6b7e8c;white-space:nowrap}
#status{font-size:14px;color:#546677;min-height:22px;margin:8px 0 0}
#status.err{color:#a22c2c}
.answer{font-size:20px;line-height:1.45;margin:0}
.meta{color:#546677;font-size:13px;margin-top:12px}
.tag{display:inline-block;padding:2px 8px;border-radius:999px;background:#e8f0f5;color:#2d5b7c;font-size:12px;margin-left:6px;vertical-align:1px}
.tag.warn{background:#f8ece7;color:var(--warn)}
.city{display:grid;grid-template-columns:34px 1fr auto;gap:12px;align-items:start}
.rank{font-size:13px;color:#6b7e8c;padding-top:5px;text-align:right}
.city h3{margin:0;font-size:19px}
.city .country{font-size:12px;color:#6b7e8c;font-weight:500;margin-left:6px}
.score{font-variant-numeric:tabular-nums;font-weight:700;color:var(--navy)}
.reasons{grid-column:2/-1;margin:6px 0 0;padding:0;list-style:none;color:#3d5566;font-size:13.5px}
.reasons li{margin:2px 0}
.reasons code{background:#f2f6f8;padding:1px 5px;border-radius:4px}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 0}
.chip{border:1px solid #c7d3db;background:#fff;border-radius:999px;padding:5px 11px;font-size:13px;cursor:pointer;color:#2d5b7c}
.chip:hover{background:#eef6fa}
pre{white-space:pre-wrap;word-break:break-word;font-size:12.5px;background:#f7fafb;border:1px solid var(--line);border-radius:8px;padding:14px;max-height:360px;overflow:auto}
h2{font-size:20px;margin:26px 0 6px}
small,.hint{color:#6b7e8c}
@media(max-width:620px){form{grid-template-columns:1fr}h1{font-size:31px}.city{grid-template-columns:26px 1fr}.score{grid-column:2}}
</style></head><body><main>
<h1>DestiMatch</h1>
<p class="sub">用 OpenStreetMap 的设施构成找相似城市：输入城市名、词项偏好或一句自然语言，查看 top-10 与排序理由。</p>

<form id="form">
  <input id="q" autocomplete="off" maxlength="240" aria-label="城市名、偏好或自然语言"
         placeholder="Venice  ·  tourism=museum:3,natural=beach:2  ·  romantic city with museums">
  <select id="mode" aria-label="检索模式">
    <option value="ordinary">普通检索</option>
    <option value="multistep">多步检索</option>
  </select>
  <div class="keyrow">
    <input id="key" type="password" maxlength="200" autocomplete="new-password"
           spellcheck="false" placeholder="API Key（隐藏，仅本次页面）" aria-label="API Key">
    <span class="keyhint">必填 · 不写入磁盘/日志</span>
  </div>
  <div id="extra">
    <div class="fields">
      <input id="country" maxlength="2" placeholder="国家，如 IT" aria-label="国家代码">
      <input id="condition" maxlength="120" placeholder="附加条件，如 natural=beach>=5" aria-label="附加条件">
    </div>
    <p class="hint" style="margin:8px 0 0">多步模式至少给一个条件；条件里的 <code>&gt;=</code> 不要写成 shell 重定向。</p>
  </div>
  <div class="row" style="grid-column:1/-1">
    <button id="go" type="submit">检索</button>
    <span class="hint">本地页面 · key 仅本次请求 · 一次一个请求</span>
  </div>
</form>
<div class="chips" id="examples">
  <button class="chip" type="button" data-q="Venice" data-mode="ordinary">Venice</button>
  <button class="chip" type="button" data-q="tourism=museum:3,natural=beach:2" data-mode="ordinary">博物馆 + 海滩</button>
  <button class="chip" type="button" data-q="romantic Italian city with museums and beaches" data-mode="ordinary">自然语言</button>
  <button class="chip" type="button" data-q="tourism=museum:3,natural=beach:2" data-mode="multistep" data-country="IT" data-condition="natural=beach&gt;=5">意大利 + 海滩≥5（多步）</button>
</div>
<div id="status">就绪。</div>

<section class="card" id="answer-card">
  <h2 style="margin:0 0 10px">检索结论</h2>
  <p id="answer" class="answer">结果会显示在这里。</p>
  <div id="meta" class="meta"></div>
</section>

<h2>候选城市</h2>
<div id="sources"></div>

<details class="card"><summary>请求记录</summary><pre id="record">{}</pre></details>
</main>
<script>
const $ = x => document.getElementById(x);
const extra = $('extra');
function syncMode(){ extra.style.display = $('mode').value === 'multistep' ? 'block' : 'none'; }
$('mode').addEventListener('change', syncMode); syncMode();
for (const chip of document.querySelectorAll('.chip')) {
  chip.addEventListener('click', () => {
    $('q').value = chip.dataset.q;
    $('mode').value = chip.dataset.mode;
    $('country').value = chip.dataset.country || '';
    $('condition').value = chip.dataset.condition || '';
    syncMode();
    $('form').requestSubmit();
  });
}
function esc(s){ return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
$('form').onsubmit = async e => {
  e.preventDefault();
  $('go').disabled = true;
  $('status').className = '';
  $('status').textContent = '正在检索…';
  try {
    const apiKey = $('key').value.trim();
    if (!apiKey) {
      $('status').className = 'err';
      $('status').textContent = '请先在页面输入 API Key（只保存在当前页面）';
      $('key').focus();
      $('go').disabled = false;
      return;
    }
    const body = {
      query: $('q').value,
      mode: $('mode').value,
      country: $('country').value,
      condition: $('condition').value,
      api_key: apiKey
    };
    const r = await fetch('/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json', 'X-Session': 'NONCE'},
      body: JSON.stringify(body)
    });
    const d = await r.json();
    if (!r.ok) throw Error(d.error || '请求失败');

    $('status').textContent = d.status + ' · ' + d.mode + ' · cache ' + d.cache + ' · ' + d.latency_s + ' s';
    $('answer').textContent = d.answer || '';
    const tags = [];
    const kindLabel = {city: '城市查询', prefs: '词项偏好', natural: '自然语言'}[d.detail && d.detail.input_kind];
    if (kindLabel) tags.push(kindLabel);
    if (d.provider) tags.push(d.provider);
    if (d.synthetic) tags.push('规则结果');
    if (d.detail && d.detail.conditions_text) tags.push(d.detail.conditions_text);
    $('meta').innerHTML = tags.map(t => '<span class="tag' + (t === '规则结果' ? ' warn' : '') + '">' + esc(t) + '</span>').join(' ');

    $('sources').replaceChildren();
    for (const s of (d.sources || [])) {
      const art = document.createElement('article');
      art.className = 'card city';
      const reasons = (s.reasons || []).map(x =>
        '<li><code>' + esc(x.term) + '</code> ' + Number(x.doc_weight).toFixed(3) + ' × ' +
        Number(x.query_weight).toFixed(3) + ' = ' + Number(x.product).toFixed(3) + '</li>').join('');
      const cond = s.condition_match ? '<span class="tag">满足条件</span>' : '';
      art.innerHTML =
        '<div class="rank">' + s.rank + '</div>' +
        '<div><h3>' + esc(s.name) + '<span class="country">' + esc(s.country) + '</span>' + cond + '</h3>' +
        '<div class="meta">' + Number(s.population).toLocaleString() + ' 人 · ' + Number(s.pois).toLocaleString() + ' 个 POI</div>' +
        (reasons ? '<ul class="reasons">' + reasons + '</ul>' : '') + '</div>' +
        '<div class="score">' + Number(s.score).toFixed(4) + '</div>';
      $('sources').append(art);
    }
    if (!(d.sources || []).length) {
      const p = document.createElement('p');
      p.className = 'card'; p.textContent = '没有正分数候选；换一个城市或词项再试。';
      $('sources').append(p);
    }
    $('record').textContent = JSON.stringify(d, null, 2);
  } catch (err) {
    $('status').className = 'err';
    $('status').textContent = 'ERROR: ' + err.message;
  } finally {
    $('go').disabled = false;
  }
};
</script></body></html>'''

@dataclass
class CacheEntry:
    """缓存条目。"""
    value: dict
    created_s: float

class MemoryCache:
    """TTL 内存缓存。"""

    def __init__(self, ttl: float = CACHE_TTL):
        """初始化。"""
        self.ttl = ttl
        self.entries: dict[str, CacheEntry] = {}

    def get(self, key: str, now: float) -> tuple[dict | None, str]:
        """读缓存。"""
        entry = self.entries.get(key)
        if entry is None:
            return None, "MISS"
        if not 0 <= now - entry.created_s < self.ttl:
            del self.entries[key]
            return None, "EXPIRED"
        return entry.value, "HIT"

    def put(self, key: str, value: dict, now: float) -> None:
        """写缓存。"""
        self.entries[key] = CacheEntry(value, now)

    def clear(self) -> None:
        """清空缓存。"""
        self.entries.clear()

class UIEngine:
    """UI 检索引擎。"""
    def __init__(self, corpus, ttl: float = CACHE_TTL):
        """初始化。"""
        self.corpus = corpus
        self.cache = MemoryCache(ttl)
        self.lock = threading.Lock()
        self.history: list[dict] = []
        self.matrix_hash = corpus.meta.get("matrix_tfidf_sha256", "")

    def _key(self, payload: dict) -> str:
        """生成缓存键。"""
        descriptor = {
            "query": payload["query"].strip(),
            "mode": payload["mode"],
            "country": payload.get("country", "").upper(),
            "condition": payload.get("condition", "").strip(),
            "matrix": self.matrix_hash,
            "prompt": PROMPT_VERSION,
        }
        return hashlib.sha256(
            json.dumps(descriptor, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    def query(self, payload: dict, api_key_text: str | None = None) -> dict:
        """处理查询。"""
        if not isinstance(payload, dict):
            raise ValueError("请求必须是 JSON 对象")
        key_text = (api_key_text or "").strip()
        if not key_text:
            raise ValueError("请先在页面输入 API Key")
        if len(key_text) > 200:
            raise ValueError("API Key 过长")
        query = payload.get("query")
        if not isinstance(query, str) or not 1 <= len(query.strip()) <= MAX_QUERY:
            raise ValueError(f"查询必须为 1–{MAX_QUERY} 个字符")
        mode = payload.get("mode", "ordinary")
        if mode not in ("ordinary", "multistep"):
            raise ValueError("mode 必须是 ordinary 或 multistep")
        country = payload.get("country", "")
        condition = payload.get("condition", "")
        if country and (not isinstance(country, str) or len(country.strip()) > 2):
            raise ValueError("国家代码最多 2 个字母")
        if condition and (not isinstance(condition, str) or len(condition.strip()) > 120):
            raise ValueError("附加条件最多 120 个字符")

        normalized = {
            "query": query.strip(),
            "mode": mode,
            "country": (country or "").strip().upper(),
            "condition": (condition or "").strip(),
        }
        needs_llm = self._needs_llm(normalized["query"])
        with self.lock:
            start = time.perf_counter()
            key = self._key(normalized)
            cache_status = "BYPASS"
            if not needs_llm:
                cached, cache_status = self.cache.get(key, start)
                if cached is not None:
                    out = dict(cached, cache="HIT", latency_s=0.0)
                    self.history.append(out)
                    return out

            if mode == "ordinary":
                out = self._ordinary(normalized, key_text)
            else:
                out = self._multistep(normalized, key_text)
            out["cache"] = cache_status
            out["latency_s"] = round(time.perf_counter() - start, 3)
            if not needs_llm and out["status"] in ("OK", "RULE_ENHANCED"):
                self.cache.put(key, dict(out), time.perf_counter())
            self.history.append(out)
            return out

    def _needs_llm(self, query: str) -> bool:
        """判断是否需要模型。"""
        if self._exact_city(query) is not None:
            return False
        if any(ch in query for ch in "=:;,"):
            query_lib.parse_prefs(query, self.corpus)
            return False
        if " " not in query.strip():
            try:
                query_lib.parse_prefs(query, self.corpus)
                return False
            except ValueError:
                return True
        return True

    def _ordinary(self, payload: dict, api_key_text: str) -> dict:
        """普通检索。"""
        corpus = self.corpus
        query = payload["query"]
        excluded: list[int] = []
        enhancement = None
        input_kind = "prefs"

        city_index = self._exact_city(query)
        if city_index is not None:
            prefs = query_lib.prefs_from_city(corpus, city_index)
            query_vector = query_lib.city_vector(corpus, city_index)
            excluded = [city_index]
            input_kind = "city"
        else:
            prefs = None
            if any(ch in query for ch in "=:;,"):

                prefs = query_lib.parse_prefs(query, corpus)
            elif " " not in query.strip():
                try:
                    prefs = query_lib.parse_prefs(query, corpus)
                except ValueError:
                    prefs = None
            if prefs is not None:
                query_vector = query_lib.tfidf_vector(prefs, corpus)
                input_kind = "prefs"
            else:
                enhancement = enhance_lib.run_enhancement(
                    corpus,
                    query=query,
                    original_prefs=None,
                    mode="natural",
                    provider="llm",
                    alpha=0.5,
                    use_cache=False,
                    api_key_value=api_key_text,
                    allow_fallback=False,
                )
                prefs = enhancement["fused_terms"]
                query_vector = enhancement["query_vector"]
                input_kind = "natural"

        hits, _ = retrieval.search_tfidf(corpus, query_vector, config.TOP_K, excluded)
        retrieval.attach_reasons(corpus, query_vector, hits, 3)
        if hits:
            first = hits[0]
            answer = (
                f"最相似的是 {first['name']}（{first['country']}），"
                f"余弦分数 {first['score']:.4f}。"
            )
            if excluded:
                answer += f" 已排除查询城市 {corpus.names[excluded[0]]} 自身。"
            if enhancement and enhancement.get("synthetic"):
                answer += " 自然语言部分由规则增强完成，结果标记为 synthetic。"
        else:
            answer = "没有找到正分数候选；请换一个城市名或词项。"

        detail = {
            "input_kind": input_kind,
            "excluded": [{"name": corpus.names[i], "geonameid": corpus.city_ids[i]} for i in excluded],
            "prefs": {term: round(float(weight), 3) for term, weight in (prefs or {}).items()},
            "top_k": config.TOP_K,
        }
        if enhancement is not None:
            detail["enhancement"] = {
                "provider": enhancement["provider"],
                "synthetic": enhancement["synthetic"],
                "expanded_terms": enhancement["expanded_terms"],
                "dropped": enhancement["dropped"],
                "alpha": enhancement["alpha"],
                "cached": enhancement["cached"],
            }
        return {
            "query": payload["query"],
            "mode": "ordinary",
            "status": "RULE_ENHANCED" if (enhancement and enhancement.get("synthetic")) else ("OK" if hits else "NO_HITS"),
            "answer": answer,
            "sources": hits,
            "detail": detail,
            "provider": enhancement["provider"] if enhancement else "tfidf",
            "synthetic": bool(enhancement and enhancement.get("synthetic")),
        }

    def _multistep(self, payload: dict, api_key_text: str) -> dict:
        """多步检索。"""
        corpus = self.corpus
        query = payload["query"]
        conditions_text = []
        if payload["country"]:
            conditions_text.append(f"country={payload['country']}")
        if payload["condition"]:
            conditions_text.append(payload["condition"])
        if not conditions_text:
            raise ValueError("多步模式至少给一个条件：国家或附加条件")
        conditions = hop_lib.parse_conditions(conditions_text, corpus)

        excluded: list[int] = []
        enhancement = None
        city_index = self._exact_city(query)
        if city_index is not None:
            prefs = query_lib.prefs_from_city(corpus, city_index)
            base_vector = query_lib.city_vector(corpus, city_index)
            excluded = [city_index]
            input_kind = "city"
        else:
            prefs = None
            if any(ch in query for ch in "=:;,"):
                prefs = query_lib.parse_prefs(query, corpus)
            elif " " not in query.strip():
                try:
                    prefs = query_lib.parse_prefs(query, corpus)
                except ValueError:
                    prefs = None
            if prefs is None:
                enhancement = enhance_lib.run_enhancement(
                    corpus,
                    query=query,
                    original_prefs=None,
                    mode="natural",
                    provider="llm",
                    alpha=0.5,
                    use_cache=False,
                    api_key_value=api_key_text,
                    allow_fallback=False,
                )
                prefs = enhancement["fused_terms"]
                base_vector = enhancement["query_vector"]
                input_kind = "natural"
            else:
                base_vector = query_lib.tfidf_vector(prefs, corpus)
                input_kind = "prefs"

        result = hop_lib.run_hop(corpus, prefs, conditions, mode="all", k=config.TOP_K, exclude=excluded)
        narrow = result.get("narrow", {})
        relax = result.get("relax", {})
        baseline = result.get("baseline", {})
        chain = result.get("chain", {})
        chosen = relax.get("hits") or narrow.get("hits") or []
        for hit in chosen:
            hit["condition_match"] = True
        retrieval.attach_reasons(corpus, base_vector, chosen, 3)

        if chosen:
            first = chosen[0]
            answer = (
                f"满足 {result['conditions_text']} 的城市中，首选 {first['name']}（{first['country']}）。"
                f" 两跳放宽返回 {len(chosen)} 条，窄化在首跳池命中 {narrow.get('matched_in_pool', 0)} 条，"
                f"缺口 {relax.get('shortfall', 0)}。"
            )
            if relax.get("source") == "condition-first":
                answer += " 候选池没有匹配，已退回条件优先检索。"
        else:
            answer = f"没有找到同时满足 {result['conditions_text']} 的正分数城市。"

        detail = {
            "input_kind": input_kind,
            "excluded": [{"name": corpus.names[i], "geonameid": corpus.city_ids[i]} for i in excluded],
            "conditions": result["conditions"],
            "conditions_text": result["conditions_text"],
            "pool_size": result["pool_size"],
            "narrow": {
                "matched_in_pool": narrow.get("matched_in_pool", 0),
                "shortfall": narrow.get("shortfall", 0),
                "n": len(narrow.get("hits", [])),
            },
            "relax": {
                "matched_in_pool": relax.get("matched_in_pool", 0),
                "shortfall": relax.get("shortfall", 0),
                "expanded_terms": relax.get("expanded_terms", {}),
                "note": relax.get("note", ""),
                "source": relax.get("source", ""),
                "n": len(relax.get("hits", [])),
            },
            "baseline": {"satisfied": baseline.get("satisfied", 0), "n": len(baseline.get("hits", []))},
            "chain": {"drift": chain.get("drift", 0.0)},
        }
        if enhancement is not None:
            detail["enhancement"] = {
                "provider": enhancement["provider"],
                "synthetic": enhancement["synthetic"],
                "expanded_terms": enhancement["expanded_terms"],
                "dropped": enhancement["dropped"],
                "alpha": enhancement["alpha"],
                "cached": enhancement["cached"],
            }
        return {
            "query": payload["query"],
            "mode": "multistep",
            "status": "RULE_ENHANCED" if (enhancement and enhancement.get("synthetic")) else ("OK" if chosen else "NO_HITS"),
            "answer": answer,
            "sources": chosen,
            "detail": detail,
            "provider": enhancement["provider"] if enhancement else "two-hop",
            "synthetic": bool(enhancement and enhancement.get("synthetic")),
        }

    def _exact_city(self, query: str) -> int | None:
        """精确匹配城市。"""
        q = query.strip()
        if q.lower().startswith("city:"):
            q = q[5:].strip()
        if q.isdigit():
            try:
                return corpus_io.find_city(self.corpus, q)
            except ValueError:
                return None
        matches = self.corpus.name_index.get(q.casefold())
        if not matches:
            return None
        return max(matches, key=lambda i: self.corpus.populations[i])

def start_server(engine: UIEngine, port: int = 8765):
    """启动服务。"""
    nonce = secrets.token_hex(24)
    page = HTML.replace("NONCE", nonce)

    class Handler(BaseHTTPRequestHandler):
        """HTTP 请求处理器。"""
        def log_message(self, *args):
            """关闭访问日志。"""
            pass

        def send(self, status, data, kind="application/json"):
            """发送响应。"""
            body = data.encode() if isinstance(data, str) else json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            """处理 GET。"""
            if self.path != "/":
                return self.send(404, {"error": "Unknown route"})
            self.send(200, page, "text/html")

        def do_POST(self):
            """处理 POST。"""
            if self.path != "/ask":
                return self.send(404, {"error": "Unknown route"})
            if self.headers.get("X-Session") != nonce:
                return self.send(403, {"error": "Reload the local page."})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    raise ValueError("Request size rejected")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Only a JSON object is accepted")
                allowed = {"query", "mode", "country", "condition", "api_key"}
                if set(data) - allowed:
                    raise ValueError("Unknown field in request")
                api_key = data.get("api_key")
                if not isinstance(api_key, str) or not api_key.strip():
                    raise ValueError("请先在页面输入 API Key")
                if len(api_key) > 200:
                    raise ValueError("API Key 过长")
                payload = {k: v for k, v in data.items() if k != "api_key"}
                result = engine.query(payload, api_key)
            except (ValueError, TypeError) as error:
                return self.send(400, {"error": str(error)})
            except Exception:
                return self.send(500, {"error": "Local request failed. Inspect the terminal."})
            self.send(200, result)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"DestiMatch UI: http://127.0.0.1:{server.server_address[1]}/")
    print("Only loopback; the API key never reaches the browser.")
    return server

def main() -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="DestiMatch 本地 UI")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ttl", type=float, default=CACHE_TTL, help="内存缓存秒数")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port 必须在 1–65535")
    try:
        corpus = corpus_io.load()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2
    engine = UIEngine(corpus, ttl=args.ttl)
    server = start_server(engine, args.port)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.shutdown()
        server.server_close()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
