#!/usr/bin/env python3
"""05a 查询增强：自然语言/结构化 → 词项 → 校验 → 融合 → 检索。

用法：
    python3 05_增强与多跳/enhance.py --query "romantic Italian city with museums and beaches"
    python3 05_增强与多跳/enhance.py --prefs "tourism=museum:3" --query "add beaches"
    python3 05_增强与多跳/enhance.py --query "..." --provider offline
    python3 05_增强与多跳/enhance.py --clear-cache

有 DESTIMATCH_LLM_KEY / DEEPSEEK_API_KEY 时默认调用模型；否则显式退回
规则增强，并在输出与日志里标 synthetic=true。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from destimatch import config  # noqa: E402
from destimatch import corpus as corpus_io  # noqa: E402
from destimatch import enhance as enhance_lib  # noqa: E402
from destimatch import query as query_lib  # noqa: E402
from destimatch import retrieval  # noqa: E402
from destimatch.llm import Cache  # noqa: E402


def explicit_terms(text: str, corpus) -> dict[str, float]:
    found = {}
    for match in re.finditer(r"([a-z_]+=[a-z0-9_]+)", text.lower()):
        term = match.group(1)
        if term in corpus.term_index:
            found[term] = 1.0
    return found


def top_query_terms(corpus, vector: np.ndarray, limit: int = 10) -> list[dict]:
    order = np.argsort(-vector)
    out = []
    for j in order:
        if vector[int(j)] <= 0 or len(out) >= limit:
            break
        out.append(
            {
                "term": corpus.vocab[int(j)],
                "weight": round(float(vector[int(j)]), 4),
                "df": int(corpus.df[int(j)]),
            }
        )
    return out


def print_record(record: dict, hits: list[dict]) -> None:
    print("=" * 78)
    print("DestiMatch · 05a 查询增强（L15）")
    print("=" * 78)
    flag = "  [synthetic: 规则结果，不是模型输出]" if record["synthetic"] else ""
    print(f"provider        {record['provider']}{flag}")
    print(f"mode            {record['mode']}   alpha={record['alpha']}   "
          f"cache={'hit' if record['cached'] else 'miss'}")
    print(f"query           {record['query']}")
    if record["original_terms"]:
        print("原始词项        " + ", ".join(f"{t}:{w:g}" for t, w in record["original_terms"].items()))
    if record["expanded_terms"]:
        print("扩展词项        " + ", ".join(f"{t}:{w}" for t, w in record["expanded_terms"].items()))
    else:
        print("扩展词项        (none)")
    if record["dropped"]:
        print(f"被丢弃          {record['dropped']}")
    if record["invalid_json"]:
        print("解析            JSON 解析失败，已尝试正则兜底")
    if record["fallback_reason"]:
        print(f"回退原因        {record['fallback_reason']}")
    print()
    print("融合后查询权重前 10：")
    for item in record["query_terms"]:
        print(f"  {item['term']:<34} {item['weight']:.4f}  df {item['df']}")
    print()
    print(f"  {'#':>2}  {'城市':<26} {'国家':>4} {'分数':>8}  主要共同词项")
    print("  " + "-" * 74)
    for hit in hits:
        reason = "; ".join(
            f"{r['term']} {r['doc_weight']:.2f}×{r['query_weight']:.2f}={r['product']:.3f}"
            for r in hit["reasons"][:2]
        )
        print(f"  {hit['rank']:>2}  {hit['name']:<26} {hit['country']:>4} "
              f"{hit['score']:>8.4f}  {reason}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="DestiMatch L15 查询增强")
    parser.add_argument("--query", help="自然语言请求")
    parser.add_argument("--prefs", help="结构化词项，如 tourism=museum:3,natural=beach:2")
    parser.add_argument("--mode", choices=("natural", "structured"), help="默认按是否给 prefs 推断")
    parser.add_argument("--provider", choices=("auto", "llm", "offline"), default="auto")
    parser.add_argument("--alpha", type=float, default=0.5, help="扩展项融合系数")
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--clear-cache", action="store_true", help="清空增强缓存后继续")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    cache = Cache(config.ENHANCE_CACHE)
    if args.clear_cache:
        count = cache.clear()
        print(f"已清空 {count} 条增强缓存")
        if not args.query and not args.prefs:
            return 0

    if not args.query and not args.prefs:
        parser.error("至少给 --query 或 --prefs")

    corpus = corpus_io.load()
    started = time.perf_counter()

    original: dict[str, float] = {}
    if args.prefs:
        original = query_lib.parse_prefs(args.prefs, corpus)
    if args.query:
        explicit = explicit_terms(args.query, corpus)
        for term, weight in explicit.items():
            original.setdefault(term, weight)
        query_text = args.query
    else:
        query_text = "selected terms: " + ", ".join(sorted(original))

    mode = args.mode or ("structured" if args.prefs else "natural")
    provider = {"auto": "auto", "llm": "llm", "offline": "offline"}[args.provider]

    try:
        record = enhance_lib.run_enhancement(
            corpus,
            query=query_text,
            original_prefs=original or None,
            mode=mode,
            provider=provider,
            alpha=args.alpha,
            use_cache=not args.no_cache,
        )
    except ValueError as error:
        print(f"增强失败：{error}", file=sys.stderr)
        return 2

    hits, _ = retrieval.search_tfidf(corpus, record["query_vector"], args.k)
    retrieval.attach_reasons(corpus, record["query_vector"], hits, 3)
    elapsed_ms = (time.perf_counter() - started) * 1000
    record["query_terms"] = top_query_terms(corpus, record["query_vector"])
    record["hits"] = hits
    record["elapsed_ms"] = round(elapsed_ms, 2)
    record.pop("query_vector", None)

    config.ENHANCE_LOG.parent.mkdir(parents=True, exist_ok=True)
    log_payload = dict(record)
    # 日志里保留提示词和原始响应，但不重复写 277 维向量。
    log_payload["type"] = "enhance"
    with config.ENHANCE_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(log_payload, ensure_ascii=False) + "\n")

    if args.json:
        print(json.dumps(log_payload, ensure_ascii=False, indent=1))
    else:
        print_record(record, hits)
        print(f"耗时 {elapsed_ms:.1f} ms · 日志 {config.ENHANCE_LOG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
