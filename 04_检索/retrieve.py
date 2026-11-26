#!/usr/bin/env python3
"""04 基线检索：余弦打分、排序、理由、查询日志。

用法：
    python3 04_检索/retrieve.py --city "Venice"
    python3 04_检索/retrieve.py --prefs "tourism=museum:3,natural=beach:2"
    python3 04_检索/retrieve.py --prefs "..." --model binary
    python3 04_检索/retrieve.py --prefs "..." --model bm25 --k1 1.2 --b 0.75
    python3 04_检索/retrieve.py --city "Venice" --json --no-log
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from destimatch import config  # noqa: E402
from destimatch import corpus as corpus_io  # noqa: E402
from destimatch import query as query_lib  # noqa: E402
from destimatch import retrieval  # noqa: E402


def query_summary(corpus, prefs: dict[str, float], query: np.ndarray, limit: int = 8) -> list[dict]:
    order = np.argsort(-query)
    out = []
    for j in order:
        if query[int(j)] <= 0 or len(out) >= limit:
            break
        term = corpus.vocab[int(j)]
        out.append(
            {
                "term": term,
                "weight": round(float(query[int(j)]), 4),
                "input": round(float(prefs.get(term, 0.0)), 3),
                "df": int(corpus.df[int(j)]),
            }
        )
    return out


def log_record(record: dict) -> None:
    config.QUERY_LOG.parent.mkdir(parents=True, exist_ok=True)
    with config.QUERY_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_pretty(record: dict) -> None:
    print("=" * 78)
    print(f"DestiMatch · 04 检索 · {record['model']}")
    print("=" * 78)
    print(f"输入      {record['input']}")
    print(f"查询词项  {len(record['prefs'])} 个")
    for item in record["query_terms"][:8]:
        print(f"          {item['term']:<34} 输入 {item['input']:>6.2f}  "
              f"权重 {item['weight']:.4f}  df {item['df']}")
    if record["excluded"]:
        print(f"排除自身  {record['excluded'][0]['name']} ({record['excluded'][0]['geonameid']})")
    print()
    print(f"  {'#':>2}  {'城市':<26} {'国家':>4} {'分数':>8}  主要共同词项")
    print("  " + "-" * 74)
    for hit in record["hits"]:
        reason = "; ".join(
            f"{r['term']} {r['doc_weight']:.2f}×{r['query_weight']:.2f}={r['product']:.3f}"
            for r in hit["reasons"][:2]
        )
        print(f"  {hit['rank']:>2}  {hit['name']:<26} {hit['country']:>4} "
              f"{hit['score']:>8.4f}  {reason}")
    print()
    print(f"耗时 {record['elapsed_ms']:.1f} ms · 词表 {record['params']['n_terms']} 项 · "
          f"矩阵 {record['params']['n_cities']}×{record['params']['n_terms']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="DestiMatch 基线检索")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--city", help="城市名或 geonameid；会排除该城自身")
    source.add_argument("--prefs", help="偏好，如 tourism=museum:3,natural=beach:2")
    parser.add_argument("--k", type=int, default=config.TOP_K, help="返回条数")
    parser.add_argument("--model", choices=("tfidf", "binary", "bm25"), default="tfidf")
    parser.add_argument("--k1", type=float, default=1.2, help="BM25 k1")
    parser.add_argument("--b", type=float, default=0.75, help="BM25 b")
    parser.add_argument("--reasons", type=int, default=3, help="每条结果展示几个共同词项")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON")
    parser.add_argument("--no-log", action="store_true", help="不写 04/logs/queries.jsonl")
    args = parser.parse_args()

    if args.k < 1 or args.k > 100:
        parser.error("--k 必须在 1–100")
    if not 0 <= args.reasons <= 10:
        parser.error("--reasons 必须在 0–10")

    try:
        corpus = corpus_io.load()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2

    started = time.perf_counter()
    excluded: list[dict] = []
    try:
        if args.city:
            city_index = corpus_io.find_city(corpus, args.city)
            prefs = query_lib.prefs_from_city(corpus, city_index)
            query = query_lib.city_vector(corpus, city_index)
            excluded = [
                {
                    "index": city_index,
                    "geonameid": corpus.city_ids[city_index],
                    "name": corpus.names[city_index],
                }
            ]
            input_text = f"city:{corpus_io.city_label(corpus, city_index)}"
            source_kind = "city"
            exclude_indices = [city_index]
        else:
            prefs = query_lib.parse_prefs(args.prefs, corpus)
            query = query_lib.tfidf_vector(prefs, corpus)
            input_text = args.prefs
            source_kind = "prefs"
            exclude_indices = []

        if args.model == "tfidf":
            hits, _ = retrieval.search_tfidf(corpus, query, args.k, exclude_indices)
        elif args.model == "binary":
            binary_query = query_lib.binary_vector(prefs, corpus)
            hits, _ = retrieval.search_binary(corpus, binary_query, args.k, exclude_indices)
        else:
            hits, _ = retrieval.search_bm25(
                corpus, prefs, args.k, exclude_indices, k1=args.k1, b=args.b
            )
        # 理由按 TF-IDF 分项解释；二值/BM25 的命中仍展示 TF-IDF 共同词项。
        retrieval.attach_reasons(corpus, query, hits, args.reasons)
    except ValueError as error:
        print(f"查询失败：{error}", file=sys.stderr)
        return 2

    elapsed_ms = (time.perf_counter() - started) * 1000
    record = {
        "input": input_text,
        "source": source_kind,
        "model": args.model,
        "k": args.k,
        "prefs": {t: round(float(w), 3) for t, w in prefs.items()},
        "query_terms": query_summary(corpus, prefs, query),
        "excluded": excluded,
        "hits": hits,
        "elapsed_ms": round(elapsed_ms, 2),
        "params": {
            **corpus.params,
            "k1": args.k1 if args.model == "bm25" else None,
            "b": args.b if args.model == "bm25" else None,
            "matrix_sha256": corpus.meta.get("matrix_tfidf_sha256", "")[:16],
        },
    }
    path = config.QUERY_LOG
    record["log"] = str(path)
    if not args.no_log:
        log_record(record)

    if args.json:
        print(json.dumps(record, ensure_ascii=False, indent=1))
    else:
        print_pretty(record)
        if not args.no_log:
            print(f"\n日志已追加：{path}")
    return 0 if record["hits"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
