#!/usr/bin/env python3
"""05b 两跳：候选池 → 条件窄化 / 放宽 / 条件拼接对照 / 链式漂移。

用法：
    python3 05_增强与多跳/two_hop.py --prefs "tourism=museum:3,natural=beach:2" \
        --condition country=IT --condition natural=beach>=5 --mode all

    python3 05_增强与多跳/two_hop.py --city "Venice" \
        --condition country=IT --condition historic=castle>=3 --mode narrow

    python3 05_增强与多跳/two_hop.py --query "Italian city with beaches and castles" \
        --condition country=IT --condition natural=beach>=5 --mode relax
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from destimatch import config  # noqa: E402
from destimatch import corpus as corpus_io  # noqa: E402
from destimatch import enhance as enhance_lib  # noqa: E402
from destimatch import hop as hop_lib  # noqa: E402
from destimatch import query as query_lib  # noqa: E402


def print_hits(title: str, hits: list[dict], show_condition: bool = False) -> None:
    print(f"\n{title}")
    print(f"  {'#':>2}  {'城市':<24} {'国家':>4} {'分数':>8}  {'首跳':>4}  {'条件':>4}")
    print("  " + "-" * 64)
    for hit in hits:
        mark = "✓" if hit.get("condition_match") else "✗"
        first = hit.get("first_hop_rank", "-")
        print(f"  {hit['rank']:>2}  {hit['name']:<24} {hit['country']:>4} "
              f"{hit['score']:>8.4f}  {first!s:>4}  {mark:>4}")


def main() -> int:
    parser = argparse.ArgumentParser(description="DestiMatch L18 两跳")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prefs", help="结构化词项")
    source.add_argument("--city", help="城市名或 geonameid；排除自身")
    source.add_argument("--query", help="自然语言请求；会先做 L15 增强")
    parser.add_argument("--condition", action="append", default=[], help="可重复，如 country=IT")
    parser.add_argument("--mode", choices=("narrow", "relax", "baseline", "chain", "all"), default="all")
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--provider", choices=("auto", "llm", "offline"), default="auto")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if not args.condition:
        parser.error("两跳至少需要一个 --condition，例如 country=IT 或 natural=beach>=5")

    corpus = corpus_io.load()
    started = time.perf_counter()
    excluded: list[int] = []
    enhancement = None

    if args.city:
        index = corpus_io.find_city(corpus, args.city)
        prefs = query_lib.prefs_from_city(corpus, index)
        excluded = [index]
        label = f"city:{corpus_io.city_label(corpus, index)}"
    elif args.prefs:
        prefs = query_lib.parse_prefs(args.prefs, corpus)
        label = f"prefs:{args.prefs}"
    else:
        explicit = {
            match.group(1): 1.0
            for match in re.finditer(r"([a-z_]+=[a-z0-9_]+)", args.query.lower())
            if match.group(1) in corpus.term_index
        }
        enhancement = enhance_lib.run_enhancement(
            corpus,
            query=args.query,
            original_prefs=explicit or None,
            mode="structured" if explicit else "natural",
            provider=args.provider,
            alpha=args.alpha,
            use_cache=not args.no_cache,
        )
        prefs = enhancement["fused_terms"]
        label = f"query:{args.query}"

    try:
        conditions = hop_lib.parse_conditions(args.condition, corpus)
    except ValueError as error:
        print(f"条件解析失败：{error}", file=sys.stderr)
        return 2

    try:
        result = hop_lib.run_hop(corpus, prefs, conditions, args.mode, args.k, exclude=excluded)
    except ValueError as error:
        print(f"两跳失败：{error}", file=sys.stderr)
        return 2

    elapsed_ms = (time.perf_counter() - started) * 1000
    result.update(
        {
            "type": "two_hop",
            "input": label,
            "mode": args.mode,
            "elapsed_ms": round(elapsed_ms, 2),
            "enhancement": (
                {k: v for k, v in enhancement.items() if k not in ("query_vector",)}
                if enhancement
                else None
            ),
        }
    )

    config.ENHANCE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with config.ENHANCE_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False) + "\n")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0

    print("=" * 78)
    print("DestiMatch · 05b 两跳（L18）")
    print("=" * 78)
    print(f"输入        {label}")
    print(f"条件        {result['conditions_text']}")
    print(f"第一跳池    {result['pool_size']} 条（TF-IDF 前 {config.POOL_K}）")
    if enhancement:
        flag = "  [synthetic]" if enhancement["synthetic"] else ""
        print(f"增强        {enhancement['provider']}{flag}  "
              f"扩展 {len(enhancement['expanded_terms'])} 项  alpha={enhancement['alpha']}")
    print("池前 5：")
    for hit in result["pool_top"]:
        print(f"  {hit['rank']:>2}  {hit['name']:<24} {hit['country']:>4} {hit['score']:.4f}")

    if "narrow" in result:
        section = result["narrow"]
        print_hits(
            f"窄化：池内满足条件 {section['matched_in_pool']} 条，返回 {len(section['hits'])} 条"
            f"（缺口 {section['shortfall']}）",
            section["hits"],
        )
    if "relax" in result:
        section = result["relax"]
        expanded = ", ".join(section.get("expanded_terms", {})) or "(none)"
        print_hits(
            f"放宽：池内满足 {section['matched_in_pool']} 条，扩展词项 {expanded}，"
            f"返回 {len(section['hits'])} 条（缺口 {section['shortfall']}）"
            + (f" · {section.get('note', '')}" if section.get("note") else ""),
            section["hits"],
        )
    if "baseline" in result:
        section = result["baseline"]
        print_hits(
            f"对照：条件直接拼进查询，命中 {section['satisfied']}/{len(section['hits'])} 条满足条件",
            section["hits"],
        )
    if "chain" in result:
        section = result["chain"]
        print(f"\n链式跳：漂移 {section['drift']:.3f}")
        for stage in section["stages"]:
            print(f"  hop {stage['hop']}  jaccard={stage['jaccard_with_previous']:.3f}  "
                  f"top1={stage['hits'][0]['name'] if stage['hits'] else '-'}")
            print(f"        查询词项 {', '.join(stage['query_terms'][:8])}"
                  f"{' …' if len(stage['query_terms']) > 8 else ''}")

    print(f"\n耗时 {elapsed_ms:.1f} ms · 日志 {config.ENHANCE_LOG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
