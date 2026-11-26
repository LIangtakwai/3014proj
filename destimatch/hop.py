"""L18 两跳：先取候选池，再按可机检条件“窄化”或“放宽”。

条件示例：
    country=IT
    natural=beach>=5
    tourism=museum>10
    population<=500000

窄化：在 TF-IDF 前 30 名里过滤条件，保留前 10。
放宽：过滤后不足 10 条时，用候选池邻居的高权重词项扩展查询再检索，回填后仍过条件。
对照：把条件拼进查询直接检索；链式跳：用上一跳 top-1 的词项继续扩展，观察漂移。
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Mapping

import numpy as np

from . import config
from .corpus import Corpus
from .query import tfidf_vector
from .retrieval import city_top_terms, jaccard, search_tfidf


def _resolve_shorthand_term(token: str, corpus: Corpus) -> str | None:
    token = token.strip().lower()
    if "=" in token:
        return token if token in corpus.term_index else None
    matches = sorted(t for t in corpus.vocab if t.split("=", 1)[1] == token)
    return matches[0] if len(matches) == 1 else None


def parse_conditions(items: Iterable[str] | str | None, corpus: Corpus) -> list[dict]:
    """把命令行条件解析成可机检的字典列表。"""
    if not items:
        return []
    if isinstance(items, str):
        items = [items]
    conditions: list[dict] = []
    for raw in items:
        for chunk in re.split(r"[;,]", raw):
            chunk = chunk.strip()
            if not chunk:
                continue
            match = re.fullmatch(r"country\s*[:=]\s*([A-Za-z]{2})", chunk)
            if match:
                code = match.group(1).upper()
                if code not in set(corpus.countries):
                    raise ValueError(f"条件里的国家代码 {code} 不在语料中")
                conditions.append({"kind": "country", "value": code})
                continue
            match = re.fullmatch(
                r"population\s*(<=|>=|<|>)\s*(\d+)", chunk, flags=re.IGNORECASE
            )
            if match:
                conditions.append(
                    {"kind": "population", "op": match.group(1), "value": int(match.group(2))}
                )
                continue
            match = re.fullmatch(r"pois\s*(<=|>=|<|>)\s*(\d+)", chunk, flags=re.IGNORECASE)
            if match:
                conditions.append(
                    {"kind": "pois", "op": match.group(1), "value": int(match.group(2))}
                )
                continue
            match = re.fullmatch(
                r"([a-z_]+=[a-z0-9_]+)\s*(>=|>|=)\s*(\d+)", chunk, flags=re.IGNORECASE
            )
            if match:
                term = _resolve_shorthand_term(match.group(1), corpus)
                if term is None:
                    raise ValueError(f"条件词项不在词表内：{match.group(1)}")
                conditions.append(
                    {"kind": "term", "term": term, "min_count": int(match.group(3))}
                )
                continue
            raise ValueError(
                f"无法解析条件：{chunk}；支持 country=IT、natural=beach>=5、population<=500000"
            )
    return conditions


def describe_conditions(conditions: list[dict]) -> str:
    parts = []
    for condition in conditions:
        if condition["kind"] == "country":
            parts.append(f"country={condition['value']}")
        elif condition["kind"] == "term":
            parts.append(f"{condition['term']}>={condition['min_count']}")
        else:
            parts.append(f"{condition['kind']}{condition['op']}{condition['value']}")
    return ", ".join(parts) if parts else "(none)"


def matches(corpus: Corpus, index: int, conditions: list[dict]) -> bool:
    for condition in conditions:
        kind = condition["kind"]
        if kind == "country":
            if corpus.countries[index] != condition["value"]:
                return False
        elif kind == "term":
            j = corpus.term_index.get(condition["term"])
            if j is None or corpus.counts[index, j] < condition["min_count"]:
                return False
        elif kind in ("population", "pois"):
            value = corpus.populations[index] if kind == "population" else corpus.pois[index]
            op = condition["op"]
            target = condition["value"]
            if op == "<=" and not value <= target:
                return False
            if op == ">=" and not value >= target:
                return False
            if op == "<" and not value < target:
                return False
            if op == ">" and not value > target:
                return False
    return True


def _annotate(corpus: Corpus, hits: list[dict], conditions: list[dict]) -> list[dict]:
    for hit in hits:
        hit["condition_match"] = matches(corpus, hit["index"], conditions)
    return hits


def first_hop(
    corpus: Corpus, query: np.ndarray, k: int = config.POOL_K, exclude: Iterable[int] = ()
) -> list[dict]:
    hits, _ = search_tfidf(corpus, query, k, exclude)
    for hit in hits:
        hit["first_hop_rank"] = hit["rank"]
    return hits


def narrow(
    corpus: Corpus,
    query: np.ndarray,
    conditions: list[dict],
    pool: list[dict] | None = None,
    k: int = config.TOP_K,
) -> dict:
    pool = pool if pool is not None else first_hop(corpus, query)
    filtered = [hit for hit in pool if matches(corpus, hit["index"], conditions)]
    hits = [dict(hit) for hit in filtered[:k]]
    for rank, hit in enumerate(hits, 1):
        hit["rank"] = rank
        hit["condition_match"] = True
    return {
        "method": "narrow",
        "pool_size": len(pool),
        "matched_in_pool": len(filtered),
        "hits": hits,
        "shortfall": max(0, k - len(hits)),
    }


def relax(
    corpus: Corpus,
    query: np.ndarray,
    conditions: list[dict],
    pool: list[dict] | None = None,
    k: int = config.TOP_K,
    beta: float = 0.4,
    prefs: Mapping[str, float] | None = None,
    exclude: Iterable[int] = (),
) -> dict:
    pool = pool if pool is not None else first_hop(corpus, query)
    filtered = [hit for hit in pool if matches(corpus, hit["index"], conditions)]
    if len(filtered) >= k:
        hits = []
        for rank, hit in enumerate(filtered[:k], 1):
            item = dict(hit)
            item["rank"] = rank
            item["condition_match"] = True
            hits.append(item)
        return {
            "method": "relax",
            "expanded_terms": [],
            "pool_size": len(pool),
            "matched_in_pool": len(filtered),
            "hits": hits,
            "shortfall": 0,
            "note": "候选池已满足 10 条，无需放宽",
        }

    query_terms = {corpus.vocab[j] for j in np.nonzero(query)[0]}
    candidates = filtered if filtered else pool
    term_counts: Counter = Counter()
    for hit in candidates[:10]:
        for term in city_top_terms(corpus, hit["index"], 2, exclude=query_terms):
            term_counts[term] += 1
    expanded_terms = {term: float(count) for term, count in term_counts.most_common(3)}

    if expanded_terms:
        q_exp = tfidf_vector(expanded_terms, corpus)
        q2 = query + beta * q_exp
        q2 = q2 / max(float(np.linalg.norm(q2)), 1e-9)
    else:
        q2 = query

    wide, _ = search_tfidf(corpus, q2, max(config.POOL_K * 2, k * 3))
    seen: set[int] = set()
    hits: list[dict] = []
    for hit in filtered:
        if hit["index"] in seen:
            continue
        item = dict(hit)
        item["rank"] = len(hits) + 1
        item["condition_match"] = True
        item["refilled"] = False
        hits.append(item)
        seen.add(hit["index"])
        if len(hits) >= k:
            break
    for hit in wide:
        if len(hits) >= k:
            break
        if hit["index"] in seen or not matches(corpus, hit["index"], conditions):
            continue
        item = dict(hit)
        item["rank"] = len(hits) + 1
        item["condition_match"] = True
        item["refilled"] = True
        hits.append(item)
        seen.add(hit["index"])

    note = "过滤不足，按邻居高权重词项扩展后回填" if expanded_terms else "过滤不足且无扩展词项"
    source = "relaxed"
    if not hits:
        # 候选池里一条都不满足条件时，扩展词项也救不回来。
        # 改为“条件优先”：先找满足条件的城市，再按原查询相似度重排。
        blocked = set(exclude)
        # 全表扫描只有 996 行，比“先检索条件词项再取前 N”更可靠：
        # 条件城市可能在海滩数量上不占优，根本进不了条件词项的前 200。
        candidate_indices = [
            i for i in range(corpus.n_cities)
            if i not in blocked and matches(corpus, i, conditions)
        ]
        scores = corpus.tfidf[candidate_indices] @ query if candidate_indices else np.array([])
        order = sorted(
            range(len(candidate_indices)),
            key=lambda pos: (-float(scores[pos]), corpus.names[candidate_indices[pos]].casefold()),
        )[:k]
        hits = []
        for rank, pos in enumerate(order, 1):
            i = candidate_indices[pos]
            hits.append(
                {
                    "rank": rank,
                    "index": i,
                    "geonameid": corpus.city_ids[i],
                    "name": corpus.names[i],
                    "country": corpus.countries[i],
                    "population": corpus.populations[i],
                    "pois": corpus.pois[i],
                    "score": round(float(scores[pos]), 6),
                    "condition_match": True,
                    "refilled": True,
                    "first_hop_rank": None,
                }
            )
        if hits:
            note = "候选池无匹配；改走条件优先检索，再按原查询重排"
            source = "condition-first"

    return {
        "method": "relax",
        "expanded_terms": expanded_terms,
        "pool_size": len(pool),
        "matched_in_pool": len(filtered),
        "hits": hits,
        "shortfall": max(0, k - len(hits)),
        "note": note,
        "source": source,
    }


def baseline_conditions(
    corpus: Corpus,
    prefs: Mapping[str, float],
    conditions: list[dict],
    k: int = config.TOP_K,
    exclude: Iterable[int] = (),
) -> dict:
    """把条件直接拼成一个查询；不保证结果真的满足条件。"""
    augmented = dict(prefs)
    added = {}
    for condition in conditions:
        if condition["kind"] == "term":
            weight = 3.0 if condition["min_count"] >= 5 else 2.0
            term = condition["term"]
            if term not in augmented:
                augmented[term] = weight
                added[term] = weight
    query = tfidf_vector(augmented, corpus)
    hits, _ = search_tfidf(corpus, query, k, exclude)
    _annotate(corpus, hits, conditions)
    return {
        "method": "baseline-all-conditions",
        "added_terms": added,
        "hits": hits,
        "satisfied": sum(1 for hit in hits if hit["condition_match"]),
        "shortfall": 0,
    }


def chain(
    corpus: Corpus,
    prefs: Mapping[str, float],
    k: int = config.TOP_K,
    hops: int = 2,
    gamma: float = 0.5,
    exclude: Iterable[int] = (),
) -> dict:
    """链式跳：每一跳用上一跳 top-1 的高权重词项扩展，观察查询漂移。"""
    current = dict(prefs)
    query = tfidf_vector(current, corpus)
    stages = []
    previous_ids: list[str] = []
    for step in range(hops + 1):
        hits, _ = search_tfidf(corpus, query, k, exclude)
        ids = [hit["geonameid"] for hit in hits]
        stage = {
            "hop": step,
            "query_terms": sorted(current),
            "hits": hits,
            "top_ids": ids,
            "jaccard_with_previous": round(jaccard(previous_ids, ids), 4) if previous_ids else 1.0,
        }
        stages.append(stage)
        if step == hops or not hits:
            break
        anchor = hits[0]
        new_terms = city_top_terms(corpus, anchor["index"], 2, exclude=current)
        if not new_terms:
            break
        for term in new_terms:
            current[term] = 1.0
        q_exp = tfidf_vector({term: 1.0 for term in new_terms}, corpus)
        query = query + gamma * q_exp
        query = query / max(float(np.linalg.norm(query)), 1e-9)
        previous_ids = ids
    return {
        "method": "chain",
        "stages": stages,
        "drift": round(1.0 - stages[-1]["jaccard_with_previous"], 4) if len(stages) > 1 else 0.0,
    }


def run_hop(
    corpus: Corpus,
    prefs: Mapping[str, float],
    conditions: list[dict],
    mode: str = "all",
    k: int = config.TOP_K,
    exclude: Iterable[int] = (),
) -> dict:
    query = tfidf_vector(prefs, corpus)
    pool = first_hop(corpus, query, exclude=exclude)
    result = {
        "prefs": {term: round(float(weight), 3) for term, weight in prefs.items()},
        "conditions": conditions,
        "conditions_text": describe_conditions(conditions),
        "pool_size": len(pool),
        "pool_top": pool[:5],
    }
    if mode in ("narrow", "all"):
        result["narrow"] = narrow(corpus, query, conditions, pool, k)
    if mode in ("relax", "all"):
        result["relax"] = relax(
            corpus, query, conditions, pool, k, prefs=prefs, exclude=exclude
        )
    if mode in ("baseline", "all"):
        result["baseline"] = baseline_conditions(corpus, prefs, conditions, k, exclude)
    if mode in ("chain", "all"):
        result["chain"] = chain(corpus, prefs, k, exclude=exclude)
    return result
