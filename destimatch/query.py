"""查询解析与查询向量。

查询有两种来源：
- 一座城市：直接取该城的计数向量；
- 一组偏好：``tourism=museum:3, natural=beach:2``。

两者都走与文档矩阵完全相同的 TF-IDF 公式和同一份 idf，再做 L2 归一化。
"""
from __future__ import annotations

import difflib
import json
import math
import re
from typing import Iterable, Mapping

import numpy as np

from .corpus import Corpus

_WEIGHT = re.compile(r"^(?P<term>[^:]+?)\s*:\s*(?P<weight>[0-9]*\.?[0-9]+)$")


def _resolve_shorthand(token: str, vocab: Iterable[str]) -> str:
    """把 ``museum`` 这样的值补成唯一词项 ``tourism=museum``。"""
    token = token.strip().lower()
    if "=" in token:
        return token
    matches = sorted(t for t in vocab if t.split("=", 1)[1] == token)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"“{token}”对应多个词项：{', '.join(matches[:8])}；请写 key=value")
    raise ValueError(f"“{token}”不在词表中")


def parse_prefs(text: str, corpus: Corpus) -> dict[str, float]:
    """解析偏好串；也接受 JSON 对象。

    词项必须在词表内，权重截断到 (0, 100]；重复词项取较大权重。
    """
    text = text.strip()
    if not text:
        raise ValueError("偏好为空")
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"JSON 解析失败：{error.msg}") from None
        if not isinstance(payload, dict) or not payload:
            raise ValueError("偏好 JSON 必须是非空对象")
        items = [(str(k), v) for k, v in payload.items()]
    else:
        chunks = [c for c in re.split(r"[;,]", text) if c.strip()]
        items = []
        for chunk in chunks:
            match = _WEIGHT.match(chunk.strip())
            if match:
                items.append((match.group("term"), float(match.group("weight"))))
            else:
                items.append((chunk.strip(), 1.0))

    prefs: dict[str, float] = {}
    unknown: list[str] = []
    for raw_term, raw_weight in items:
        term = _resolve_shorthand(raw_term, corpus.vocab)
        if term not in corpus.term_index:
            unknown.append(term)
            continue
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError):
            raise ValueError(f"权重不是数字：{raw_term}:{raw_weight}") from None
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"权重必须为正数：{raw_term}:{raw_weight}")
        weight = min(weight, 100.0)
        prefs[term] = max(prefs.get(term, 0.0), weight)

    if unknown:
        suggestions = []
        for term in unknown[:3]:
            close = difflib.get_close_matches(term, corpus.vocab, n=3, cutoff=0.6)
            suggestions.extend(close)
        hint = f"；相近词项：{', '.join(dict.fromkeys(suggestions))}" if suggestions else ""
        raise ValueError(f"词项不在词表内：{', '.join(unknown)}{hint}")
    if not prefs:
        raise ValueError("偏好里没有有效词项")
    return prefs


def tfidf_vector(prefs: Mapping[str, float], corpus: Corpus) -> np.ndarray:
    """把 ``term -> 数量/权重`` 变成与文档同公式的归一化查询向量。"""
    query = np.zeros(corpus.n_terms, dtype=np.float32)
    for term, weight in prefs.items():
        j = corpus.term_index.get(term)
        if j is None:
            continue
        tf = 1.0 + math.log(float(weight))
        query[j] = tf * float(corpus.idf[j])
    norm = float(np.linalg.norm(query))
    if norm == 0:
        raise ValueError("查询向量为零；检查词项与权重")
    return query / norm


def city_vector(corpus: Corpus, city_index: int) -> np.ndarray:
    """某座城市的查询向量：取它自己的计数，再套同一套 TF-IDF。"""
    row = corpus.counts[city_index]
    tf = np.zeros_like(row)
    positive = row > 0
    tf[positive] = 1.0 + np.log(row[positive])
    query = tf * corpus.idf
    norm = float(np.linalg.norm(query))
    if norm == 0:
        raise ValueError(
            f"{corpus.names[city_index]} 没有保留任何词项（词项数少于 5 的城市），无法作为查询"
        )
    return query / norm


def binary_vector(prefs: Mapping[str, float], corpus: Corpus) -> np.ndarray:
    query = np.zeros(corpus.n_terms, dtype=np.float32)
    for term in prefs:
        j = corpus.term_index.get(term)
        if j is not None:
            query[j] = 1.0
    if not query.any():
        raise ValueError("二值查询为空")
    return query / float(np.linalg.norm(query))


def prefs_from_city(corpus: Corpus, city_index: int, exclude: Iterable[str] = ()) -> dict[str, float]:
    """把一座城的非零词项变成偏好字典；可用于留一标签评测。"""
    excluded = set(exclude)
    return {
        corpus.vocab[j]: float(corpus.counts[city_index, j])
        for j in np.nonzero(corpus.counts[city_index])[0]
        if corpus.vocab[int(j)] not in excluded
    }
