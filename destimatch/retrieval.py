from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np

from .corpus import Corpus

def _order(scores: np.ndarray, corpus: Corpus, k: int, exclude: Iterable[int] = ()) -> list[int]:
    """稳定排序候选。"""
    blocked = set(exclude)
    candidates = [i for i in range(corpus.n_cities) if i not in blocked and scores[i] > 0]
    candidates.sort(key=lambda i: (-float(scores[i]), corpus.names[i].casefold(), corpus.city_ids[i]))
    return candidates[:k]

def rank_from_scores(
    scores: np.ndarray,
    corpus: Corpus,
    k: int = 10,
    exclude: Iterable[int] = (),
) -> list[dict]:
    """把分数排序成命中。"""
    hits = []
    for rank, i in enumerate(_order(scores, corpus, k, exclude), 1):
        hits.append(
            {
                "rank": rank,
                "index": i,
                "geonameid": corpus.city_ids[i],
                "name": corpus.names[i],
                "country": corpus.countries[i],
                "population": corpus.populations[i],
                "pois": corpus.pois[i],
                "score": round(float(scores[i]), 6),
            }
        )
    return hits

def search_tfidf(
    corpus: Corpus,
    query: np.ndarray,
    k: int = 10,
    exclude: Iterable[int] = (),
) -> tuple[list[dict], np.ndarray]:
    """TF-IDF 检索。"""
    scores = corpus.tfidf @ query
    return rank_from_scores(scores, corpus, k, exclude), scores

def binary_matrix(corpus: Corpus) -> np.ndarray:
    """生成二值矩阵。"""
    return (corpus.counts > 0).astype(np.float32)

def search_binary(
    corpus: Corpus,
    query: np.ndarray,
    k: int = 10,
    exclude: Iterable[int] = (),
) -> tuple[list[dict], np.ndarray]:
    """二值余弦检索。"""
    binary = binary_matrix(corpus)
    doc_norm = np.linalg.norm(binary, axis=1)
    doc_norm[doc_norm == 0] = 1.0
    scores = (binary @ query) / doc_norm

    return rank_from_scores(scores, corpus, k, exclude), scores

def bm25_contrib(
    corpus: Corpus,
    k1: float = 1.2,
    b: float = 0.75,
) -> np.ndarray:
    """计算 BM25 词项贡献。"""
    counts = corpus.counts
    lengths = counts.sum(axis=1)
    avgdl = float(lengths.mean()) or 1.0
    n = corpus.n_cities
    idf = np.log(1.0 + (n - corpus.df + 0.5) / (corpus.df + 0.5)).astype(np.float32)
    denom = k1 * (1.0 - b + b * lengths[:, None] / avgdl)
    return idf[None, :] * counts * (k1 + 1.0) / (counts + denom)

def search_bm25(
    corpus: Corpus,
    prefs: Mapping[str, float],
    k: int = 10,
    exclude: Iterable[int] = (),
    k1: float = 1.2,
    b: float = 0.75,
    contrib: np.ndarray | None = None,
) -> tuple[list[dict], np.ndarray]:
    """BM25 检索。"""
    terms = [t for t in prefs if t in corpus.term_index]
    if not terms:
        raise ValueError("BM25 查询没有词表内词项")
    if contrib is None:
        contrib = bm25_contrib(corpus, k1, b)
    cols = [corpus.term_index[t] for t in terms]
    weights = np.array([1.0 for _ in terms], dtype=np.float32)
    scores = contrib[:, cols] @ weights
    return rank_from_scores(scores, corpus, k, exclude), scores

def score_reasons(
    corpus: Corpus,
    city_index: int,
    query: np.ndarray,
    k: int = 3,
) -> list[dict]:
    """生成共同词项理由。"""
    row = corpus.tfidf[city_index]
    contributions = row * query
    nz = np.nonzero(contributions > 0)[0]
    ordered = sorted(
        nz,
        key=lambda j: (-float(contributions[j]), corpus.vocab[int(j)]),
    )[:k]
    out = []
    for j in ordered:
        out.append(
            {
                "term": corpus.vocab[int(j)],
                "doc_weight": round(float(row[int(j)]), 4),
                "query_weight": round(float(query[int(j)]), 4),
                "product": round(float(contributions[int(j)]), 4),
            }
        )
    return out

def attach_reasons(
    corpus: Corpus,
    query: np.ndarray,
    hits: list[dict],
    k: int = 3,
) -> list[dict]:
    """给命中附加理由。"""
    for hit in hits:
        hit["reasons"] = score_reasons(corpus, hit["index"], query, k)
    return hits

def city_top_terms(corpus: Corpus, city_index: int, k: int = 3, exclude: Iterable[str] = ()) -> list[str]:
    """取城市高权重词项。"""
    excluded = set(exclude)
    row = corpus.tfidf[city_index]
    order = np.argsort(-row)
    out = []
    for j in order:
        if row[int(j)] <= 0:
            break
        term = corpus.vocab[int(j)]
        if term not in excluded:
            out.append(term)
        if len(out) >= k:
            break
    return out

def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """计算 Jaccard。"""
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0
