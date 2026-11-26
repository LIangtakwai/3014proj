"""打分、排序、理由与 BM25。

TF-IDF 余弦是主模型；二值余弦是消融基线；BM25 用于参数扫描。
"""
from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np

from .corpus import Corpus


def _order(scores: np.ndarray, corpus: Corpus, k: int, exclude: Iterable[int] = ()) -> list[int]:
    """降序；同分按城市名（casefold）再按 geonameid，保证稳定输出。"""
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
    scores = corpus.tfidf @ query
    return rank_from_scores(scores, corpus, k, exclude), scores


def binary_matrix(corpus: Corpus) -> np.ndarray:
    return (corpus.counts > 0).astype(np.float32)


def search_binary(
    corpus: Corpus,
    query: np.ndarray,
    k: int = 10,
    exclude: Iterable[int] = (),
) -> tuple[list[dict], np.ndarray]:
    binary = binary_matrix(corpus)
    doc_norm = np.linalg.norm(binary, axis=1)
    doc_norm[doc_norm == 0] = 1.0
    scores = (binary @ query) / doc_norm
    # query 已归一化；这里等价于二值余弦。
    return rank_from_scores(scores, corpus, k, exclude), scores


def bm25_contrib(
    corpus: Corpus,
    k1: float = 1.2,
    b: float = 0.75,
) -> np.ndarray:
    """返回 (n_cities, n_terms) 的 BM25 词项贡献矩阵。

    文档长度用保留词项的 POI 总数（counts 行和），不是城市 POI 总数；
    这样与矩阵里实际参与打分的证据一致。
    """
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
    """共同词项的分项乘积：``doc_weight * query_weight``。

    这是余弦点积里真正来自该词项的贡献，按贡献降序取前 k 个。
    """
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
    for hit in hits:
        hit["reasons"] = score_reasons(corpus, hit["index"], query, k)
    return hits


def city_top_terms(corpus: Corpus, city_index: int, k: int = 3, exclude: Iterable[str] = ()) -> list[str]:
    """城市 TF-IDF 权重最高的词项；链式跳和放宽跳用它扩展查询。"""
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
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0
