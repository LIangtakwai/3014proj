"""读取 01/02 的产物，构建并加载 03 的词表与矩阵。

只依赖 numpy 与标准库；不读 179 MB 的原始 POI 文件，index.json 里的
``terms`` 已经是每座城市的一行计数。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from . import config
from .terms import normalize_counts


@dataclass
class Corpus:
    """内存中的检索语料。

    ``counts[i, j]`` 是城市 i 中词项 j 的 POI 数；``tfidf`` / ``tfdf`` 是
    两种归一化后的矩阵，行向量 L2 范数为 1（全零行除外）。
    """

    city_ids: list[str]
    names: list[str]
    countries: list[str]
    populations: list[int]
    lats: list[float]
    lons: list[float]
    pois: list[int]
    vocab: list[str]
    df: np.ndarray
    idf: np.ndarray
    counts: np.ndarray
    tfidf: np.ndarray
    tfdf: np.ndarray
    params: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.term_index = {term: i for i, term in enumerate(self.vocab)}
        self.name_index: dict[str, list[int]] = {}
        for i, name in enumerate(self.names):
            self.name_index.setdefault(name.casefold(), []).append(i)

    @property
    def n_cities(self) -> int:
        return len(self.city_ids)

    @property
    def n_terms(self) -> int:
        return len(self.vocab)


def load_city_meta() -> tuple[list[dict], dict[str, dict]]:
    """按 CSV 顺序返回城市元数据（冻结的 1000 座）。"""
    rows = []
    with config.CITY_CSV.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            row["rank"] = int(row["rank"])
            row["population"] = int(row["population"])
            row["lat"] = float(row["lat"])
            row["lon"] = float(row["lon"])
            row["radius_km"] = float(row["radius_km"])
            rows.append(row)
    return rows, {row["geonameid"]: row for row in rows}


def load_index() -> dict:
    return json.loads(config.INDEX_JSON.read_text(encoding="utf-8"))


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def _matrix_hash(matrix: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(matrix, dtype=np.float32).tobytes()).hexdigest()


def build(min_df: int = config.MIN_DF) -> Corpus:
    """从 index.json 构建词表、计数矩阵、TF-IDF 与 TF-DF。"""
    started = time.perf_counter()
    meta_rows, meta_by_id = load_city_meta()
    index = load_index()
    index_cities = index["cities"]

    city_ids: list[str] = []
    names: list[str] = []
    countries: list[str] = []
    populations: list[int] = []
    lats: list[float] = []
    lons: list[float] = []
    pois: list[int] = []
    raw_term_counts: list[int] = []
    city_terms: list[Counter] = []
    missing: list[str] = []
    dropped_counter: Counter = Counter()

    for row in meta_rows:
        cid = row["geonameid"]
        payload = index_cities.get(cid)
        if payload is None:
            missing.append(cid)
            continue
        terms, dropped = normalize_counts(payload.get("terms", {}))
        dropped_counter.update(dropped)
        city_ids.append(cid)
        names.append(row["name"])
        countries.append(row["country"])
        populations.append(row["population"])
        lats.append(row["lat"])
        lons.append(row["lon"])
        pois.append(int(payload.get("pois", 0)))
        raw_term_counts.append(len(payload.get("terms", {})))
        city_terms.append(terms)

    n = len(city_ids)
    df_counter: Counter = Counter()
    for terms in city_terms:
        for term in terms:
            df_counter[term] += 1
    vocab = sorted(term for term, df in df_counter.items() if df >= min_df)
    term_index = {term: j for j, term in enumerate(vocab)}

    counts = np.zeros((n, len(vocab)), dtype=np.float32)
    kept_terms_per_city = []
    for i, terms in enumerate(city_terms):
        kept = [t for t in terms if t in term_index]
        kept_terms_per_city.append(len(kept))
        for term in kept:
            counts[i, term_index[term]] = float(terms[term])

    df = np.array([df_counter[t] for t in vocab], dtype=np.int64)
    # 平滑 IDF：df=N 时仍为正数；与 log(N/df) 单调一致。
    idf = (np.log((n + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)

    log_tf = np.zeros_like(counts)
    positive = counts > 0
    log_tf[positive] = 1.0 + np.log(counts[positive])

    tfidf = _l2_normalize(log_tf * idf[None, :])
    # TF-DF 用于聚类：df 越大权重越高，强调“共同设施”而不是“区别性设施”。
    tfdf = _l2_normalize(log_tf * np.log1p(df)[None, :].astype(np.float32))

    row_norms = np.linalg.norm(tfidf, axis=1)
    zero_rows = int((row_norms == 0).sum())
    positive_tf = counts[counts > 0]

    params = {
        "min_df": min_df,
        "idf_formula": "ln((N+1)/(df+1)) + 1",
        "tf_formula": "1 + ln(count)",
        "normalization": "L2 row",
        "tfdf": "(1+ln(count)) * ln(1+df), L2 row",
        "n_cities": n,
        "n_terms": len(vocab),
    }
    stats = {
        "source": "02_抓取POI/index.json",
        "frozen_list": "01_城市清单/cities_1000.csv",
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.perf_counter() - started, 3),
        "cities_in_list": len(meta_rows),
        "cities_in_index": len(index_cities),
        "cities_used": n,
        "missing_cities": [meta_by_id[cid]["name"] + f" ({cid})" for cid in missing],
        "raw_terms_total": int(index.get("terms_total", 0)),
        "vocab_before_min_df": len(df_counter),
        "vocab_after_min_df": len(vocab),
        "terms_per_city": {
            "min": int(min(kept_terms_per_city)),
            "max": int(max(kept_terms_per_city)),
            "mean": round(float(np.mean(kept_terms_per_city)), 2),
        },
        "zero_rows": zero_rows,
        "df": {"min": int(df.min()), "max": int(df.max()), "median": float(np.median(df))},
        "tf": {
            "min": int(positive_tf.min()),
            "max": int(positive_tf.max()),
            "median": float(np.median(positive_tf)),
        },
        "nnz": int(positive.sum()),
        "density": round(float(positive.mean()), 4),
        "row_norm_min": round(float(row_norms.min()), 6),
        "row_norm_max": round(float(row_norms.max()), 6),
        "dropped_raw_terms": dict(dropped_counter),
        "value_whitelist": {k: (sorted(v) if v else "all") for k, v in config.VALUE_WHITELIST.items()},
        "status_values_dropped": sorted(config.STATUS_VALUES),
        "matrix_tfidf_sha256": _matrix_hash(tfidf),
        "matrix_tfdf_sha256": _matrix_hash(tfdf),
        "counts_sha256": hashlib.sha256(np.ascontiguousarray(counts).tobytes()).hexdigest(),
    }

    corpus = Corpus(
        city_ids=city_ids,
        names=names,
        countries=countries,
        populations=populations,
        lats=lats,
        lons=lons,
        pois=pois,
        vocab=vocab,
        df=df,
        idf=idf,
        counts=counts,
        tfidf=tfidf,
        tfdf=tfdf,
        params=params,
        meta=stats,
    )
    corpus.meta["raw_term_counts"] = raw_term_counts
    corpus.meta["kept_terms_per_city"] = kept_terms_per_city
    return corpus


def save(corpus: Corpus) -> dict[str, Path]:
    """把矩阵、词表、城市表和构建报告写到 03/artifacts/。"""
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        config.MATRIX_TFIDF,
        matrix=corpus.tfidf,
        city_ids=np.array(corpus.city_ids),
        vocab=np.array(corpus.vocab),
    )
    np.savez_compressed(
        config.MATRIX_TFDF,
        matrix=corpus.tfdf,
        city_ids=np.array(corpus.city_ids),
        vocab=np.array(corpus.vocab),
    )
    np.savez_compressed(
        config.COUNTS_NPZ,
        counts=corpus.counts,
        city_ids=np.array(corpus.city_ids),
        vocab=np.array(corpus.vocab),
    )

    vocab_payload = {
        "terms": corpus.vocab,
        "df": corpus.df.tolist(),
        "idf": [round(float(x), 8) for x in corpus.idf],
        **corpus.params,
    }
    config.VOCAB_JSON.write_text(
        json.dumps(vocab_payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    with config.CITIES_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["geonameid", "name", "country", "population", "lat", "lon", "pois", "terms_kept"]
        )
        for i, cid in enumerate(corpus.city_ids):
            writer.writerow(
                [
                    cid,
                    corpus.names[i],
                    corpus.countries[i],
                    corpus.populations[i],
                    corpus.lats[i],
                    corpus.lons[i],
                    corpus.pois[i],
                    corpus.meta["kept_terms_per_city"][i],
                ]
            )

    config.META_JSON.write_text(
        json.dumps(corpus.meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return {
        "tfidf": config.MATRIX_TFIDF,
        "tfdf": config.MATRIX_TFDF,
        "counts": config.COUNTS_NPZ,
        "vocab": config.VOCAB_JSON,
        "cities": config.CITIES_CSV,
        "meta": config.META_JSON,
    }


def load() -> Corpus:
    """加载 03 的落盘产物；文件缺失时给出可执行的提示。"""
    for path in (config.MATRIX_TFIDF, config.COUNTS_NPZ, config.VOCAB_JSON, config.CITIES_CSV):
        if not path.exists():
            raise FileNotFoundError(
                f"缺少 {path.name}；先运行 python3 03_表示与矩阵/build_matrix.py"
            )
    vocab_payload = json.loads(config.VOCAB_JSON.read_text(encoding="utf-8"))
    tfidf_data = np.load(config.MATRIX_TFIDF, allow_pickle=False)
    counts_data = np.load(config.COUNTS_NPZ, allow_pickle=False)
    tfdf_data = np.load(config.MATRIX_TFDF, allow_pickle=False) if config.MATRIX_TFDF.exists() else None

    city_ids: list[str] = []
    names: list[str] = []
    countries: list[str] = []
    populations: list[int] = []
    lats: list[float] = []
    lons: list[float] = []
    pois: list[int] = []
    with config.CITIES_CSV.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            city_ids.append(row["geonameid"])
            names.append(row["name"])
            countries.append(row["country"])
            populations.append(int(row["population"]))
            lats.append(float(row["lat"]))
            lons.append(float(row["lon"]))
            pois.append(int(row["pois"]))

    vocab = list(vocab_payload["terms"])
    counts = counts_data["counts"].astype(np.float32)
    tfidf = tfidf_data["matrix"].astype(np.float32)
    tfdf = tfdf_data["matrix"].astype(np.float32) if tfdf_data else tfidf.copy()
    if tfidf.shape != (len(city_ids), len(vocab)):
        raise ValueError(f"矩阵形状 {tfidf.shape} 与城市/词表不一致")
    if counts.shape != tfidf.shape:
        raise ValueError("counts 与 tfidf 形状不一致")

    meta = json.loads(config.META_JSON.read_text(encoding="utf-8")) if config.META_JSON.exists() else {}
    params = {k: vocab_payload[k] for k in ("min_df", "idf_formula", "tf_formula", "normalization", "tfdf", "n_cities", "n_terms") if k in vocab_payload}
    corpus = Corpus(
        city_ids=city_ids,
        names=names,
        countries=countries,
        populations=populations,
        lats=lats,
        lons=lons,
        pois=pois,
        vocab=vocab,
        df=np.array(vocab_payload["df"], dtype=np.int64),
        idf=np.array(vocab_payload["idf"], dtype=np.float32),
        counts=counts,
        tfidf=tfidf,
        tfdf=tfdf,
        params=params,
        meta=meta,
    )
    return corpus


def find_city(corpus: Corpus, query: str) -> int:
    """按名称或 geonameid 找城市；同名时取人口最大的那座。"""
    query = query.strip()
    if not query:
        raise ValueError("城市名为空")
    if query.isdigit():
        for i, cid in enumerate(corpus.city_ids):
            if cid == query:
                return i
        raise ValueError(f"没有 geonameid={query} 的城市（可能尚未抓取）")

    exact = corpus.name_index.get(query.casefold(), [])
    if exact:
        return max(exact, key=lambda i: corpus.populations[i])

    partial = [
        i
        for i, name in enumerate(corpus.names)
        if query.casefold() in name.casefold()
    ]
    if len(partial) == 1:
        return partial[0]
    if partial:
        partial.sort(key=lambda i: (-corpus.populations[i], corpus.names[i].casefold()))
        preview = ", ".join(f"{corpus.names[i]} ({corpus.countries[i]})" for i in partial[:8])
        raise ValueError(f"“{query}”匹配到多座城市：{preview}；请写完整名称或 geonameid")
    raise ValueError(f"词表中没有城市“{query}”；检查拼写，或先运行 01/02 阶段")


def city_label(corpus: Corpus, index: int) -> str:
    return f"{corpus.names[index]} ({corpus.countries[index]}, {corpus.city_ids[index]})"


def term_stats(corpus: Corpus, term: str) -> dict:
    """给报告/理由用：词项的 df、idf 与总出现次数。"""
    j = corpus.term_index.get(term)
    if j is None:
        return {"term": term, "in_vocab": False}
    return {
        "term": term,
        "in_vocab": True,
        "df": int(corpus.df[j]),
        "idf": round(float(corpus.idf[j]), 4),
        "total": int(corpus.counts[:, j].sum()),
    }


def matrix_manifest(corpus: Corpus) -> dict:
    """复现检查用的指纹：词表顺序 + 矩阵内容。"""
    return {
        "n_cities": corpus.n_cities,
        "n_terms": corpus.n_terms,
        "vocab_sha256": hashlib.sha256("\n".join(corpus.vocab).encode()).hexdigest(),
        "tfidf_sha256": _matrix_hash(corpus.tfidf),
        "counts_sha256": hashlib.sha256(np.ascontiguousarray(corpus.counts).tobytes()).hexdigest(),
        "params": corpus.params,
    }


def summarize_terms(corpus: Corpus, limit: int = 20) -> list[dict]:
    """按 df 降序列出词项，供 README/报告引用。"""
    order = np.argsort(-corpus.df)[:limit]
    return [
        {
            "term": corpus.vocab[j],
            "df": int(corpus.df[j]),
            "idf": round(float(corpus.idf[j]), 4),
            "total": int(corpus.counts[:, j].sum()),
        }
        for j in order
    ]


def iter_city_terms(corpus: Corpus, i: int) -> Iterable[tuple[str, float]]:
    row = corpus.counts[i]
    nz = np.nonzero(row)[0]
    for j in nz:
        yield corpus.vocab[int(j)], float(row[j])
