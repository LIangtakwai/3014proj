from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from . import config
from . import hop
from . import metrics as metric_lib
from . import retrieval
from .corpus import Corpus, find_city
from .enhance import offline_enhance
from .query import binary_vector, prefs_from_city, tfidf_vector

LOO_MIN_TERMS = 8
LOO_HIDDEN = 5
SEED = 3014
K = 10

LOO_SYSTEMS = ("tfidf", "binary", "bm25")
PROFILE_SYSTEMS = (
    "tfidf",
    "bm25",
    "structured_expand",
    "nl_translate",
    "fused",
    "random_expansion",
    "truncation",
)
MULTIHOP_SYSTEMS = ("baseline", "narrow", "relax", "chain")

BM25_GRID = ((1.2, 0.75), (0.9, 0.75), (1.5, 0.75), (2.0, 0.75), (1.2, 0.5), (1.2, 1.0))
ALPHA_GRID = (0.25, 0.5, 0.75, 1.0)

def split_of(qid: str, seed: int = SEED) -> str:
    """按 id 划分验证/测试。"""
    digest = hashlib.sha256(f"{seed}:{qid}".encode("utf-8")).digest()
    return "validation" if digest[0] % 2 == 0 else "test"

def _norm(vector: np.ndarray) -> np.ndarray:
    """L2 归一化。"""
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector

def build_loo(corpus: Corpus) -> list[dict]:
    """构造留一标签查询。"""
    queries = []
    for i in range(corpus.n_cities):
        nz = np.nonzero(corpus.counts[i])[0]
        if len(nz) < LOO_MIN_TERMS:
            continue
        order = sorted(nz, key=lambda j: (-float(corpus.tfidf[i, j]), corpus.vocab[int(j)]))
        hidden_idx = order[:LOO_HIDDEN]
        hidden_terms = [corpus.vocab[int(j)] for j in hidden_idx]
        kept = {corpus.vocab[int(j)]: float(corpus.counts[i, j]) for j in nz if j not in hidden_idx}
        if not kept:
            continue
        base = tfidf_vector(kept, corpus)
        queries.append(
            {
                "id": f"loo:{corpus.city_ids[i]}",
                "suite": "loo",
                "split": split_of(f"loo:{corpus.city_ids[i]}"),
                "city_index": i,
                "city": corpus.names[i],
                "country": corpus.countries[i],
                "gold_index": i,
                "base_prefs": kept,
                "base_vector": base,
                "binary_vector": binary_vector(kept, corpus),
                "hidden_terms": hidden_terms,
                "n_terms": int(len(nz)),
                "hidden_df_mean": float(np.mean([corpus.df[corpus.term_index[t]] for t in hidden_terms])),
            }
        )
    return queries

def _profile_prefs(terms: list[str]) -> dict[str, float]:
    """构造 profile 偏好。"""
    return {term: (3.0 if i == 0 else 2.0) for i, term in enumerate(terms)}

def load_profiles(corpus: Corpus, path: Path | None = None) -> list[dict]:
    """加载人工 profile。"""
    path = path or config.STAGE06 / "queries" / "profiles.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    queries = []
    for item in payload:
        terms = [t.lower() for t in item["terms"]]
        missing = [t for t in terms if t not in corpus.term_index]
        if missing:
            raise ValueError(f"{item['id']} 的词项不在词表内：{missing}")
        base_prefs = _profile_prefs(terms)
        base_vector = tfidf_vector(base_prefs, corpus)
        expanded = offline_enhance(item["query"], corpus, None)["terms"]
        siblings = offline_enhance("", corpus, base_prefs)["terms"]
        queries.append(
            {
                "id": f"profile:{item['id']}",
                "suite": "profiles",
                "split": split_of(f"profile:{item['id']}"),
                "text": item["query"],
                "terms": terms,
                "base_prefs": base_prefs,
                "base_vector": base_vector,
                "binary_vector": binary_vector(base_prefs, corpus),
                "expect_terms": [t.lower() for t in item.get("expect_terms", terms)],
                "countries": [c.upper() for c in item.get("countries", [])],
                "min_match": float(item.get("min_match", 0.5)),
                "expanded_terms": expanded,
                "sibling_terms": siblings,
                "expanded_vector": tfidf_vector(expanded, corpus) if expanded else np.zeros(corpus.n_terms, dtype=np.float32),
                "sibling_vector": tfidf_vector(siblings, corpus) if siblings else np.zeros(corpus.n_terms, dtype=np.float32),
            }
        )
    return queries

def load_multihop(corpus: Corpus, path: Path | None = None) -> list[dict]:
    """加载多跳查询。"""
    path = path or config.STAGE06 / "queries" / "multihop.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    queries = []
    for item in payload:
        try:
            index = find_city(corpus, item["city"])
        except ValueError as error:
            raise ValueError(f"{item['id']} 找不到城市 {item['city']}：{error}") from None
        hidden = [t.lower() for t in item.get("hidden", [])]
        if item.get("base_terms"):

            prefs = {term.lower(): 2.0 for term in item["base_terms"]}
            missing = [term for term in prefs if term not in corpus.term_index]
            if missing:
                raise ValueError(f"{item['id']} 的 base_terms 不在词表内：{missing}")
        else:
            prefs = prefs_from_city(corpus, index, exclude=hidden)
        conditions = hop.parse_conditions(item.get("conditions", []), corpus)
        if not hop.matches(corpus, index, conditions):
            raise ValueError(f"{item['id']} 的源城市不满足自己的条件，请调整条件")
        if not prefs:
            raise ValueError(f"{item['id']} 藏掉词项后没有查询词项")
        queries.append(
            {
                "id": f"multihop:{item['id']}",
                "suite": "multihop",
                "split": split_of(f"multihop:{item['id']}"),
                "text": item.get("query", ""),
                "city_index": index,
                "city": corpus.names[index],
                "country": corpus.countries[index],
                "gold_index": index,
                "base_prefs": prefs,
                "base_vector": tfidf_vector(prefs, corpus),
                "conditions": conditions,
                "conditions_text": hop.describe_conditions(conditions),
                "hidden_terms": hidden,
            }
        )
    return queries

class Runner:
    """评测执行器。"""
    def __init__(self, corpus: Corpus, seed: int = SEED, k: int = K):
        """初始化。"""
        self.corpus = corpus
        self.seed = seed
        self.k = k
        self.binary = (corpus.counts > 0).astype(np.float32)
        self.doc_norm = np.linalg.norm(self.binary, axis=1)
        self.doc_norm[self.doc_norm == 0] = 1.0
        self._bm25: dict[tuple[float, float], np.ndarray] = {}

    def bm25_contrib(self, k1: float, b: float) -> np.ndarray:
        """计算 BM25 词项贡献。"""
        key = (k1, b)
        if key not in self._bm25:
            self._bm25[key] = retrieval.bm25_contrib(self.corpus, k1, b)
        return self._bm25[key]

    def _search_binary(self, query: np.ndarray, k: int) -> list[dict]:
        """二值检索。"""
        scores = (self.binary @ query) / self.doc_norm
        return retrieval.rank_from_scores(scores, self.corpus, k)

    def _search_bm25(self, prefs: Mapping[str, float], k: int, params: tuple[float, float]) -> list[dict]:
        """BM25 检索。"""
        hits, _ = retrieval.search_bm25(
            self.corpus, prefs, k, k1=params[0], b=params[1], contrib=self.bm25_contrib(*params)
        )
        return hits

    def loo_metrics(self, query: dict, system: str, bm25_params: tuple[float, float]) -> dict:
        """计算留一指标。"""
        gold = query["gold_index"]
        exclude = [gold]
        if system == "tfidf":
            hits, _ = retrieval.search_tfidf(self.corpus, query["base_vector"], self.k, exclude)
        elif system == "binary":
            scores = (self.binary @ query["binary_vector"]) / self.doc_norm
            hits = retrieval.rank_from_scores(scores, self.corpus, self.k, exclude)
        elif system == "bm25":
            hits, _ = retrieval.search_bm25(
                self.corpus,
                query["base_prefs"],
                self.k,
                exclude,
                k1=bm25_params[0],
                b=bm25_params[1],
                contrib=self.bm25_contrib(*bm25_params),
            )
        else:
            raise ValueError(f"未知 loo 系统 {system}")

        hidden = query["hidden_terms"]
        per_term_mrr = []
        per_term_ndcg = []
        top1_hits = 0
        for term in hidden:
            j = self.corpus.term_index.get(term)
            if j is None:
                per_term_mrr.append(0.0)
                continue
            first = next(
                (hit["rank"] for hit in hits if self.corpus.counts[hit["index"], j] > 0),
                None,
            )
            per_term_mrr.append(1.0 / first if first else 0.0)
            per_term_ndcg.append(1.0 / np.log2(first + 1) if first else 0.0)
            if hits and self.corpus.counts[hits[0]["index"], j] > 0:
                top1_hits += 1
        recovered = set()
        for hit in hits:
            for term in hidden:
                j = self.corpus.term_index.get(term)
                if j is not None and self.corpus.counts[hit["index"], j] > 0:
                    recovered.add(term)
        top1_reason_ratio = 0.0
        top_country_share = 0.0
        if hits:
            top_country_share = sum(
                1 for hit in hits if hit["country"] == query["country"]
            ) / len(hits)
            reasons = retrieval.score_reasons(self.corpus, hits[0]["index"], query["base_vector"], 1)
            if reasons and hits[0]["score"] > 0:
                top1_reason_ratio = reasons[0]["product"] / hits[0]["score"]
        return {
            "id": query["id"],
            "suite": "loo",
            "split": query["split"],
            "system": system,
            "hidden_top1": round(top1_hits / len(hidden), 4) if hidden else 0.0,
            "hidden_mrr": round(float(np.mean(per_term_mrr)), 4) if per_term_mrr else 0.0,
            "hidden_ndcg": round(float(np.mean(per_term_ndcg)), 4) if per_term_ndcg else 0.0,
            "hidden_recall@10": round(len(recovered) / len(hidden), 4) if hidden else 0.0,
            "top1_reason_ratio": round(top1_reason_ratio, 4),
            "top_country_share": round(top_country_share, 4),
            "n_hits": len(hits),
            "top3": [{"name": hit["name"], "country": hit["country"], "score": hit["score"]} for hit in hits[:3]],
        }

    def profile_vector(self, query: dict, system: str, alpha: float) -> np.ndarray:
        """构造 profile 向量。"""
        base = query["base_vector"]
        if system == "tfidf":
            return base
        if system == "structured_expand":
            return _norm(base + query["sibling_vector"])
        if system == "nl_translate":
            return query["expanded_vector"] if np.any(query["expanded_vector"]) else base
        if system == "fused":
            return _norm(base + float(alpha) * query["expanded_vector"])
        if system == "random_expansion":
            rng = random.Random(int(hashlib.sha256(f"{self.seed}:{query['id']}".encode()).hexdigest()[:12], 16))
            extras = [t for t in rng.sample(self.corpus.vocab, 6) if t not in query["base_prefs"]][:3]
            vector = tfidf_vector({term: 1.0 for term in extras}, self.corpus) if extras else np.zeros(self.corpus.n_terms, dtype=np.float32)
            return _norm(base + 0.5 * vector)
        if system == "truncation":
            keep = query["terms"][:2]
            return tfidf_vector({term: query["base_prefs"][term] for term in keep}, self.corpus)
        raise ValueError(f"未知 profile 系统 {system}")

    def profile_metrics(self, query: dict, system: str, bm25_params: tuple[float, float], alpha: float) -> dict:
        """计算 profile 指标。"""
        countries = query["countries"]
        allowed = None
        if countries:
            allowed = np.array([country in countries for country in self.corpus.countries])

        if system == "bm25":
            contrib = self.bm25_contrib(*bm25_params)
            terms = [t for t in query["base_prefs"] if t in self.corpus.term_index]
            cols = [self.corpus.term_index[t] for t in terms]
            scores = contrib[:, cols] @ np.ones(len(cols), dtype=np.float32)
        else:
            vector = self.profile_vector(query, system, alpha)
            scores = self.corpus.tfidf @ vector
        if allowed is not None:
            scores = np.where(allowed, scores, 0.0)
        hits = retrieval.rank_from_scores(scores, self.corpus, self.k)

        expect = query["expect_terms"]
        relevances = []
        for hit in hits:
            matched = sum(
                1
                for term in expect
                if self.corpus.counts[hit["index"], self.corpus.term_index[term]] > 0
            ) / len(expect)
            if countries and hit["country"] not in countries:
                matched = 0.0
            relevances.append(matched)
        match_flags = [value >= query["min_match"] for value in relevances]
        first = next((rank for rank, flag in enumerate(match_flags, 1) if flag), None)
        precision = sum(1 for flag in match_flags if flag) / self.k
        tag_precision = sum(relevances) / self.k
        return {
            "id": query["id"],
            "suite": "profiles",
            "split": query["split"],
            "system": system,
            "precision@10": round(precision, 4),
            "tag_precision@10": round(tag_precision, 4),
            "mrr": round(metric_lib.mrr(first), 4),
            "ndcg": round(metric_lib.ndcg_at_k(relevances, self.k), 4),
            "first_match": first,
            "n_hits": len(hits),
            "top3": [{"name": hit["name"], "country": hit["country"], "score": hit["score"]} for hit in hits[:3]],
        }

    def multihop_metrics(self, query: dict, system: str, k: int | None = None) -> dict:
        """计算多跳指标。"""
        k = k or self.k
        prefs = query["base_prefs"]
        vector = query["base_vector"]
        conditions = query["conditions"]
        pool = hop.first_hop(self.corpus, vector)
        shortfall = 0
        note = ""
        if system == "baseline":
            result = hop.baseline_conditions(self.corpus, prefs, conditions, k)
            hits = result["hits"]
        elif system == "narrow":
            result = hop.narrow(self.corpus, vector, conditions, pool, k)
            hits = result["hits"]
            shortfall = result["shortfall"]
        elif system == "relax":
            result = hop.relax(self.corpus, vector, conditions, pool, k, prefs=prefs)
            hits = result["hits"]
            shortfall = result["shortfall"]
            note = result.get("note", "")
        elif system == "chain":
            result = hop.chain(self.corpus, prefs, k)
            hits = result["stages"][-1]["hits"] if result["stages"] else []
            note = f"drift={result.get('drift', 0)}"
        else:
            raise ValueError(f"未知 multihop 系统 {system}")

        gold = query["gold_index"]
        rank = next((hit["rank"] for hit in hits if hit["index"] == gold), None)
        satisfied = sum(1 for hit in hits if hop.matches(self.corpus, hit["index"], conditions)) / k
        return {
            "id": query["id"],
            "suite": "multihop",
            "split": query["split"],
            "system": system,
            "gold_hit": rank is not None,
            "gold_rank": rank,
            "mrr": round(metric_lib.mrr(rank), 4),
            "ndcg": round(metric_lib.ndcg_at_k([1.0 if r == rank else 0.0 for r in range(1, k + 1)], k), 4),
            "condition_satisfaction@10": round(satisfied, 4),
            "shortfall": shortfall,
            "n_hits": len(hits),
            "note": note,
            "top3": [{"name": hit["name"], "country": hit["country"], "score": hit["score"]} for hit in hits[:3]],
        }

def _mean(records: Iterable[dict], key: str) -> float:
    """求均值。"""
    values = [float(record[key]) for record in records if key in record]
    return round(float(np.mean(values)), 4) if values else 0.0

def aggregate(records: list[dict]) -> dict:
    """聚合指标。"""
    grouped: dict[str, dict[str, list[dict]]] = {}
    for record in records:
        grouped.setdefault(record["suite"], {}).setdefault(record["system"], []).append(record)
    out: dict[str, dict] = {}
    for suite, systems in grouped.items():
        out[suite] = {}
        for system, rows in systems.items():
            if suite == "loo":
                metrics = {
                    "hidden_top1": _mean(rows, "hidden_top1"),
                    "hidden_mrr": _mean(rows, "hidden_mrr"),
                    "hidden_ndcg": _mean(rows, "hidden_ndcg"),
                    "hidden_recall@10": _mean(rows, "hidden_recall@10"),
                }
            elif suite == "profiles":
                metrics = {
                    "precision@10": _mean(rows, "precision@10"),
                    "tag_precision@10": _mean(rows, "tag_precision@10"),
                    "mrr": _mean(rows, "mrr"),
                    "ndcg@10": _mean(rows, "ndcg"),
                }
            else:
                metrics = {
                    "gold_recall@10": _mean(rows, "gold_hit"),
                    "mrr": _mean(rows, "mrr"),
                    "ndcg@10": _mean(rows, "ndcg"),
                    "condition_satisfaction@10": _mean(rows, "condition_satisfaction@10"),
                    "mean_shortfall": _mean(rows, "shortfall"),
                }
            metrics["n"] = len(rows)
            out[suite][system] = metrics
    return out

def tune_bm25(runner: Runner, loo_queries: list[dict]) -> dict:
    """调 BM25 参数。"""
    validation = [q for q in loo_queries if q["split"] == "validation"]
    table = []
    for k1, b in BM25_GRID:
        rows = [runner.loo_metrics(q, "bm25", (k1, b)) for q in validation]
        table.append({"k1": k1, "b": b, "hidden_mrr": _mean(rows, "hidden_mrr"), "hidden_recall@10": _mean(rows, "hidden_recall@10")})
    best = max(table, key=lambda row: (row["hidden_mrr"], row["hidden_recall@10"], -row["k1"], -row["b"]))
    return {"grid": table, "best": {"k1": best["k1"], "b": best["b"]}, "n_validation": len(validation)}

def tune_alpha(runner: Runner, profiles: list[dict], bm25_params: tuple[float, float]) -> dict:
    """调融合系数。"""
    validation = [q for q in profiles if q["split"] == "validation"]
    table = []
    for alpha in ALPHA_GRID:
        rows = [runner.profile_metrics(q, "fused", bm25_params, alpha) for q in validation]
        table.append({"alpha": alpha, "precision@10": _mean(rows, "precision@10"), "mrr": _mean(rows, "mrr")})
    best = max(table, key=lambda row: (row["precision@10"], row["mrr"], -row["alpha"]))
    return {"grid": table, "best": {"alpha": best["alpha"]}, "n_validation": len(validation)}

def evaluate_queries(
    runner: Runner,
    queries: list[dict],
    split: str,
    bm25_params: tuple[float, float],
    alpha: float,
) -> list[dict]:
    """跑一批查询。"""
    records = []
    for query in queries:
        if split != "all" and query["split"] != split:
            continue
        if query["suite"] == "loo":
            for system in LOO_SYSTEMS:
                records.append(runner.loo_metrics(query, system, bm25_params))
        elif query["suite"] == "profiles":
            for system in PROFILE_SYSTEMS:
                records.append(runner.profile_metrics(query, system, bm25_params, alpha))
        elif query["suite"] == "multihop":
            for system in MULTIHOP_SYSTEMS:
                records.append(runner.multihop_metrics(query, system))
    return records

def comparisons(records: list[dict], seed: int = SEED, samples: int = 1000) -> list[dict]:
    """配对重采样比较。"""
    baselines = {"loo": "tfidf", "profiles": "tfidf", "multihop": "baseline"}
    primary = {
        "loo": "hidden_mrr",
        "profiles": "precision@10",
        "multihop": "gold_hit",
    }
    out = []
    pvalues: dict[str, float] = {}
    for suite, baseline in baselines.items():
        rows = [r for r in records if r["suite"] == suite]
        by_id: dict[str, dict[str, dict]] = {}
        for row in rows:
            by_id.setdefault(row["id"], {})[row["system"]] = row
        for system in sorted({r["system"] for r in rows} - {baseline}):
            a, b = [], []
            for qid, systems in by_id.items():
                if baseline in systems and system in systems:
                    a.append(float(systems[system][primary[suite]]))
                    b.append(float(systems[baseline][primary[suite]]))
            if not a:
                continue
            stat = metric_lib.paired_bootstrap(a, b, samples=samples, seed=seed)
            key = f"{suite}:{system}"
            pvalues[key] = stat["p_value"]
            out.append(
                {
                    "suite": suite,
                    "system": system,
                    "baseline": baseline,
                    "metric": primary[suite],
                    "mean_system": round(float(np.mean(a)), 4),
                    "mean_baseline": round(float(np.mean(b)), 4),
                    **stat,
                }
            )
    adjusted = metric_lib.holm(pvalues)
    for row in out:
        key = f"{row['suite']}:{row['system']}"
        row.update(adjusted.get(key, {}))
    return out

def attribute_failures(queries: list[dict], records: list[dict], limit: int = 30) -> dict:
    """失败归因。"""
    by_id = {query["id"]: query for query in queries}
    failures = []
    for record in records:
        if record["suite"] == "loo" and record["system"] == "tfidf" and record["hidden_mrr"] < 0.2:
            query = by_id.get(record["id"], {})
            if query.get("n_terms", 0) < 12 or query.get("hidden_df_mean", 0) < 20:
                reason = "coverage_missing"
            elif record.get("top1_reason_ratio", 0) >= 0.5:
                reason = "count_distortion"
            elif record.get("top_country_share", 0) >= 0.7:
                reason = "same_country_bias"
            else:
                reason = "other"
            failures.append(
                {
                    "id": record["id"],
                    "suite": "loo",
                    "system": record["system"],
                    "reason": reason,
                    "query": query.get("city"),
                    "gold": query.get("city"),
                    "top3": record.get("top3"),
                }
            )
        elif record["suite"] == "profiles" and record["system"] == "fused" and record["precision@10"] < 0.2:
            query = by_id.get(record["id"], {})
            failures.append(
                {
                    "id": record["id"],
                    "suite": "profiles",
                    "system": record["system"],
                    "reason": "wrong_expansion" if query.get("expanded_terms") else "coverage_missing",
                    "query": query.get("text"),
                    "top3": record.get("top3"),
                }
            )
        elif record["suite"] == "multihop" and record["system"] == "relax" and not record["gold_hit"]:
            failures.append(
                {
                    "id": record["id"],
                    "suite": "multihop",
                    "system": record["system"],
                    "reason": "hop_drift" if "drift" in str(record.get("note", "")) else "coverage_missing",
                    "query": by_id.get(record["id"], {}).get("text"),
                    "top3": record.get("top3"),
                }
            )

    counts: dict[str, int] = {}
    for failure in failures:
        counts[failure["reason"]] = counts.get(failure["reason"], 0) + 1
    total = sum(counts.values())
    return {
        "total_failures": total,
        "counts": counts,
        "proportions": {k: round(v / total, 4) for k, v in counts.items()} if total else {},
        "samples": failures[:limit],
        "note": "规则归因，只用于报告失败类型占比，不等同于人工逐条判定。",
    }
