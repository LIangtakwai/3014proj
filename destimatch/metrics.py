"""评测指标与配对重采样。

不依赖 scipy：百分位区间和 Holm 校正都用标准库/numpy 实现。
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(np.mean(values)) if values else 0.0


def mrr(rank: int | None) -> float:
    return 0.0 if not rank else 1.0 / rank


def ndcg_at_k(relevances: Sequence[float], k: int = 10) -> float:
    gains = np.asarray(list(relevances)[:k], dtype=float)
    if gains.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, gains.size + 2))
    dcg = float((gains * discounts).sum())
    ideal = np.sort(gains)[::-1]
    idcg = float((ideal * discounts[: ideal.size]).sum())
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(relevant: Sequence[bool], k: int = 10) -> float:
    flags = list(relevant)[:k]
    return sum(1 for flag in flags if flag) / k if k else 0.0


def recall_at_k(relevant: Sequence[bool], total_relevant: int, k: int = 10) -> float:
    if total_relevant <= 0:
        return 0.0
    return sum(1 for flag in list(relevant)[:k] if flag) / total_relevant


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    samples: int = 1000,
    seed: int = 3014,
) -> dict:
    """同一批查询上 a-b 的均值差、95% 百分位区间与双侧 p 值。"""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError("配对样本长度不一致")
    diff = x - y
    if diff.size == 0:
        return {"n": 0, "mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    if np.allclose(diff, 0):
        return {"n": int(diff.size), "mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(samples, diff.size))
    boot = diff[idx].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    p_left = float((boot <= 0).mean())
    p_right = float((boot >= 0).mean())
    p_value = min(1.0, 2.0 * min(p_left, p_right))
    return {
        "n": int(diff.size),
        "mean_diff": round(float(diff.mean()), 6),
        "ci_low": round(float(low), 6),
        "ci_high": round(float(high), 6),
        "p_value": round(p_value, 6),
        "significant_0.05": bool(p_value < 0.05),
    }


def holm(p_values: dict[str, float]) -> dict[str, dict]:
    """Holm-Bonferroni：返回每个比较的原始 p、校正 p 与是否显著。"""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, dict] = {}
    running = 0.0
    for rank, (name, p) in enumerate(items):
        value = min(1.0, p * (m - rank))
        running = max(running, value)
        adjusted[name] = {
            "p_raw": round(float(p), 6),
            "p_holm": round(float(running), 6),
            "significant_0.05": bool(running < 0.05),
        }
    return adjusted
