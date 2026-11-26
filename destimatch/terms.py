"""把 OSM 标签值规范成可比较的词项。

index.json 里的键是原始 ``key=value`` 字符串。值可能带大小写、空格、
括号注释、分号分隔的多值，甚至中文/韩文地名。这里统一成
``key=value``，value 只留 ``[a-z0-9_]``；无法规范化的值直接丢弃，
并在构建报告里计数。
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Mapping

from .config import KEYS, STATUS_VALUES, VALUE_WHITELIST

_WS = re.compile(r"\s+")
_NON = re.compile(r"[^a-z0-9]+")
_PAREN = re.compile(r"\s*\([^)]*\)")


def split_value(value: str) -> list[str]:
    """拆分多值标签并规范化。

    ``"soccer;basketball"`` -> ``["soccer", "basketball"]``；
    ``"cinema (secondary)"`` -> ``["cinema"]``；
    含非 ASCII 的值（如中文地名）会被清空后丢弃。
    """
    text = _PAREN.sub("", value.lower()).strip()
    out: list[str] = []
    for chunk in re.split(r"[;,/]", text):
        token = _NON.sub("_", chunk.strip()).strip("_")
        # 纯数字值（如 sport=9pin 里的 9）不是有意义的词项；
        # 但 9pin 这种会保留，因为整体不是纯数字。
        if token and not token.isdigit():
            out.append(token)
    return out


def normalize_term(raw: str) -> list[str]:
    """``"Sport=Soccer;Basketball"`` -> ``["sport=soccer", "sport=basketball"]``。"""
    if not isinstance(raw, str) or "=" not in raw:
        return []
    key, value = raw.split("=", 1)
    key = key.strip().lower()
    if key not in KEYS:
        return []
    if value.strip().lower() in STATUS_VALUES:
        return []
    values = [v for v in split_value(value) if v not in STATUS_VALUES]
    allowed = VALUE_WHITELIST.get(key)
    if allowed is not None:
        values = [v for v in values if v in allowed]
    # 去重：同一 POI 的同一个值只算一次
    seen: set[str] = set()
    out = []
    for value in values:
        term = f"{key}={value}"
        if term not in seen:
            seen.add(term)
            out.append(term)
    return out


def normalize_counts(raw_terms: Mapping[str, int]) -> tuple[Counter, Counter]:
    """把一座城市 ``term -> POI 数`` 规范化。

    返回 ``(terms, dropped)``；``dropped`` 记录被丢弃的原始词项数，
    便于在 meta.json 里解释词表为什么从 2760 缩到几百。
    """
    terms: Counter = Counter()
    dropped: Counter = Counter()
    for raw, count in raw_terms.items():
        normalized = normalize_term(raw)
        if not normalized:
            dropped["non_ascii_or_offwhitelist"] += 1
            continue
        if len(normalized) > 1:
            dropped["multi_value_split"] += 1
        for term in normalized:
            terms[term] += int(count)
    return terms, dropped


def term_key(term: str) -> str:
    return term.split("=", 1)[0]


def term_value(term: str) -> str:
    return term.split("=", 1)[1]


def group_by_key(terms: Iterable[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {k: [] for k in KEYS}
    for term in terms:
        groups.setdefault(term_key(term), []).append(term_value(term))
    for values in groups.values():
        values.sort()
    return groups


def format_vocabulary(terms: Iterable[str]) -> str:
    """给 LLM 提示词用的紧凑词表：按 key 分组，逗号分隔。"""
    groups = group_by_key(terms)
    lines = []
    for key in KEYS:
        values = groups.get(key) or []
        if values:
            lines.append(f"{key}: " + ", ".join(values))
    return "\n".join(lines)
