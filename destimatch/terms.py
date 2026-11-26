from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Mapping

from .config import KEYS, STATUS_VALUES, VALUE_WHITELIST

_WS = re.compile(r"\s+")
_NON = re.compile(r"[^a-z0-9]+")
_PAREN = re.compile(r"\s*\([^)]*\)")

def split_value(value: str) -> list[str]:
    """拆分多值标签。"""
    text = _PAREN.sub("", value.lower()).strip()
    out: list[str] = []
    for chunk in re.split(r"[;,/]", text):
        token = _NON.sub("_", chunk.strip()).strip("_")

        if token and not token.isdigit():
            out.append(token)
    return out

def normalize_term(raw: str) -> list[str]:
    """把原始标签规范成词项。"""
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

    seen: set[str] = set()
    out = []
    for value in values:
        term = f"{key}={value}"
        if term not in seen:
            seen.add(term)
            out.append(term)
    return out

def normalize_counts(raw_terms: Mapping[str, int]) -> tuple[Counter, Counter]:
    """规范化一座城市的词项计数。"""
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
    """取词项的 key。"""
    return term.split("=", 1)[0]

def term_value(term: str) -> str:
    """取词项的 value。"""
    return term.split("=", 1)[1]

def group_by_key(terms: Iterable[str]) -> dict[str, list[str]]:
    """按 key 分组。"""
    groups: dict[str, list[str]] = {k: [] for k in KEYS}
    for term in terms:
        groups.setdefault(term_key(term), []).append(term_value(term))
    for values in groups.values():
        values.sort()
    return groups

def format_vocabulary(terms: Iterable[str]) -> str:
    """生成提示词用的紧凑词表。"""
    groups = group_by_key(terms)
    lines = []
    for key in KEYS:
        values = groups.get(key) or []
        if values:
            lines.append(f"{key}: " + ", ".join(values))
    return "\n".join(lines)
