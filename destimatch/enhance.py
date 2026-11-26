"""L15 查询增强：自然语言/结构化 → 词项 → 校验 → 融合。

模型的输出只被当作“候选词项”，Python 负责校验：
- 词项必须在 03 的词表里；
- 权重截断到 1/2/3 三档；
- 最多 8 个，去重；
- JSON 解析失败要显式记录，并退回规则增强。

没有 API key 时使用 ``offline-rules``，记录里标 ``synthetic=true``。
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np

from . import config
from .corpus import Corpus
from .llm import Cache, ChatLLM, LLMConfig, LLMError, api_key
from .query import tfidf_vector
from .terms import format_vocabulary

PROMPT_VERSION = "destimatch-enhance-v1"
MAX_EXPANDED = 8

SYSTEM_PROMPT = (
    "You are the query encoder of DestiMatch, a city-similarity search engine built on "
    "OpenStreetMap tags. Convert the user's travel request into OpenStreetMap tag terms. "
    "Use ONLY terms from the supplied vocabulary. Do not invent tags, do not answer the "
    "request, and do not explain. Return one JSON object and nothing else."
)

# 规则增强的短语表；键按长度从长到短匹配，避免 “bar” 命中 “barcelona”。
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "old town": ("historic=citywalls", "historic=city_gate", "historic=monument"),
    "theme park": ("tourism=theme_park",),
    "water park": ("leisure=water_park",),
    "cable car": ("aerialway=cable_car", "aerialway=gondola", "aerialway=chair_lift"),
    "hot spring": ("natural=hot_spring",),
    "night market": ("amenity=marketplace", "shop=gift"),
    "street food": ("amenity=marketplace", "amenity=restaurant"),
    "fine dining": ("amenity=restaurant",),
    "art museum": ("tourism=museum", "tourism=gallery"),
    "science museum": ("tourism=museum",),
    "amusement park": ("tourism=theme_park",),
    "national park": ("leisure=nature_reserve", "natural=peak"),
    "city walk": ("historic=monument", "leisure=park", "historic=city_gate"),
    "mountain": ("natural=peak",),
    "mountains": ("natural=peak",),
    "hiking": ("sport=hiking", "natural=peak"),
    "hike": ("sport=hiking", "natural=peak"),
    "beach": ("natural=beach",),
    "beaches": ("natural=beach",),
    "coast": ("natural=beach", "natural=bay"),
    "seaside": ("natural=beach", "natural=bay"),
    "island": ("natural=bay", "natural=beach"),
    "lake": ("natural=bay",),
    "waterfall": ("natural=waterfall",),
    "cave": ("natural=cave_entrance",),
    "glacier": ("natural=glacier",),
    "viewpoint": ("tourism=viewpoint",),
    "view": ("tourism=viewpoint",),
    "museum": ("tourism=museum",),
    "museums": ("tourism=museum",),
    "gallery": ("tourism=gallery", "shop=art"),
    "art": ("tourism=artwork", "tourism=gallery", "shop=art"),
    "artwork": ("tourism=artwork",),
    "attraction": ("tourism=attraction",),
    "landmark": ("tourism=attraction", "historic=monument"),
    "zoo": ("tourism=zoo",),
    "aquarium": ("tourism=aquarium",),
    "castle": ("historic=castle", "historic=fort"),
    "fort": ("historic=fort", "historic=castle"),
    "fortress": ("historic=fort", "historic=castle"),
    "ruins": ("historic=ruins", "historic=archaeological_site"),
    "archaeological": ("historic=archaeological_site",),
    "archaeology": ("historic=archaeological_site",),
    "monument": ("historic=monument", "historic=memorial"),
    "memorial": ("historic=memorial",),
    "heritage": ("historic=heritage", "historic=building"),
    "palace": ("historic=palace", "historic=manor"),
    "manor": ("historic=manor", "historic=palace"),
    "tower": ("historic=tower", "historic=bell_tower"),
    "bridge": ("historic=bridge",),
    "fountain": ("historic=fountain",),
    "church": ("amenity=place_of_worship", "historic=church"),
    "cathedral": ("amenity=place_of_worship", "historic=cathedral"),
    "temple": ("amenity=place_of_worship", "historic=temple"),
    "mosque": ("amenity=place_of_worship", "historic=mosque"),
    "synagogue": ("amenity=place_of_worship", "historic=synagogue"),
    "monastery": ("historic=monastery",),
    "worship": ("amenity=place_of_worship",),
    "restaurant": ("amenity=restaurant",),
    "restaurants": ("amenity=restaurant",),
    "food": ("amenity=restaurant", "amenity=cafe", "shop=bakery"),
    "eat": ("amenity=restaurant", "amenity=cafe"),
    "dining": ("amenity=restaurant",),
    "cafe": ("amenity=cafe",),
    "coffee": ("amenity=cafe",),
    "bar": ("amenity=bar", "amenity=pub"),
    "pub": ("amenity=pub",),
    "nightlife": ("amenity=nightclub", "amenity=bar", "amenity=pub"),
    "club": ("amenity=nightclub",),
    "market": ("amenity=marketplace",),
    "theatre": ("amenity=theatre",),
    "theater": ("amenity=theatre",),
    "cinema": ("amenity=cinema",),
    "casino": ("amenity=casino",),
    "spa": ("leisure=spa", "amenity=spa", "tourism=spa_resort"),
    "sauna": ("leisure=sauna", "leisure=spa"),
    "park": ("leisure=park", "leisure=nature_reserve"),
    "garden": ("leisure=garden",),
    "gardens": ("leisure=garden",),
    "nature": ("leisure=nature_reserve", "natural=peak", "leisure=park"),
    "nature reserve": ("leisure=nature_reserve",),
    "marina": ("leisure=marina",),
    "stadium": ("leisure=stadium",),
    "golf": ("sport=golf", "leisure=golf_course"),
    "ski": ("sport=skiing", "aerialway=cable_car", "aerialway=chair_lift"),
    "skiing": ("sport=skiing",),
    "diving": ("sport=diving",),
    "dive": ("sport=diving",),
    "surf": ("sport=surfing", "natural=beach"),
    "surfing": ("sport=surfing",),
    "climb": ("sport=climbing", "natural=peak"),
    "climbing": ("sport=climbing",),
    "cycle": ("sport=cycling",),
    "cycling": ("sport=cycling",),
    "shopping": ("shop=mall", "shop=department_store", "shop=clothes"),
    "shop": ("shop=department_store", "shop=mall", "shop=gift"),
    "souvenir": ("shop=souvenir", "shop=gift"),
    "gift": ("shop=gift", "shop=souvenir"),
    "book": ("shop=books",),
    "books": ("shop=books",),
    "bakery": ("shop=bakery", "amenity=cafe"),
    "clothes": ("shop=clothes",),
    "jewellery": ("shop=jewellery", "shop=art"),
    "hotel": ("tourism=hotel",),
    "hostel": ("tourism=hostel",),
    "camp": ("tourism=camp_site", "tourism=caravan_site"),
    "camping": ("tourism=camp_site", "tourism=caravan_site"),
    "apartment": ("tourism=apartment",),
    "resort": ("tourism=resort", "tourism=spa_resort"),
    "family": ("tourism=zoo", "tourism=aquarium", "tourism=theme_park", "leisure=water_park"),
    "romantic": ("tourism=viewpoint", "leisure=garden", "historic=castle"),
    "quiet": ("leisure=park", "leisure=garden", "leisure=nature_reserve"),
}

_SIBLINGS = {
    "tourism=museum": ("tourism=gallery", "tourism=artwork"),
    "tourism=gallery": ("tourism=museum", "shop=art"),
    "tourism=artwork": ("tourism=gallery", "tourism=museum"),
    "tourism=attraction": ("historic=monument", "tourism=viewpoint"),
    "historic=castle": ("historic=fort", "historic=citywalls"),
    "historic=fort": ("historic=castle", "historic=citywalls"),
    "historic=ruins": ("historic=archaeological_site",),
    "historic=monument": ("historic=memorial", "historic=heritage"),
    "historic=church": ("amenity=place_of_worship", "historic=monastery"),
    "amenity=restaurant": ("amenity=cafe", "amenity=bar"),
    "amenity=cafe": ("amenity=restaurant", "shop=bakery"),
    "amenity=bar": ("amenity=pub", "amenity=nightclub"),
    "natural=beach": ("natural=bay",),
    "leisure=park": ("leisure=garden", "leisure=nature_reserve"),
    "leisure=garden": ("leisure=park",),
    "shop=gift": ("shop=souvenir",),
    "shop=souvenir": ("shop=gift",),
    "sport=skiing": ("aerialway=cable_car", "aerialway=chair_lift"),
    "sport=hiking": ("natural=peak",),
    "sport=surfing": ("natural=beach",),
}


def _sha256(payload: dict) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_key(
    corpus: Corpus,
    query: str,
    mode: str,
    provider: str,
    model: str,
) -> str:
    return _sha256(
        {
            "prompt": PROMPT_VERSION,
            "query": query,
            "mode": mode,
            "provider": provider,
            "model": model,
            "vocab": corpus.meta.get("matrix_tfidf_sha256", ""),
            "n_terms": corpus.n_terms,
        }
    )


def build_messages(
    corpus: Corpus,
    query: str,
    mode: str,
    original_prefs: dict[str, float] | None = None,
) -> list[dict]:
    original = ""
    if original_prefs:
        original = "\n".join(f"- {term} (weight {weight:g})" for term, weight in sorted(original_prefs.items()))
    if mode == "structured":
        task = (
            "The user already supplied the ORIGINAL TERMS. Keep their intent and add at most "
            "3 related terms that are missing. Do not replace the original terms."
        )
    else:
        task = (
            "Translate the travel request into 3–6 concrete facility terms. Prefer distinctive "
            "terms (for example a cable car or a hot spring) over ubiquitous ones."
        )
    user = f"""TRAVEL REQUEST:
{query}

ORIGINAL TERMS:
{original or "(none)"}

TASK:
{task}

VOCABULARY (only these key=value terms are allowed):
{format_vocabulary(corpus.vocab)}

Return JSON exactly in this shape:
{{"terms": [{{"term": "key=value", "weight": 1}}, ...]}}

Rules:
- weight is an integer 1, 2 or 3 (1 optional, 2 important, 3 essential).
- 3 to 6 terms, no duplicates.
- Never output a term outside the vocabulary.
- Output JSON only; no markdown, no explanation."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _coerce_weight(value) -> int:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value <= 1:
            return 1
        if value <= 2:
            return 2
        return 3
    text = str(value).strip().lower()
    if text in ("low", "optional", "1"):
        return 1
    if text in ("medium", "important", "2"):
        return 2
    if text in ("high", "essential", "3"):
        return 3
    try:
        number = float(text)
    except ValueError:
        return 2
    return _coerce_weight(number)


def _resolve_term(term: str, corpus: Corpus) -> str | None:
    term = re.sub(r"\s*=\s*", "=", term.strip().lower())
    term = re.sub(r"\s+", "_", term)
    if term in corpus.term_index:
        return term
    if "=" in term:
        return None
    matches = sorted(t for t in corpus.vocab if t.split("=", 1)[1] == term)
    return matches[0] if len(matches) == 1 else None


def parse_enhancement(text: str, corpus: Corpus) -> dict:
    """解析模型输出；任何不合规的词项都被丢弃并计数。"""
    raw = text
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    payload = None
    invalid_json = False
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            invalid_json = True

    terms: dict[str, int] = {}
    dropped: list[dict] = []
    if isinstance(payload, dict):
        items = payload.get("terms", [])
        if isinstance(items, dict):
            items = [{"term": k, "weight": v} for k, v in items.items()]
        if not isinstance(items, list):
            invalid_json = True
            items = []
        if isinstance(items, list):
            for item in items:
                if isinstance(item, str):
                    raw_term, raw_weight = item, 2
                elif isinstance(item, dict):
                    raw_term = item.get("term") or item.get("name") or item.get("tag")
                    raw_weight = item.get("weight", 2)
                else:
                    dropped.append({"term": str(item), "reason": "bad_item"})
                    continue
                if not isinstance(raw_term, str):
                    dropped.append({"term": str(raw_term), "reason": "bad_term"})
                    continue
                term = _resolve_term(raw_term, corpus)
                if term is None:
                    dropped.append({"term": raw_term, "reason": "not_in_vocab"})
                    continue
                terms[term] = max(terms.get(term, 0), _coerce_weight(raw_weight))
    else:
        invalid_json = True

    # JSON 失败时用正则兜底，仍然逐项校验。
    if not terms:
        for match in re.finditer(r"([a-z_]+=[a-z0-9_]+)\s*(?:[:=]\s*([0-9.]+))?", text.lower()):
            term = _resolve_term(match.group(1), corpus)
            if term is None:
                dropped.append({"term": match.group(1), "reason": "not_in_vocab"})
                continue
            terms[term] = max(terms.get(term, 0), _coerce_weight(match.group(2) or 2))

    trimmed = dict(sorted(terms.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_EXPANDED])
    for term in terms.keys() - trimmed.keys():
        dropped.append({"term": term, "reason": "over_limit"})
    return {
        "terms": trimmed,
        "dropped": dropped,
        "invalid_json": invalid_json,
        "raw": raw,
    }


def offline_enhance(
    query: str,
    corpus: Corpus,
    original_prefs: dict[str, float] | None = None,
) -> dict:
    """确定性的规则增强；没有 key 或模型输出不可用时使用。"""
    text = query.lower()
    found: Counter = Counter()

    # 先抽显式 key=value
    for match in re.finditer(r"([a-z_]+=[a-z0-9_]+)", text):
        term = _resolve_term(match.group(1), corpus)
        if term:
            found[term] = max(found[term], 3)

    # 再按短语匹配；长短语优先，避免子串误命中。
    for phrase in sorted(_SYNONYMS, key=len, reverse=True):
        if re.search(r"(?<![a-z])" + re.escape(phrase) + r"s?(?![a-z])", text):
            for term in _SYNONYMS[phrase]:
                if term in corpus.term_index:
                    found[term] = max(found[term], 2)

    # 结构化查询：补同族词项
    if original_prefs:
        for term in original_prefs:
            for sibling in _SIBLINGS.get(term, ()):
                if sibling in corpus.term_index:
                    found[sibling] = max(found[sibling], 1)

    terms = dict(sorted(found.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_EXPANDED])
    return {
        "terms": terms,
        "dropped": [],
        "invalid_json": False,
        "raw": "",
        "provider": "offline-rules",
        "synthetic": True,
        "note": "规则增强；不是模型输出。设置 DESTIMATCH_LLM_KEY 后可换成 api。",
    }


def run_enhancement(
    corpus: Corpus,
    *,
    query: str,
    original_prefs: dict[str, float] | None = None,
    mode: str = "natural",
    provider: str = "auto",
    alpha: float = 0.5,
    use_cache: bool = True,
    config_path: Path | str = config.LLM_CONFIG,
) -> dict:
    """执行增强并返回可写入日志的完整记录。"""
    if not 0.0 <= alpha <= 2.0:
        raise ValueError("alpha 必须在 0–2")
    key = api_key()
    chosen = provider
    if provider == "auto":
        chosen = "api" if key else "offline-rules"
    if provider == "llm":
        chosen = "api"
    if chosen == "api" and not key:
        raise ValueError(
            "没有检测到 API key；先 export DESTIMATCH_LLM_KEY=...，"
            "或用 --provider offline 运行规则增强"
        )

    llm_config = LLMConfig.from_file(config_path)
    cache = Cache(config.ENHANCE_CACHE, enabled=use_cache)
    model_name = llm_config.model if chosen == "api" else "rules"
    key_hash = cache_key(corpus, query, mode, chosen, model_name)

    cached = cache.get(key_hash)
    messages: list[dict] = []
    if cached is not None:
        parsed = cached["parsed"]
        response = cached.get("response")
        messages = (response or {}).get("messages", [])
        cached_flag = True
        fallback = cached.get("fallback_reason")
    else:
        cached_flag = False
        fallback = None
        response = None
        if chosen == "api":
            client = ChatLLM(llm_config, key or "")
            messages = build_messages(corpus, query, mode, original_prefs)
            try:
                response = client.complete(messages, max_tokens=256)
                parsed = parse_enhancement(response["text"], corpus)
                if not parsed["terms"]:
                    raise ValueError("模型没有返回词表内词项")
            except (LLMError, ValueError, KeyError) as error:
                fallback = f"{type(error).__name__}: {error}"
                parsed = offline_enhance(query, corpus, original_prefs)
                chosen = "offline-rules(fallback)"
        else:
            messages = build_messages(corpus, query, mode, original_prefs)
            parsed = offline_enhance(query, corpus, original_prefs)

        cache.put(
            key_hash,
            {
                "key": key_hash,
                "parsed": parsed,
                "response": response,
                "fallback_reason": fallback,
                "provider": chosen,
                "synthetic": parsed.get("synthetic", False),
                "prompt_version": PROMPT_VERSION,
                "model": model_name,
            },
        )

    expanded = {t: float(w) for t, w in parsed["terms"].items()}
    fused_terms = dict(original_prefs or {})
    for term, weight in expanded.items():
        fused_terms[term] = max(fused_terms.get(term, 0.0), float(weight))

    # 融合在向量层完成：q = normalize(q_orig + alpha * q_exp)，再做余弦。
    if original_prefs:
        q_orig = tfidf_vector(original_prefs, corpus)
    else:
        q_orig = np.zeros(corpus.n_terms, dtype=np.float32)
    if expanded:
        q_exp = tfidf_vector(expanded, corpus)
    else:
        q_exp = np.zeros(corpus.n_terms, dtype=np.float32)
    fused = q_orig + alpha * q_exp
    norm = float(np.linalg.norm(fused))
    if norm == 0:
        raise ValueError("原查询与增强词项都为空，无法融合")
    fused = fused / norm

    return {
        "query": query,
        "mode": mode,
        "provider": chosen,
        "synthetic": bool(parsed.get("synthetic", False)),
        "prompt_version": PROMPT_VERSION,
        "cache_key": key_hash,
        "cached": cached_flag,
        "alpha": alpha,
        "original_terms": {t: round(float(w), 3) for t, w in (original_prefs or {}).items()},
        "expanded_terms": {t: int(w) for t, w in parsed["terms"].items()},
        "fused_terms": {t: round(float(w), 3) for t, w in fused_terms.items()},
        "dropped": parsed.get("dropped", []),
        "invalid_json": parsed.get("invalid_json", False),
        "fallback_reason": fallback,
        "messages": messages,
        "response": response,
        "query_vector": fused,
        "parsed": parsed,
    }
