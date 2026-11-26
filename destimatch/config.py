from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CITY_CSV = ROOT / "01_城市清单" / "cities_1000.csv"
INDEX_JSON = ROOT / "02_抓取POI" / "index.json"
POI_DIR = ROOT / "02_抓取POI" / "data" / "pois"

STAGE03 = ROOT / "03_表示与矩阵"
STAGE04 = ROOT / "04_检索"
STAGE05 = ROOT / "05_增强与多跳"
STAGE06 = ROOT / "06_评测"

ARTIFACTS = STAGE03 / "artifacts"
MATRIX_TFIDF = ARTIFACTS / "matrix_tfidf.npz"
MATRIX_TFDF = ARTIFACTS / "matrix_tfdf.npz"
COUNTS_NPZ = ARTIFACTS / "counts.npz"
VOCAB_JSON = ARTIFACTS / "vocab.json"
CITIES_CSV = ARTIFACTS / "cities.csv"
META_JSON = ARTIFACTS / "meta.json"

QUERY_LOG = STAGE04 / "logs" / "queries.jsonl"
ENHANCE_LOG = STAGE05 / "logs" / "runs.jsonl"
ENHANCE_CACHE = STAGE05 / "cache" / "enhance"
LLM_CONFIG = STAGE05 / "llm_config.json"

EVAL_DIR = STAGE06 / "results"

KEYS = ("tourism", "historic", "amenity", "natural", "leisure", "shop", "sport", "aerialway")

VALUE_WHITELIST = {
    "tourism": None,
    "historic": None,
    "aerialway": None,
    "leisure": frozenset(
        "park garden nature_reserve stadium marina water_park golf_course spa sauna".split()
    ),
    "amenity": frozenset(
        "restaurant cafe bar pub nightclub theatre cinema marketplace "
        "arts_centre casino spa place_of_worship".split()
    ),
    "natural": frozenset(
        "beach peak waterfall bay hot_spring cave_entrance glacier".split()
    ),
    "shop": frozenset(
        "gift souvenir mall department_store art books bakery clothes jewellery".split()
    ),
    "sport": frozenset("skiing diving surfing golf climbing hiking cycling".split()),
}

STATUS_VALUES = frozenset(
    "yes no abandoned construction disused proposed demolished closed temporary".split()
)

MIN_DF = 5
TOP_K = 10
POOL_K = 30
