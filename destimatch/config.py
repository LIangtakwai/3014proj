"""路径与数据契约的单一来源。

所有脚本按自身位置定位项目根目录，因此在哪个目录运行都一样。
"""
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

# 抓取时保留的八类标签；与 02_抓取POI/fetch_pois.py 的 KEEP 保持一致。
KEYS = ("tourism", "historic", "amenity", "natural", "leisure", "shop", "sport", "aerialway")

# 02 的 Overpass 查询已经按值收窄过；早期数据里仍混有银行、停车场、
# 超市等无关值，这里在表示层再收一次口，保证矩阵只描述“旅行设施”。
VALUE_WHITELIST = {
    "tourism": None,       # 全部 tourism 值都保留
    "historic": None,      # 全部 historic 值都保留
    "aerialway": None,     # 全部 aerialway 值都保留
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

# 生命周期/布尔值不是设施类型，留在词表里只会制造噪声。
STATUS_VALUES = frozenset(
    "yes no abandoned construction disused proposed demolished closed temporary".split()
)

MIN_DF = 5          # 出现在少于 5 座城市的词项被丢掉
TOP_K = 10          # 默认返回城市数
POOL_K = 30         # 两跳第一跳候选池
