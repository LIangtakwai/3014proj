import collections
import csv
import glob
import json
import os
import time

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
POI_DIR = os.path.join(BASE, "data", "pois")
CSV_PATH = os.path.join(ROOT, "01_城市清单", "cities_1000.csv")
OUT = os.path.join(BASE, "数据清单.md")

KEYS = ("tourism", "historic", "amenity", "natural", "leisure", "shop", "sport", "aerialway")

meta = {}
with open(CSV_PATH, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        meta[r["geonameid"]] = (r["name"], r["country"])

rows = []                 # 每座城一行
term_cities = collections.Counter()   # 词项出现在多少座城
term_pois = collections.Counter()     # 词项一共多少个 POI
total_pois = 0
total_bytes = 0

for p in sorted(glob.glob(os.path.join(POI_DIR, "*.json"))):
    cid = os.path.basename(p)[:-5]
    name, cc = meta.get(cid, (cid, "?"))
    size = os.path.getsize(p)
    total_bytes += size
    terms = collections.Counter()
    n = 0
    try:
        with open(p, encoding="utf-8") as f:
            for e in json.load(f).get("elements", []):
                n += 1
                t = e.get("tags", {})
                for k in KEYS:
                    if k in t:
                        terms[f"{k}={t[k]}"] += 1
    except Exception:
        rows.append((name, cc, cid, -1, size, 0))
        continue
    total_pois += n
    for term, c in terms.items():
        term_cities[term] += 1
        term_pois[term] += c
    rows.append((name, cc, cid, n, size, len(terms)))

rows.sort(key=lambda r: -r[3])
n_city = len(rows)
low = [r for r in rows if 0 <= r[3] < 500]

lines = []
add = lines.append
add("# 02 抓取结果清单")
add("")
add(f"> 本文件由 `make_index.py` 自动生成，生成时间 {time.strftime('%Y-%m-%d %H:%M')}。")
add("> 抓取仍在进行时，重跑该脚本即可刷新统计；**数据本身不会被改动**。")
add("")
add("## 一、概览")
add("")
add("| 项目 | 数值 |")
add("| --- | --- |")
add(f"| 已抓城市 | **{n_city}** / 1000 |")
add(f"| POI 总数 | **{total_pois:,}** |")
add(f"| 占用空间 | **{total_bytes / 1024 / 1024:.0f} MB** |")
add(f"| 词项种类 | {len(term_cities)} |")
add(f"| 平均每城 POI | {total_pois // max(n_city, 1):,} |")
add(f"| 抓取方式 | Overpass API，一城一请求，`out tags center` |")
add("")
add("## 二、文件形式")
add("")
add("```")
add("02_抓取POI/data/pois/<geonameid>.json    每座城市一个文件")
add("02_抓取POI/data/crawl_log.jsonl          每次请求的日志（时间/状态/体积/耗时）")
add("```")
add("")
add("单个文件的结构：")
add("")
add("```json")
add("{")
add('  "version": 0.6,')
add('  "generator": "Overpass API ...",')
add('  "osm3s": {"timestamp_osm_base": "...", "copyright": "... ODbL"},')
add('  "elements": [')
add('    {"type": "node", "id": 49519667,')
add('     "lat": 45.4362702, "lon": 12.3407469,')
add('     "tags": {"name": "Albergo Locanda Silva", "tourism": "guest_house"}}')
add("  ]")
add("}")
add("```")
add("")
add("| 字段 | 含义 | 下游怎么用 |")
add("| --- | --- | --- |")
add("| `elements[].id` | OSM 元素编号 | 去重主键 |")
add("| `elements[].lat` / `lon` | 坐标 | 换半径重算、地图可视化；**检索本身不用** |")
add("| `elements[].tags` | 标签字典 | **核心**：转成词项的唯一来源 |")
add("| `tags.tourism` 等八类 | 类别标签 | 词项，如 `tourism=museum` |")
add("| `tags.name` | 名称 | 结果展示、人工核对 |")
add("| `tags.wikidata` | 维基数据编号 | 以后做知名度加权可用 |")
add("")
add("## 三、每座城市")
add("")
add("| # | 城市 | 国家 | geonameid | POI 数 | 文件大小 | 词项数 |")
add("| ---: | --- | --- | --- | ---: | ---: | ---: |")
for i, (name, cc, cid, n, size, nt) in enumerate(rows, 1):
    add(f"| {i} | {name} | {cc} | {cid} | {n:,} | {size/1024/1024:.2f} MB | {nt} |")
add("")
if low:
    add("### POI 偏少的城市（< 500 个，后续评测建议单列）")
    add("")
    add(", ".join(f"{r[0]}({r[3]})" for r in low))
    add("")
add("## 四、词项统计")
add("")
add("| 词项 | 出现的城市数 | POI 总数 |")
add("| --- | ---: | ---: |")
for term, c in term_cities.most_common(40):
    add(f"| `{term}` | {c} | {term_pois[term]:,} |")
add("")
add(f"（共 {len(term_cities)} 个词项，此处只列前 40）")
add("")
add("## 五、下游怎么用")
add("")
add("后续的检索代码**直接读 `data/pois/*.json` 即可，不需要重新抓取**：")
add("")
add("```python")
add("import json, glob, collections")
add("")
add("KEYS = (\"tourism\", \"historic\", \"amenity\", \"natural\",")
add("        \"leisure\", \"shop\", \"sport\", \"aerialway\")")
add("")
add("for path in glob.glob(\"02_抓取POI/data/pois/*.json\"):")
add("    counts = collections.Counter()")
add("    for poi in json.load(open(path, encoding=\"utf-8\"))[\"elements\"]:")
add("        tags = poi.get(\"tags\", {})")
add("        for k in KEYS:")
add("            if k in tags:")
add("                counts[f\"{k}={tags[k]}\"] += 1")
add("    # counts 就是这座城市的一行向量（词项 → 数量）")
add("```")
add("")
add("注意两点：")
add("")
add("1. **数 POI，不是数标签**：一个 POI 可能同时有 `tourism=attraction` 和 `amenity=theatre`，两个词项各加 1 次。")
add("2. **别重复计数**：只统计 `KEYS` 里的八类，其余标签（`addr:*`、`phone`、`opening_hours`）与检索无关。")
add("")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"已生成 {OUT}")
print(f"城市 {n_city} 座，POI {total_pois:,} 个，{total_bytes/1024/1024:.0f} MB，词项 {len(term_cities)} 个")