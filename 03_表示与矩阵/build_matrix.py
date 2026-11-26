#!/usr/bin/env python3
"""03 表示与矩阵：词项规范化 → df/idf → TF-IDF / TF-DF 矩阵。

用法：
    python3 03_表示与矩阵/build_matrix.py
    python3 03_表示与矩阵/build_matrix.py --min-df 5 --show-terms 30
    python3 03_表示与矩阵/build_matrix.py --verify
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from destimatch import config  # noqa: E402
from destimatch import corpus as corpus_io  # noqa: E402


def print_report(corpus) -> None:
    meta = corpus.meta
    print("=" * 72)
    print("DestiMatch · 03 表示与矩阵")
    print("=" * 72)
    print(f"城市清单        {meta['cities_in_list']} 座（冻结）")
    print(f"index.json      {meta['cities_in_index']} 座")
    print(f"实际入矩阵      {meta['cities_used']} 座")
    if meta["missing_cities"]:
        print(f"缺抓取          {', '.join(meta['missing_cities'])}")
    print(f"词项（原始）    {meta['raw_terms_total']} 个")
    print(f"词项（规范化）  {meta['vocab_before_min_df']} 个")
    print(f"词项（df>={corpus.params['min_df']}） {meta['vocab_after_min_df']} 个")
    print(f"矩阵            {meta['cities_used']} × {meta['vocab_after_min_df']}，"
          f"非零 {meta['nnz']:,}，密度 {meta['density']:.2%}")
    print(f"每城保留词项    min {meta['terms_per_city']['min']} / "
          f"mean {meta['terms_per_city']['mean']} / max {meta['terms_per_city']['max']}")
    print(f"全零行          {meta['zero_rows']}")
    print(f"TF 分布         1 + ln(count)，范围 {meta['tf']['min']}–{meta['tf']['max']:,}，"
          f"中位 {meta['tf']['median']:.1f}")
    print(f"df 分布         {meta['df']['min']}–{meta['df']['max']}，中位 {meta['df']['median']:.0f}")
    print(f"行范数          {meta['row_norm_min']}–{meta['row_norm_max']}（应为 0/1）")
    print()
    print("前 15 个高频词项：")
    print(f"  {'df':>5}  {'idf':>6}  {'总 POI':>10}  词项")
    for row in corpus_io.summarize_terms(corpus, 15):
        print(f"  {row['df']:>5}  {row['idf']:>6.3f}  {row['total']:>10,}  {row['term']}")
    print()
    print("校验：")
    import numpy as np

    norms = np.linalg.norm(corpus.tfidf, axis=1)
    bad = int(((norms > 1e-5) & (abs(norms - 1.0) > 1e-4)).sum())
    print(f"  - 归一化异常行 {bad}（0 视为通过）")
    print(f"  - tfidf sha256 {meta['matrix_tfidf_sha256'][:16]}…")
    print(f"  - tfdf  sha256 {meta['matrix_tfdf_sha256'][:16]}…")
    print()
    print("产物：")
    for name in ("tfidf", "tfdf", "counts", "vocab", "cities", "meta"):
        print(f"  - {getattr(config, {'tfidf': 'MATRIX_TFIDF', 'tfdf': 'MATRIX_TFDF', 'counts': 'COUNTS_NPZ', 'vocab': 'VOCAB_JSON', 'cities': 'CITIES_CSV', 'meta': 'META_JSON'}[name])}")


def verify() -> int:
    corpus = corpus_io.load()
    expected = corpus.meta.get("matrix_tfidf_sha256")
    actual = corpus_io.matrix_manifest(corpus)["tfidf_sha256"]
    ok = expected == actual
    print(f"tfidf 指纹：{'一致' if ok else '不一致'}")
    print(f"  记录 {expected}")
    print(f"  实际 {actual}")
    print(f"城市 {corpus.n_cities} / 词项 {corpus.n_terms}")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="构建 DestiMatch 的 TF-IDF / TF-DF 矩阵")
    parser.add_argument("--min-df", type=int, default=config.MIN_DF, help="词项最少出现在多少座城市")
    parser.add_argument("--show-terms", type=int, default=15, help="展示多少个高频词项")
    parser.add_argument("--json", action="store_true", help="输出 meta.json 内容")
    parser.add_argument("--verify", action="store_true", help="只校验已有矩阵指纹")
    args = parser.parse_args()

    if args.verify:
        return verify()

    if args.min_df < 1:
        parser.error("--min-df 必须 >= 1")
    corpus = corpus_io.build(min_df=args.min_df)
    paths = corpus_io.save(corpus)

    if args.json:
        print(json.dumps(corpus.meta, ensure_ascii=False, indent=1))
    else:
        print_report(corpus)
        print(f"\n已写入 {paths['meta'].parent}/（{len(paths)} 个文件）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
