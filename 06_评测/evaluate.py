#!/usr/bin/env python3
"""06 评测：三组查询、指标、显著性、失败归因与复现检查。

用法：
    python3 06_评测/evaluate.py --split test
    python3 06_评测/evaluate.py --suite loo --split test --limit 50
    python3 06_评测/evaluate.py --suite multihop --split all
    python3 06_评测/evaluate.py --split test --reproduce
    python3 06_评测/evaluate.py --verify

默认在验证集上调 BM25 的 (k1,b) 与增强融合系数 alpha，再只在测试集上报指标。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from destimatch import config  # noqa: E402
from destimatch import corpus as corpus_io  # noqa: E402
from destimatch import evaluate as eval_lib  # noqa: E402
from destimatch import metrics as metric_lib  # noqa: E402

SUITE_NAMES = {"loo": "留一标签", "profiles": "人工 profile", "multihop": "多跳"}


def select(queries: list[dict], suite: str, split: str, limit: int) -> list[dict]:
    if suite != "all":
        queries = [q for q in queries if q["suite"] == suite]
    if split != "all":
        queries = [q for q in queries if q["split"] == split]
    if limit:
        queries = queries[:limit]
    return queries


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def write_report(path: Path, payload: dict) -> None:
    meta = payload["meta"]
    agg = payload["metrics"]
    lines = [
        "# DestiMatch · 06 评测报告",
        "",
        f"- 生成时间：{meta['generated_at']}",
        f"- 语料：{meta['corpus']['n_cities']} 座城市 × {meta['corpus']['n_terms']} 个词项",
        f"- 划分：`{meta['split']}`；随机种子 `{meta['seed']}`；top-k={meta['k']}",
        f"- 调参：BM25 k1={meta['tuned']['bm25']['k1']}, b={meta['tuned']['bm25']['b']}；"
        f"alpha={meta['tuned']['alpha']}（只在 validation 上选）",
        "",
        "## 查询集",
        "",
        md_table(
            ["suite", "查询数", "说明"],
            [
                [suite, meta["counts"][suite], note]
                for suite, note in (
                    ("loo", "每城藏 5 个高 TF-IDF 词项，排除源城市，看藏起的词项能否被找回"),
                    ("profiles", f"人工 profile 中 {meta['counts']['profiles']} 条；国家是硬约束；相关性=命中预期词项比例"),
                    ("multihop", "通用偏好 + 可机检条件；第二跳负责窄化/放宽"),
                )
                if meta["counts"].get(suite, 0)
            ],
        ),
        "",
        "## 主结果",
        "",
    ]
    if "loo" in agg:
        lines += [
            "### 留一标签（loo）",
            "",
            md_table(
                ["system", "hidden_top1", "hidden_mrr", "hidden_ndcg", "hidden_recall@10", "n"],
                [
                    [system, values["hidden_top1"], values["hidden_mrr"], values["hidden_ndcg"], values["hidden_recall@10"], values["n"]]
                    for system, values in agg["loo"].items()
                ],
            ),
            "",
            "`hidden_top1`：top-1 城市覆盖了多少藏起词项；`hidden_mrr`：每个藏起词项首次出现的平均倒数排名；"
            "`hidden_recall@10`：top-10 并集覆盖比例。源城市被排除，避免“查询是文档子集”的平凡命中。",
            "",
        ]
    if "profiles" in agg:
        lines += [
            "### 人工 profile",
            "",
            md_table(
                ["system", "precision@10", "tag_precision@10", "mrr", "ndcg@10", "n"],
                [
                    [system, values["precision@10"], values["tag_precision@10"], values["mrr"], values["ndcg@10"], values["n"]]
                    for system, values in agg["profiles"].items()
                ],
            ),
            "",
            "`precision@10`：top-10 中满足“至少一半预期词项且国家正确”的比例；"
            "`tag_precision@10`：逐条结果的预期词项覆盖率的平均。",
            "",
        ]
    if "multihop" in agg:
        lines += [
            "### 多跳",
            "",
            md_table(
                ["system", "gold_recall@10", "mrr", "ndcg@10", "condition_satisfaction@10", "mean_shortfall", "n"],
                [
                    [system, values["gold_recall@10"], values["mrr"], values["ndcg@10"], values["condition_satisfaction@10"], values["mean_shortfall"], values["n"]]
                    for system, values in agg["multihop"].items()
                ],
            ),
            "",
            "`baseline` 把条件直接拼进查询；`narrow` 在首跳前 30 名里过滤；`relax` 不足 10 条时先扩展、"
            "再退回“条件优先”检索；`chain` 用上一跳 top-1 词项继续扩展，用来看漂移。",
            "",
        ]

    lines += ["## 配对重采样（vs 基线）", ""]
    if payload["comparisons"]:
        rows = []
        for row in payload["comparisons"]:
            rows.append(
                [
                    row["suite"],
                    f"{row['system']} - {row['baseline']}",
                    row["metric"],
                    row["mean_system"],
                    row["mean_baseline"],
                    f"{row['mean_diff']:+.4f}",
                    f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]",
                    row.get("p_holm", row.get("p_value")),
                    "是" if row.get("significant_0.05") else "否",
                ]
            )
        lines.append(
            md_table(
                ["suite", "比较", "指标", "system", "baseline", "均值差", "95% CI", "p(Holm)", "显著"],
                rows,
            )
        )
        lines.append("")
        lines.append("区间是同一批查询上的配对百分位 bootstrap；多组比较用 Holm 校正。")
        lines.append("")
    else:
        lines.append("（没有可比较的系统）")
        lines.append("")

    lines += ["## 失败归因", ""]
    failures = payload["failures"]
    lines.append(f"共记录 {failures['total_failures']} 条失败样本。归因规则：" + failures["note"])
    lines.append("")
    if failures["proportions"]:
        lines.append(
            md_table(
                ["归因", "数量", "占比"],
                [[key, value, failures["proportions"].get(key, 0)] for key, value in failures["counts"].items()],
            )
        )
        lines.append("")
    for sample in failures["samples"][:8]:
        lines.append(f"- `{sample['id']}` {sample['suite']}/{sample['system']} → **{sample['reason']}**；"
                     f"top3={sample.get('top3')}")
    lines.append("")

    lines += [
        "## 复现",
        "",
        "```bash",
        "python3 03_表示与矩阵/build_matrix.py",
        "python3 04_检索/retrieve.py --city \"Venice\"",
        "python3 05_增强与多跳/enhance.py --query \"romantic city with museums and beaches\" --provider offline",
        "python3 05_增强与多跳/two_hop.py --prefs \"tourism=museum:3,natural=beach:2\" --condition country=IT --condition \"natural=beach>=5\" --mode all",
        "python3 06_评测/evaluate.py --split test",
        "python3 06_评测/evaluate.py --verify",
        "```",
        "",
        "注意：",
        "",
        "- 05/06 默认的规则增强在记录里标 `synthetic=true`；接上 `DESTIMATCH_LLM_KEY` 后，05 CLI 会走真实模型，"
        "并把提示词、原始响应和缓存指纹写进 `05_增强与多跳/logs/runs.jsonl`。",
        "- 06 默认仍用规则增强，保证评测可重复；真实模型结果需要单独跑并在报告中标注。",
        "- 源城市在 loo 中被排除；profile 的国家过滤对所有系统一致；多跳的条件在检索前校验源城市满足。",
        "",
        "## 已知限制",
        "",
        "- 词表按 df≥5 截断，`natural=waterfall` 等少数旅行词项不在词表内，属于覆盖度缺失。",
        "- OSM 覆盖偏欧洲/北美，部分城市只有 1–5 个保留词项，矩阵行很稀疏。",
        "- 数量不等于质量：`historic=bomb_crater` 等高频噪声会制造相似性；报告中的失败归因会统计这一类。",
        "- BM25 在留一标签任务上显著优于 TF-IDF，说明长度归一化和词频饱和对“共享设施”更稳；"
        "这不等于 BM25 在所有查询上都更好，profile 结果接近。",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize(agg: dict) -> None:
    for suite, systems in agg.items():
        print(f"\n[{SUITE_NAMES.get(suite, suite)}] {suite}")
        for system, values in systems.items():
            main = {k: v for k, v in values.items() if k != "n"}
            print(f"  {system:18} n={values['n']:<4} " + "  ".join(f"{k}={v}" for k, v in main.items()))


def run_once(args, corpus, queries):
    started = time.perf_counter()
    runner = eval_lib.Runner(corpus, seed=args.seed, k=args.k)
    tuned_bm25 = eval_lib.tune_bm25(runner, [q for q in queries if q["suite"] == "loo" and q["split"] == "validation"])
    tuned_alpha = eval_lib.tune_alpha(
        runner,
        [q for q in queries if q["suite"] == "profiles" and q["split"] == "validation"],
        (tuned_bm25["best"]["k1"], tuned_bm25["best"]["b"]),
    )
    bm25_params = (tuned_bm25["best"]["k1"], tuned_bm25["best"]["b"])
    alpha = tuned_alpha["best"]["alpha"]
    selected = select(queries, args.suite, args.split, args.limit)
    records = eval_lib.evaluate_queries(runner, selected, args.split, bm25_params, alpha)
    records.sort(key=lambda row: (row["suite"], row["id"], row["system"]))
    agg = eval_lib.aggregate(records)
    comparisons = eval_lib.comparisons(records, seed=args.seed, samples=args.samples)
    failures = eval_lib.attribute_failures(selected, records)
    elapsed = round(time.perf_counter() - started, 3)
    return {
        "records": records,
        "metrics": agg,
        "comparisons": comparisons,
        "failures": failures,
        "tuned": {"bm25": tuned_bm25, "alpha": tuned_alpha},
        "elapsed_s": elapsed,
        "counts": {
            "loo": sum(1 for q in selected if q["suite"] == "loo"),
            "profiles": sum(1 for q in selected if q["suite"] == "profiles"),
            "multihop": sum(1 for q in selected if q["suite"] == "multihop"),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="DestiMatch 06 评测")
    parser.add_argument("--suite", choices=("all", "loo", "profiles", "multihop"), default="all")
    parser.add_argument("--split", choices=("test", "validation", "all"), default="test")
    parser.add_argument("--seed", type=int, default=eval_lib.SEED)
    parser.add_argument("--k", type=int, default=eval_lib.K)
    parser.add_argument("--samples", type=int, default=1000, help="bootstrap 重采样次数")
    parser.add_argument("--limit", type=int, default=0, help="每个 suite 只跑前 N 条（调试）")
    parser.add_argument("--out", type=Path, default=config.EVAL_DIR)
    parser.add_argument("--reproduce", action="store_true", help="同参数跑两遍，比较指标是否一致")
    parser.add_argument("--verify", action="store_true", help="从 per_query 重新聚合，校验 metrics.json")
    parser.add_argument("--json", action="store_true", help="打印汇总 JSON")
    args = parser.parse_args()

    corpus = corpus_io.load()
    queries = (
        eval_lib.build_loo(corpus)
        + eval_lib.load_profiles(corpus)
        + eval_lib.load_multihop(corpus)
    )

    args.out.mkdir(parents=True, exist_ok=True)

    if args.verify:
        metrics_path = args.out / f"metrics_{args.split}.json"
        per_query_path = args.out / f"per_query_{args.split}.jsonl"
        if not metrics_path.exists() or not per_query_path.exists():
            print("缺少 metrics/per_query 文件；先跑一次评测", file=sys.stderr)
            return 2
        saved = json.loads(metrics_path.read_text(encoding="utf-8"))
        records = [json.loads(line) for line in per_query_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        recomputed = eval_lib.aggregate(records)
        same = saved["metrics"] == recomputed
        print("从 per_query 重新聚合：", "一致" if same else "不一致")
        if not same:
            print("saved:", json.dumps(saved["metrics"], ensure_ascii=False, sort_keys=True))
            print("recomputed:", json.dumps(recomputed, ensure_ascii=False, sort_keys=True))
            return 1
        return 0

    first = run_once(args, corpus, queries)
    if args.reproduce:
        second = run_once(args, corpus, queries)
        same = first["metrics"] == second["metrics"] and first["comparisons"] == second["comparisons"]
        print("复现检查：两次运行的指标与比较", "完全一致" if same else "不一致")
        if not same:
            return 1

    generated = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest = corpus_io.matrix_manifest(corpus)
    payload = {
        "meta": {
            "generated_at": generated,
            "split": args.split,
            "suite": args.suite,
            "seed": args.seed,
            "k": args.k,
            "samples": args.samples,
            "elapsed_s": first["elapsed_s"],
            "corpus": manifest,
            "counts": first["counts"],
            "tuned": {
                "bm25": first["tuned"]["bm25"]["best"],
                "alpha": first["tuned"]["alpha"]["best"]["alpha"],
            },
        },
        "metrics": first["metrics"],
        "comparisons": first["comparisons"],
        "failures": first["failures"],
        "tuning": first["tuned"],
    }

    metrics_path = args.out / f"metrics_{args.split}.json"
    per_query_path = args.out / f"per_query_{args.split}.jsonl"
    failures_path = args.out / f"failures_{args.split}.json"
    report_path = args.out / f"report_{args.split}.md"
    manifest_path = args.out / "run_manifest.json"

    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    failures_path.write_text(json.dumps(first["failures"], ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with per_query_path.open("w", encoding="utf-8") as handle:
        for record in first["records"]:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_report(report_path, payload)

    digest = hashlib.sha256(
        json.dumps(payload["metrics"], ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    manifest_payload = {
        "generated_at": generated,
        "command": " ".join(sys.argv),
        "split": args.split,
        "seed": args.seed,
        "corpus": manifest,
        "tuned": payload["meta"]["tuned"],
        "metrics_sha256": digest,
        "files": {
            "metrics": str(metrics_path),
            "per_query": str(per_query_path),
            "failures": str(failures_path),
            "report": str(report_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps({k: v for k, v in payload.items() if k != "tuning"}, ensure_ascii=False, indent=1))
    else:
        print("=" * 72)
        print(f"DestiMatch · 06 评测 · split={args.split} · {first['elapsed_s']} s")
        print("=" * 72)
        print(f"BM25 调参：k1={first['tuned']['bm25']['best']['k1']}, b={first['tuned']['bm25']['best']['b']}；"
              f"alpha={first['tuned']['alpha']['best']['alpha']}")
        summarize(first["metrics"])
        print("\n产物：")
        for path in (metrics_path, per_query_path, failures_path, report_path, manifest_path):
            print(f"  - {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
