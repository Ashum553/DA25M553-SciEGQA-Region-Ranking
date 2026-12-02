import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC_ROOT = ROOT / "data/processed/benchmark_corpus/benchmark/documents"

OUTPUT = ROOT / "data/processed/error_analysis_v1"
MLP_RANKINGS = (
    ROOT / "data/processed/benchmark_evaluation_v1_frozen/"
    "benchmark/ranked_candidates.jsonl"
)

SYSTEM_FILES = {
    "bm25": ROOT / "data/processed/baseline_bm25/benchmark/per_question_metrics.jsonl",
    "bge": ROOT / "data/processed/baseline_bge/benchmark/per_question_metrics.jsonl",
    "hybrid": ROOT / "data/processed/baseline_multimodal_rrf/benchmark/per_question_metrics.jsonl",
    "text_images": ROOT / "data/processed/baseline_multimodal_rrf_ablation/image/benchmark/per_question_metrics.jsonl",
    "text_tables": ROOT / "data/processed/baseline_multimodal_rrf_ablation/table/benchmark/per_question_metrics.jsonl",
    "bm25_clip": ROOT / "data/processed/baseline_stage1_component_rrf/bm25/benchmark/per_question_metrics.jsonl",
    "bge_clip": ROOT / "data/processed/baseline_stage1_component_rrf/bge/benchmark/per_question_metrics.jsonl",
}

K_VALUES = (1, 5, 10, 20)


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def metrics(ranks, total_positives):
    result = {}
    for k in K_VALUES:
        hits = sum(rank <= k for rank in ranks)
        result[f"recall@{k}"] = hits / total_positives
        dcg = sum(
            1 / math.log2(rank + 1)
            for rank in ranks if rank <= k
        )
        ideal = min(total_positives, k)
        idcg = sum(
            1 / math.log2(i + 2) for i in range(ideal)
        )
        result[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    result["mrr"] = 1 / min(ranks) if ranks else 0.0
    return result


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing analysis: {OUTPUT}"
        )

    print("Loading explicit positive annotations...")
    positives = defaultdict(set)

    for doc_dir in sorted(p for p in DOC_ROOT.iterdir() if p.is_dir()):
        for row in read_jsonl(doc_dir / "question_labels.jsonl"):
            if row.get("label_status") == "positive":
                key = (doc_dir.name, str(row["question_id"]))
                positives[key].add(row["candidate_id"])

    total_positive = sum(len(v) for v in positives.values())
    print("Positive-bearing questions:", len(positives))
    print("Explicit positive candidates:", total_positive)

    # Load existing per-question results.
    system_ranks = {}

    for system, path in SYSTEM_FILES.items():
        if not path.exists():
            raise FileNotFoundError(path)

        current = {}
        for row in read_jsonl(path):
            key = (row["doc_name"], str(row["question_id"]))
            current[key] = sorted(row["positive_ranks"])

        system_ranks[system] = current
        print(f"Loaded {system}: {len(current)} questions")

    # Recover MLP ranks against the complete annotation set.
    print("Recovering MLP positive ranks...")
    mlp_ranks = defaultdict(list)

    for row in read_jsonl(MLP_RANKINGS):
        key = (row["doc_name"], str(row["question_id"]))
        cid = row["candidate_id"]

        if cid in positives.get(key, set()):
            mlp_ranks[key].append(int(row["mlp_rank"]))

    system_ranks["mlp"] = {
        key: sorted(mlp_ranks.get(key, []))
        for key in positives
    }

    # Verify that all systems cover the same question population.
    expected = set(positives)
    for system, current in system_ranks.items():
        missing = expected - set(current)
        if missing:
            raise ValueError(
                f"{system} is missing {len(missing)} positive-bearing "
                "questions. Check evaluation population."
            )

    print("All nine systems cover the same positive-bearing questions.")

    systems = list(system_ranks)
    question_rows = []
    system_summary = {}

    for system in systems:
        ranks_by_question = system_ranks[system]
        all_metrics = [
            metrics(ranks_by_question[key], len(positives[key]))
            for key in positives
        ]

        summary = {}
        for metric in all_metrics[0]:
            summary[metric] = (
                sum(row[metric] for row in all_metrics)
                / len(all_metrics)
            )

        summary["question_hit_rate"] = {}
        summary["questions_with_hit"] = {}
        for k in K_VALUES:
            hits = sum(
                any(rank <= k for rank in ranks_by_question[key])
                for key in positives
            )
            summary["questions_with_hit"][f"@{k}"] = hits
            summary["question_hit_rate"][f"@{k}"] = (
                hits / len(positives)
            )

        summary["positive_candidates_retrieved"] = sum(
            sum(rank > 0 for rank in ranks_by_question[key])
            for key in positives
        )
        system_summary[system] = summary

    for key in sorted(positives):
        total = len(positives[key])
        row = {
            "doc_name": key[0],
            "question_id": key[1],
            "positive_count": total,
        }

        for system in systems:
            ranks = system_ranks[system][key]
            row[f"{system}_positive_ranks"] = ";".join(map(str, ranks))
            row[f"{system}_hit@5"] = int(any(r <= 5 for r in ranks))
            row[f"{system}_hit@10"] = int(any(r <= 10 for r in ranks))
            row[f"{system}_hit@20"] = int(any(r <= 20 for r in ranks))
            row[f"{system}_retrieved_positives"] = len(ranks)

        question_rows.append(row)

    # Cross-system failure and improvement groups.
    all_failures = {}
    for k in (5, 10, 20):
        all_failures[f"all_systems_fail@{k}"] = [
            {
                "doc_name": key[0],
                "question_id": key[1],
                "positive_count": len(positives[key]),
            }
            for key in sorted(positives)
            if all(
                not any(r <= k for r in system_ranks[s][key])
                for s in systems
            )
        ]

    mlp_only_vs_hybrid = [
        {
            "doc_name": key[0],
            "question_id": key[1],
            "mlp_positive_ranks": system_ranks["mlp"][key],
            "hybrid_rrf_positive_ranks": system_ranks["hybrid"][key],
            "positive_count": len(positives[key]),
        }
        for key in sorted(positives)
        if (
            any(r <= 20 for r in system_ranks["mlp"][key])
            and not any(r <= 20 for r in system_ranks["hybrid"][key])
        )
    ]

    hybrid_only_vs_mlp = [
        {
            "doc_name": key[0],
            "question_id": key[1],
            "mlp_positive_ranks": system_ranks["mlp"][key],
            "hybrid_rrf_positive_ranks": system_ranks["hybrid"][key],
            "positive_count": len(positives[key]),
        }
        for key in sorted(positives)
        if (
            any(r <= 20 for r in system_ranks["hybrid"][key])
            and not any(r <= 20 for r in system_ranks["mlp"][key])
        )
    ]

    OUTPUT.mkdir(parents=True)

    fields = list(question_rows[0])
    with (OUTPUT / "per_question_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(question_rows)

    with (OUTPUT / "system_summary.json").open("w") as f:
        json.dump(system_summary, f, indent=2)

    groups = {
        "all_systems_fail": all_failures,
        "mlp_succeeds_hybrid_fails_at_20": mlp_only_vs_hybrid,
        "hybrid_succeeds_mlp_fails_at_20": hybrid_only_vs_mlp,
    }

    with (OUTPUT / "failure_groups.json").open("w") as f:
        json.dump(groups, f, indent=2)

    print("\n===== ERROR ANALYSIS DATASET COMPLETE =====")
    print("Positive-bearing questions:", len(positives))
    print("Positive annotations:", total_positive)

    print("\nSystem macro metrics:")
    for system, summary in system_summary.items():
        print(
            f"{system:14s} "
            f"R@5={summary['recall@5']:.4f} "
            f"R@10={summary['recall@10']:.4f} "
            f"R@20={summary['recall@20']:.4f} "
            f"MRR={summary['mrr']:.4f}"
        )

    print("\nQuestion groups:")
    for name, rows in all_failures.items():
        print(name, len(rows))

    print(
        "MLP succeeds, hybrid fails @20:",
        len(mlp_only_vs_hybrid)
    )
    print(
        "Hybrid succeeds, MLP fails @20:",
        len(hybrid_only_vs_mlp)
    )
    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()
