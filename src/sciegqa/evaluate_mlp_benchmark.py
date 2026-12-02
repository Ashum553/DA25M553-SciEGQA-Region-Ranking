import csv
import json
import math
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DOC_ROOT = ROOT / "data/processed/benchmark_corpus/benchmark/documents"
RANKED_PATH = ROOT / "data/processed/mlp_benchmark_predictions/benchmark/ranked_candidates.jsonl"
OUTPUT_DIR = ROOT / "data/processed/mlp_benchmark_predictions/benchmark/evaluation"

K_VALUES = (1, 5, 10, 20)


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def metrics(relevant_ranks, relevant_count):
    result = {}

    for k in K_VALUES:
        hits = sum(rank <= k for rank in relevant_ranks)
        result[f"recall@{k}"] = (
            hits / relevant_count if relevant_count else 0.0
        )

        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in relevant_ranks if rank <= k
        )

        ideal_count = min(relevant_count, k)
        idcg = sum(
            1.0 / math.log2(i + 2)
            for i in range(ideal_count)
        )

        result[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0

    result["mrr"] = (
        1.0 / min(relevant_ranks) if relevant_ranks else 0.0
    )
    return result


def macro_average(results, field):
    names = [
        f"recall@{k}" for k in K_VALUES
    ] + [
        f"ndcg@{k}" for k in K_VALUES
    ] + ["mrr"]

    output = {}
    for name in names:
        values = [row[field][name] for row in results]
        output[name] = sum(values) / len(values) if values else 0.0

    return output


def main():
    print("Loading complete benchmark positive annotations...")

    positives = defaultdict(set)
    annotation_counts = Counter()
    documents = 0
    seen_positive_records = set()

    for doc_dir in sorted(DOC_ROOT.iterdir()):
        if not doc_dir.is_dir():
            continue

        path = doc_dir / "question_labels.jsonl"
        if not path.exists():
            continue

        documents += 1

        for row in read_jsonl(path):
            status = row.get("label_status", "missing")
            annotation_counts[status] += 1

            if status != "positive":
                continue

            key = (
                doc_dir.name,
                str(row["question_id"]),
                row["candidate_id"],
            )

            if key in seen_positive_records:
                raise ValueError(f"Duplicate positive annotation: {key}")

            seen_positive_records.add(key)
            positives[(key[0], key[1])].add(key[2])

    print("Documents:", documents)
    print("Annotation counts:", dict(annotation_counts))

    print("\nLoading MLP rankings...")
    ranked = read_jsonl(RANKED_PATH)

    rankings = defaultdict(dict)

    for row in ranked:
        key = (row["doc_name"], str(row["question_id"]))
        cid = row["candidate_id"]
        rank = int(row["mlp_rank"])

        if cid in rankings[key]:
            raise ValueError(f"Duplicate ranked candidate: {key}, {cid}")

        rankings[key][cid] = rank

    # Validate rank sequences.
    for key, rank_map in rankings.items():
        actual = sorted(rank_map.values())
        expected = list(range(1, len(actual) + 1))
        if actual != expected:
            raise ValueError(f"Invalid rank sequence for {key}")

    # Count positive candidates that entered the candidate union.
    union_positive_count = 0
    union_positive_questions = set()

    for key, candidate_ids in positives.items():
        available = set(rankings.get(key, {}))
        found = candidate_ids & available
        union_positive_count += len(found)

        if found:
            union_positive_questions.add(key)

    total_positive_count = sum(len(v) for v in positives.values())
    positive_questions = set(positives)
    all_questions = set(rankings)

    if total_positive_count != annotation_counts["positive"]:
        raise ValueError("Positive annotation count mismatch.")

    question_results = []

    for key in sorted(positive_questions):
        all_positive_ids = positives[key]
        rank_map = rankings.get(key, {})

        available_positive_ids = all_positive_ids & set(rank_map)

        # Ranks are positions within the MLP candidate union.
        relevant_ranks = sorted(
            rank_map[cid] for cid in available_positive_ids
        )

        end_to_end = metrics(
            relevant_ranks,
            len(all_positive_ids),
        )

        conditional = (
            metrics(relevant_ranks, len(available_positive_ids))
            if available_positive_ids else None
        )

        question_results.append({
            "doc_name": key[0],
            "question_id": key[1],
            "all_annotated_positives": len(all_positive_ids),
            "positives_in_candidate_union": len(available_positive_ids),
            "positives_missing_from_union": (
                len(all_positive_ids) - len(available_positive_ids)
            ),
            "positive_ranks_in_union": relevant_ranks,
            "end_to_end": end_to_end,
            "conditional_candidate_union": conditional,
        })

    covered_results = [
        row for row in question_results
        if row["conditional_candidate_union"] is not None
    ]

    summary = {
        "evaluation": "Held-out SciEGQA benchmark MLP ranking",
        "documents_with_annotation_files": documents,
        "ranked_candidate_count": len(ranked),
        "ranked_question_count": len(all_questions),
        "positive_bearing_question_count": len(positive_questions),
        "questions_without_explicit_positive_annotations": (
            len(all_questions - positive_questions)
        ),
        "questions_with_at_least_one_positive_in_union": len(
            union_positive_questions
        ),
        "positive_questions_with_no_positive_in_union": (
            len(positive_questions - union_positive_questions)
        ),
        "total_annotated_positive_candidates": total_positive_count,
        "positive_candidates_in_union": union_positive_count,
        "positive_candidates_missing_from_union": (
            total_positive_count - union_positive_count
        ),
        "candidate_union_positive_coverage": (
            union_positive_count / total_positive_count
            if total_positive_count else 0.0
        ),
        "annotation_status_counts": dict(annotation_counts),
        "end_to_end_macro_metrics": macro_average(
            question_results, "end_to_end"
        ),
        "conditional_candidate_union_macro_metrics": macro_average(
            covered_results, "conditional_candidate_union"
        ),
        "evaluation_policy": {
            "relevance": "Only explicit positive annotations count as relevant.",
            "unlabelled": "Not treated as confirmed negatives.",
            "uncertain": "Excluded from positive and negative judgments.",
            "missing": "Not treated as confirmed negatives.",
            "end_to_end_denominator": "All explicit positives in the benchmark document.",
            "conditional_denominator": "Explicit positives present in the retrieved candidate union.",
            "macro_population": "Questions with at least one explicit positive.",
            "mrr": "Reciprocal rank of the first positive in the MLP candidate-union ranking; zero if none entered the union.",
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with (OUTPUT_DIR / "evaluation_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    with (OUTPUT_DIR / "per_question_metrics.jsonl").open("w") as f:
        for row in question_results:
            f.write(json.dumps(row, allow_nan=False) + "\n")

    csv_path = OUTPUT_DIR / "per_question_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "doc_name", "question_id",
            "all_annotated_positives",
            "positives_in_candidate_union",
            "positives_missing_from_union",
            "positive_ranks_in_union",
        ]

        for metric_name in (
            [f"end_to_end_recall@{k}" for k in K_VALUES]
            + [f"end_to_end_ndcg@{k}" for k in K_VALUES]
            + ["end_to_end_mrr"]
            + [f"conditional_recall@{k}" for k in K_VALUES]
            + [f"conditional_ndcg@{k}" for k in K_VALUES]
            + ["conditional_mrr"]
        ):
            fields.append(metric_name)

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in question_results:
            out = {
                "doc_name": row["doc_name"],
                "question_id": row["question_id"],
                "all_annotated_positives": row["all_annotated_positives"],
                "positives_in_candidate_union": row["positives_in_candidate_union"],
                "positives_missing_from_union": row["positives_missing_from_union"],
                "positive_ranks_in_union": ";".join(
                    map(str, row["positive_ranks_in_union"])
                ),
            }

            for name, value in row["end_to_end"].items():
                out[f"end_to_end_{name}"] = value

            conditional = row["conditional_candidate_union"]
            if conditional:
                for name, value in conditional.items():
                    out[f"conditional_{name}"] = value

            writer.writerow(out)

    print("\n========== BENCHMARK EVALUATION ==========")
    print(json.dumps(summary, indent=2))
    print("\nSaved:")
    print(OUTPUT_DIR / "evaluation_summary.json")
    print(OUTPUT_DIR / "per_question_metrics.jsonl")
    print(csv_path)
    print("\nPASS: benchmark evaluation completed.")


if __name__ == "__main__":
    main()
