import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC_ROOT = ROOT / "data/processed/benchmark_corpus/benchmark/documents"
INPUT_FILE = (
    ROOT / "data/processed/stage1_benchmark_shortlists/"
    "benchmark/topk_candidates.jsonl"
)
OUTPUT_ROOT = ROOT / "data/processed/baseline_stage1_hybrid"

K_VALUES = (1, 5, 10, 20)


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def calculate_metrics(relevant_ranks, relevant_count):
    result = {}

    for k in K_VALUES:
        hits = sum(rank <= k for rank in relevant_ranks)
        result[f"recall@{k}"] = hits / relevant_count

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


def macro_average(rows, field):
    names = (
        [f"recall@{k}" for k in K_VALUES]
        + [f"ndcg@{k}" for k in K_VALUES]
        + ["mrr"]
    )
    return {
        name: (
            sum(row[field][name] for row in rows) / len(rows)
            if rows else 0.0
        )
        for name in names
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc", default=None)
    args = parser.parse_args()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    if args.doc:
        selected_docs = [DOC_ROOT / args.doc]
        output_dir = OUTPUT_ROOT / f"pilot_{args.doc}"
    else:
        selected_docs = sorted(
            p for p in DOC_ROOT.iterdir() if p.is_dir()
        )
        output_dir = OUTPUT_ROOT / "benchmark"

    if not selected_docs or any(not p.is_dir() for p in selected_docs):
        raise FileNotFoundError("Selected benchmark document not found.")

    if output_dir.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {output_dir}"
        )

    selected_names = {p.name for p in selected_docs}

    print("Stage 1 hybrid benchmark baseline")
    print("Ranking: existing stage1_score / rank_stage1")
    print("Alpha: 0.30 (selected on development validation)")
    print("Documents:", len(selected_docs))
    print("Output:", output_dir)

    rankings = defaultdict(dict)
    candidate_type_counts = Counter()
    ranked_rows = []
    question_count = 0
    annotation_counts = Counter()

    # Read the existing Stage 1 hybrid shortlist.
    for row in read_jsonl(INPUT_FILE):
        doc_name = row["doc_name"]
        if doc_name not in selected_names:
            continue

        qid = str(row["question_id"])
        cid = row["candidate_id"]
        key = (doc_name, qid)
        rank = int(row["rank_stage1"])

        if cid in rankings[key]:
            raise ValueError(f"Duplicate candidate ranking: {key}, {cid}")

        rankings[key][cid] = rank
        candidate_type_counts[row["candidate_type"]] += 1

        ranked_rows.append({
            "doc_name": doc_name,
            "question_id": qid,
            "candidate_id": cid,
            "rank_stage1": rank,
            "stage1_score": float(row["stage1_score"]),
            "bm25_norm": float(row["bm25_norm"]),
            "bge_norm": float(row["bge_norm"]),
            "candidate_type": row["candidate_type"],
            "page_number": row["page_number"],
        })

    # Load complete benchmark annotations, not just shortlist labels.
    positives = defaultdict(set)
    seen_positive_records = set()
    source_candidate_count = 0

    for doc_index, doc_dir in enumerate(selected_docs, 1):
        doc_name = doc_dir.name
        print(f"[{doc_index}/{len(selected_docs)}] {doc_name}")

        candidates = read_jsonl(doc_dir / "candidates.jsonl")
        questions = read_jsonl(doc_dir / "questions.jsonl")
        labels = read_jsonl(doc_dir / "question_labels.jsonl")

        candidate_by_id = {
            row["candidate_id"]: row for row in candidates
        }
        if len(candidate_by_id) != len(candidates):
            raise ValueError(f"Duplicate corpus candidate IDs: {doc_name}")

        question_ids = {str(q["question_id"]) for q in questions}
        question_count += len(questions)
        source_candidate_count += len(candidates)

        for row in labels:
            status = row.get("label_status", "missing")
            annotation_counts[status] += 1

            if status != "positive":
                continue

            qid = str(row["question_id"])
            cid = row["candidate_id"]
            key = (doc_name, qid, cid)

            if key in seen_positive_records:
                raise ValueError(f"Duplicate positive annotation: {key}")
            seen_positive_records.add(key)

            if qid not in question_ids:
                raise ValueError(f"Unknown positive question: {key}")
            if cid not in candidate_by_id:
                raise ValueError(f"Unknown positive candidate: {key}")

            positives[(doc_name, qid)].add(cid)

    # Validate shortlist references and ranking order.
    valid_candidate_ids = {}
    for doc_name in selected_names:
        doc_candidates = read_jsonl(
            DOC_ROOT / doc_name / "candidates.jsonl"
        )
        valid_candidate_ids[doc_name] = {
            c["candidate_id"] for c in doc_candidates
        }

    for row in ranked_rows:
        doc_name = row["doc_name"]
        if row["candidate_id"] not in valid_candidate_ids[doc_name]:
            raise ValueError(
                f"Shortlist candidate absent from corpus: {doc_name}, "
                f"{row['candidate_id']}"
            )

    for key, rank_map in rankings.items():
        ranks = sorted(rank_map.values())
        if ranks != list(range(1, len(ranks) + 1)):
            raise ValueError(f"Invalid or non-contiguous ranks: {key}")

    print("\nEvaluating Stage 1 hybrid rankings...")

    question_results = []
    union_positive_count = 0
    union_positive_questions = set()

    for key, positive_ids in positives.items():
        rank_map = rankings.get(key, {})
        available = positive_ids & set(rank_map)

        union_positive_count += len(available)
        if available:
            union_positive_questions.add(key)

        relevant_ranks = sorted(rank_map[cid] for cid in available)

        end_to_end = calculate_metrics(
            relevant_ranks, len(positive_ids)
        )
        conditional = (
            calculate_metrics(relevant_ranks, len(available))
            if available else None
        )

        question_results.append({
            "doc_name": key[0],
            "question_id": key[1],
            "all_annotated_positives": len(positive_ids),
            "positives_in_candidate_pool": len(available),
            "positives_missing_from_candidate_pool": (
                len(positive_ids) - len(available)
            ),
            "positive_ranks": relevant_ranks,
            "end_to_end": end_to_end,
            "conditional_candidate_pool": conditional,
        })

    covered_results = [
        row for row in question_results
        if row["conditional_candidate_pool"] is not None
    ]

    total_positives = sum(len(v) for v in positives.values())

    if total_positives != annotation_counts["positive"]:
        raise ValueError("Positive annotation count mismatch.")

    summary = {
        "evaluation": "Held-out SciEGQA benchmark Stage 1 hybrid baseline",
        "method": "Existing BM25 + BGE-M3 fused Stage 1 ranking",
        "alpha": 0.30,
        "documents": len(selected_docs),
        "source_question_count": question_count,
        "ranked_question_count": len(rankings),
        "ranked_candidate_rows": len(ranked_rows),
        "unique_candidate_count": len({
            (r["doc_name"], r["candidate_id"]) for r in ranked_rows
        }),
        "source_candidate_count": source_candidate_count,
        "positive_bearing_question_count": len(positives),
        "questions_with_positive_in_candidate_pool": len(
            union_positive_questions
        ),
        "positive_questions_with_no_positive_in_pool": (
            len(positives) - len(union_positive_questions)
        ),
        "total_annotated_positive_candidates": total_positives,
        "positive_candidates_in_pool": union_positive_count,
        "positive_candidates_missing_from_pool": (
            total_positives - union_positive_count
        ),
        "candidate_pool_positive_coverage": (
            union_positive_count / total_positives
            if total_positives else 0.0
        ),
        "candidate_type_counts": dict(candidate_type_counts),
        "annotation_status_counts": dict(annotation_counts),
        "end_to_end_macro_metrics": macro_average(
            question_results, "end_to_end"
        ),
        "conditional_candidate_pool_macro_metrics": macro_average(
            covered_results, "conditional_candidate_pool"
        ),
        "evaluation_policy": {
            "relevance": "Only explicit positive annotations count as relevant.",
            "unlabelled": "Not treated as confirmed negatives.",
            "uncertain": "Excluded from positive and negative judgments.",
            "missing": "Not treated as confirmed negatives.",
            "end_to_end_denominator": "All explicit benchmark positives.",
            "conditional_denominator": "Explicit positives in Stage 1 top-50 pool.",
            "macro_population": "Questions with at least one explicit positive.",
            "ranking": "Existing rank_stage1; no benchmark tuning.",
        },
    }

    output_dir.mkdir(parents=True)

    with (output_dir / "ranked_candidates.jsonl").open("w") as f:
        for row in ranked_rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")

    with (output_dir / "evaluation_summary.json").open("w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    with (output_dir / "per_question_metrics.jsonl").open("w") as f:
        for row in question_results:
            f.write(json.dumps(row, allow_nan=False) + "\n")

    with (output_dir / "per_question_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        fields = [
            "doc_name",
            "question_id",
            "all_annotated_positives",
            "positives_in_candidate_pool",
            "positives_missing_from_candidate_pool",
            "positive_ranks",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in question_results:
            writer.writerow({
                **{
                    field: row[field]
                    for field in fields if field != "positive_ranks"
                },
                "positive_ranks": ";".join(
                    map(str, row["positive_ranks"])
                ),
            })

    print("\n===== STAGE 1 HYBRID BASELINE COMPLETE =====")
    print("Documents:", len(selected_docs))
    print("Source questions:", question_count)
    print("Ranked questions:", len(rankings))
    print("Ranked candidate rows:", len(ranked_rows))
    print("Positive annotations:", total_positives)
    print("Positives in candidate pool:", union_positive_count)
    print(
        "Candidate-pool positive coverage:",
        f"{summary['candidate_pool_positive_coverage']:.4%}",
    )
    print("\nEnd-to-end macro metrics:")
    print(json.dumps(summary["end_to_end_macro_metrics"], indent=2))
    print("\nConditional macro metrics:")
    print(json.dumps(
        summary["conditional_candidate_pool_macro_metrics"], indent=2
    ))
    print("\nSaved to:", output_dir)


if __name__ == "__main__":
    main()
