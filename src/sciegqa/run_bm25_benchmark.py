import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from rank_bm25 import BM25Okapi


ROOT = Path(__file__).resolve().parents[2]
DOC_ROOT = ROOT / "data/processed/benchmark_corpus/benchmark/documents"
OUTPUT_ROOT = ROOT / "data/processed/baseline_bm25"

K_VALUES = (1, 5, 10, 20)


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize(text):
    return re.findall(r"\b[a-z0-9]+\b", (text or "").lower())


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
    parser.add_argument(
        "--doc",
        default=None,
        help="Optional single document ID for a pilot run.",
    )
    args = parser.parse_args()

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

    print("BM25 benchmark baseline")
    print("Documents:", len(selected_docs))
    print("Output:", output_dir)

    ranked_rows = []
    rankings = defaultdict(dict)
    positives = defaultdict(set)
    annotation_counts = Counter()
    seen_positive_records = set()
    question_count = 0
    candidate_count = 0
    candidate_type_counts = Counter()

    for doc_index, doc_dir in enumerate(selected_docs, 1):
        doc_name = doc_dir.name
        print(f"\n[{doc_index}/{len(selected_docs)}] {doc_name}")

        candidates = read_jsonl(doc_dir / "candidates.jsonl")
        questions = read_jsonl(doc_dir / "questions.jsonl")
        labels = read_jsonl(doc_dir / "question_labels.jsonl")

        candidate_by_id = {
            row["candidate_id"]: row for row in candidates
        }
        if len(candidate_by_id) != len(candidates):
            raise ValueError(f"Duplicate candidate IDs in {doc_name}")

        # BM25 is text-only. Image candidates are outside its pool.
        text_candidates = [
            row for row in candidates
            if row["candidate_type"] != "image"
        ]

        if not text_candidates:
            raise ValueError(f"No text candidates in {doc_name}")

        tokenized_corpus = [
            tokenize(row.get("text", ""))
            for row in text_candidates
        ]
        bm25 = BM25Okapi(tokenized_corpus)

        candidate_count += len(text_candidates)
        candidate_type_counts.update(
            row["candidate_type"] for row in text_candidates
        )
        question_count += len(questions)

        for question in questions:
            qid = str(question["question_id"])
            query = question["query"]
            query_tokens = tokenize(query)

            scores = bm25.get_scores(query_tokens)

            order = sorted(
                range(len(text_candidates)),
                key=lambda i: (
                    -float(scores[i]),
                    text_candidates[i]["candidate_id"],
                ),
            )

            for rank, index in enumerate(order, 1):
                candidate = text_candidates[index]
                cid = candidate["candidate_id"]
                key = (doc_name, qid)

                if cid in rankings[key]:
                    raise ValueError(
                        f"Duplicate candidate ranking: {key}, {cid}"
                    )

                rankings[key][cid] = rank
                ranked_rows.append({
                    "doc_name": doc_name,
                    "question_id": qid,
                    "candidate_id": cid,
                    "query": query,
                    "candidate_type": candidate["candidate_type"],
                    "page_number": candidate["page_number"],
                    "bm25_score": float(scores[index]),
                    "bm25_rank": rank,
                })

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

            if cid not in candidate_by_id:
                raise ValueError(f"Unknown positive candidate: {key}")

            positives[(doc_name, qid)].add(cid)

        print(
            f"  Questions: {len(questions)} | "
            f"Text candidates: {len(text_candidates)} | "
            f"Image candidates excluded: "
            f"{len(candidates) - len(text_candidates)}"
        )

    # Evaluate using the same positive annotation policy as the MLP.
    print("\nEvaluating BM25 rankings...")

    question_results = []
    union_positive_count = 0
    union_positive_questions = set()

    for key, positive_ids in positives.items():
        available = positive_ids & set(rankings.get(key, {}))
        union_positive_count += len(available)

        if available:
            union_positive_questions.add(key)

        rank_map = rankings.get(key, {})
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
        "evaluation": "Held-out SciEGQA benchmark BM25 baseline",
        "method": "BM25Okapi over all non-image candidates per document",
        "documents": len(selected_docs),
        "ranked_question_count": question_count,
        "ranked_candidate_count": len(ranked_rows),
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
            "end_to_end_denominator": "All explicit positives in the benchmark.",
            "conditional_denominator": "Explicit positives in the BM25 text candidate pool.",
            "macro_population": "Questions with at least one explicit positive.",
            "image_candidates": "Excluded from the BM25 candidate pool.",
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

    csv_path = output_dir / "per_question_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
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
                    for field in fields
                    if field != "positive_ranks"
                },
                "positive_ranks": ";".join(
                    map(str, row["positive_ranks"])
                ),
            })

    print("\n===== BM25 BASELINE COMPLETE =====")
    print("Questions:", question_count)
    print("Ranked candidates:", len(ranked_rows))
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
