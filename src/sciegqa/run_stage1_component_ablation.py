import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DOC_ROOT = ROOT / "data/processed/benchmark_corpus/benchmark/documents"
BM25_FILE = (
    ROOT / "data/processed/baseline_bm25/"
    "benchmark/ranked_candidates.jsonl"
)
BGE_FILE = (
    ROOT / "data/processed/baseline_bge/"
    "benchmark/ranked_candidates.jsonl"
)
STAGE2_FILE = (
    ROOT / "data/processed/stage2_visual_retrieval_benchmark/"
    "benchmark/topk_visual_candidates.jsonl"
)
OUTPUT_ROOT = ROOT / "data/processed/baseline_stage1_component_rrf"

RRF_K = 60
K_VALUES = (1, 5, 10, 20)


def read_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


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
    parser.add_argument(
        "--text-method", choices=("bm25", "bge"), required=True
    )
    args = parser.parse_args()

    if args.text_method == "bm25":
        stage1_file = BM25_FILE
        stage1_rank_field = "bm25_rank"
        stage1_score_field = "bm25_score"
        stage1_method = "BM25"
    else:
        stage1_file = BGE_FILE
        stage1_rank_field = "bge_rank"
        stage1_score_field = "bge_score"
        stage1_method = "BGE-M3"

    if args.doc:
        selected_docs = [DOC_ROOT / args.doc]
    else:
        selected_docs = sorted(
            p for p in DOC_ROOT.iterdir() if p.is_dir()
        )

    ablation_root = OUTPUT_ROOT / args.text_method
    if args.doc:
        output_dir = ablation_root / f"pilot_{args.doc}"
    else:
        output_dir = ablation_root / "benchmark"

    if not selected_docs or any(not p.is_dir() for p in selected_docs):
        raise FileNotFoundError("Selected benchmark document not found.")

    if output_dir.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {output_dir}"
        )

    selected_names = {p.name for p in selected_docs}

    print("Stage 1 component ablation")
    print(f"Stage 1: {stage1_method}, independently ranked top 50")
    print("Stage 2: CLIP image retrieval, top 20")
    print("RRF constant:", RRF_K)
    print("Documents:", len(selected_docs))
    print("Output:", output_dir)

    # key -> candidate_id -> ranking information
    fused_candidates = defaultdict(dict)

    stage1_rows = 0
    stage2_rows = 0
    stage1_questions = set()
    stage2_questions = set()
    stage1_types = Counter()
    stage2_types = Counter()

    # ---------------------------------------------------------
    # Load independent Stage 1 text rankings
    # ---------------------------------------------------------
    print("\nLoading Stage 1 rankings...")

    for row in read_jsonl(stage1_file):
        doc_name = row["doc_name"]
        if doc_name not in selected_names:
            continue

        qid = str(row["question_id"])
        cid = row["candidate_id"]
        rank = int(row[stage1_rank_field])

        if rank > 50:
            continue

        key = (doc_name, qid)

        if rank < 1:
            raise ValueError(f"Invalid Stage 1 rank: {key}, {cid}")

        if cid in fused_candidates[key]:
            raise ValueError(f"Duplicate Stage 1 candidate: {key}, {cid}")

        fused_candidates[key][cid] = {
            "candidate_id": cid,
            "candidate_type": row["candidate_type"],
            "page_number": row["page_number"],
            "stage1_rank": rank,
            "stage2_rank": None,
            "stage1_score": float(row[stage1_score_field]),
            "clip_similarity": None,
            "rrf_score": 1.0 / (RRF_K + rank),
        }

        stage1_rows += 1
        stage1_questions.add(key)
        stage1_types[row["candidate_type"]] += 1

    # ---------------------------------------------------------
    # Load Stage 2 visual rankings
    # ---------------------------------------------------------
    print("Loading Stage 2 visual rankings...")

    for row in read_jsonl(STAGE2_FILE):
        doc_name = row["doc_name"]
        if doc_name not in selected_names:
            continue

        if row.get("candidate_type") != "image":
            continue

        if row.get("split") != "benchmark":
            raise ValueError(f"Unexpected split in Stage 2: {doc_name}")

        qid = str(row["question_id"])
        cid = row["candidate_id"]
        rank = int(row["rank_visual"])
        key = (doc_name, qid)

        if rank < 1:
            raise ValueError(f"Invalid Stage 2 rank: {key}, {cid}")

        if key not in stage1_questions:
            raise ValueError(
                f"Stage 2 question missing from Stage 1: {key}"
            )

        existing = fused_candidates[key].get(cid)

        if existing is not None:
            if existing["candidate_type"] != row["candidate_type"]:
                raise ValueError(
                    f"Candidate type mismatch between stages: {key}, {cid}"
                )
            if existing["stage2_rank"] is not None:
                raise ValueError(f"Duplicate Stage 2 candidate: {key}, {cid}")

            existing["stage2_rank"] = rank
            existing["clip_similarity"] = float(row["clip_similarity"])
            existing["rrf_score"] += 1.0 / (RRF_K + rank)

        else:
            fused_candidates[key][cid] = {
                "candidate_id": cid,
                "candidate_type": row["candidate_type"],
                "page_number": row["page_number"],
                "stage1_rank": None,
                "stage2_rank": rank,
                "stage1_score": None,
                "clip_similarity": float(row["clip_similarity"]),
                "rrf_score": 1.0 / (RRF_K + rank),
            }

        stage2_rows += 1
        stage2_questions.add(key)
        stage2_types[row["candidate_type"]] += 1

    # ---------------------------------------------------------
    # Validate source annotations and collect all positives
    # ---------------------------------------------------------
    print("Loading complete benchmark annotations...")

    positives = defaultdict(set)
    annotation_counts = Counter()
    seen_positive_records = set()
    source_question_count = 0

    for doc_index, doc_dir in enumerate(selected_docs, 1):
        doc_name = doc_dir.name
        print(f"[{doc_index}/{len(selected_docs)}] {doc_name}")

        questions = list(read_jsonl(doc_dir / "questions.jsonl"))
        labels = read_jsonl(doc_dir / "question_labels.jsonl")

        question_ids = {str(q["question_id"]) for q in questions}
        if len(question_ids) != len(questions):
            raise ValueError(f"Duplicate question IDs: {doc_name}")

        source_question_count += len(questions)

        for row in labels:
            status = row.get("label_status", "missing")
            annotation_counts[status] += 1

            if status != "positive":
                continue

            qid = str(row["question_id"])
            cid = row["candidate_id"]
            key = (doc_name, qid, cid)

            if qid not in question_ids:
                raise ValueError(f"Unknown positive question: {key}")

            if key in seen_positive_records:
                raise ValueError(f"Duplicate positive annotation: {key}")

            seen_positive_records.add(key)
            positives[(doc_name, qid)].add(cid)

    # ---------------------------------------------------------
    # Create fused rankings
    # ---------------------------------------------------------
    print("\nCreating fused rankings...")

    ranked_rows = []
    rankings = {}
    candidate_type_counts = Counter()
    shared_candidate_count = 0

    for key, candidates in fused_candidates.items():
        ordered = sorted(
            candidates.values(),
            key=lambda item: (
                -item["rrf_score"],
                item["candidate_id"],
            ),
        )

        rank_map = {}
        for rank, item in enumerate(ordered, 1):
            cid = item["candidate_id"]
            rank_map[cid] = rank
            candidate_type_counts[item["candidate_type"]] += 1

            if (
                item["stage1_rank"] is not None
                and item["stage2_rank"] is not None
            ):
                shared_candidate_count += 1

            ranked_rows.append({
                "doc_name": key[0],
                "question_id": key[1],
                **item,
                "rrf_rank": rank,
            })

        rankings[key] = rank_map

    # ---------------------------------------------------------
    # Evaluate against all explicit positives
    # ---------------------------------------------------------
    print("Evaluating fused rankings...")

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
        "evaluation": (
            f"Held-out SciEGQA benchmark RRF "
            f"{stage1_method} + CLIP image ablation"
        ),
        "method": (
            f"RRF fusion of {stage1_method} top-50 and "
            "Stage 2 CLIP image top-20"
        ),
        "rrf_constant": RRF_K,
        "stage1_method": stage1_method,
        "stage1_candidate_limit": 50,
        "stage2_method": "CLIP image retrieval",
        "stage2_candidate_limit": 20,
        "documents": len(selected_docs),
        "source_question_count": source_question_count,
        "stage1_question_count": len(stage1_questions),
        "stage2_question_count": len(stage2_questions),
        "ranked_question_count": len(rankings),
        "stage1_candidate_rows": stage1_rows,
        "stage2_candidate_rows": stage2_rows,
        "fused_candidate_rows": len(ranked_rows),
        "unique_candidate_count": len({
            (r["doc_name"], r["candidate_id"]) for r in ranked_rows
        }),
        "candidates_shared_between_stages": shared_candidate_count,
        "stage1_candidate_type_counts": dict(stage1_types),
        "stage2_candidate_type_counts": dict(stage2_types),
        "fused_candidate_type_counts": dict(candidate_type_counts),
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
            "conditional_denominator": (
                "Explicit positives in the union of Stage 1 and Stage 2."
            ),
            "macro_population": "Questions with at least one explicit positive.",
            "fusion": "Sum of reciprocal ranks from available lists.",
            "duplicate_candidates": (
                "Candidates appearing in both lists receive both contributions."
            ),
            "tie_break": "Ascending candidate_id.",
        },
    }

    # ---------------------------------------------------------
    # Save outputs
    # ---------------------------------------------------------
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

    print("\n===== STAGE 1 COMPONENT ABLATION COMPLETE =====")
    print("Documents:", len(selected_docs))
    print("Source questions:", source_question_count)
    print("Stage 1 rows:", stage1_rows)
    print("Stage 2 rows:", stage2_rows)
    print("Fused candidate rows:", len(ranked_rows))
    print("Shared candidates:", shared_candidate_count)
    print("Positive annotations:", total_positives)
    print("Positives in fused pool:", union_positive_count)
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
