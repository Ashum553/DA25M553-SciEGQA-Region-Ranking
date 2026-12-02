import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DOC_ROOT = ROOT / "data/processed/benchmark_corpus/benchmark/documents"
CACHE_ROOT = ROOT / "data/processed/benchmark_embeddings/bge_m3/benchmark"
OUTPUT_ROOT = ROOT / "data/processed/baseline_bge"

K_VALUES = (1, 5, 10, 20)
MODEL_NAME = "BAAI/bge-m3"
MODEL_DIMENSION = 1024


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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

    print("BGE-M3 benchmark baseline")
    print("Model:", MODEL_NAME)
    print("Similarity: cosine similarity")
    print("Documents:", len(selected_docs))
    print("Output:", output_dir)

    ranked_rows = []
    rankings = defaultdict(dict)
    positives = defaultdict(set)
    annotation_counts = Counter()
    seen_positive_records = set()

    question_count = 0
    ranked_question_count = 0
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
        question_by_id = {
            str(row["question_id"]): row for row in questions
        }

        if len(candidate_by_id) != len(candidates):
            raise ValueError(f"Duplicate candidate IDs in {doc_name}")
        if len(question_by_id) != len(questions):
            raise ValueError(f"Duplicate question IDs in {doc_name}")

        cache_path = CACHE_ROOT / f"{doc_name}.npz"
        if not cache_path.exists():
            raise FileNotFoundError(f"Missing BGE cache: {cache_path}")

        with np.load(cache_path, allow_pickle=False) as data:
            model_name = str(data["model_name"][0])
            dimension = int(data["embedding_dimension"][0])

            if model_name != MODEL_NAME:
                raise ValueError(
                    f"Unexpected model in {cache_path}: {model_name}"
                )
            if dimension != MODEL_DIMENSION:
                raise ValueError(
                    f"Unexpected embedding dimension in {cache_path}"
                )

            candidate_ids = data["candidate_ids"].astype(str).tolist()
            candidate_hashes = (
                data["candidate_text_sha256"].astype(str).tolist()
            )
            question_ids = data["question_ids"].astype(str).tolist()
            question_hashes = (
                data["question_text_sha256"].astype(str).tolist()
            )

            candidate_embeddings = data[
                "candidate_embeddings"
            ].astype(np.float32)
            question_embeddings = data[
                "question_embeddings"
            ].astype(np.float32)

        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError(f"Duplicate cached candidate IDs in {doc_name}")
        if len(set(question_ids)) != len(question_ids):
            raise ValueError(f"Duplicate cached question IDs in {doc_name}")

        if candidate_embeddings.shape != (
            len(candidate_ids), MODEL_DIMENSION
        ):
            raise ValueError(f"Invalid candidate embedding shape: {doc_name}")

        if question_embeddings.shape != (
            len(question_ids), MODEL_DIMENSION
        ):
            raise ValueError(f"Invalid question embedding shape: {doc_name}")

        if not np.isfinite(candidate_embeddings).all():
            raise ValueError(f"Non-finite candidate embeddings: {doc_name}")
        if not np.isfinite(question_embeddings).all():
            raise ValueError(f"Non-finite question embeddings: {doc_name}")

        # Validate that cached embeddings correspond to the current source text.
        for cid, text_hash in zip(candidate_ids, candidate_hashes):
            if cid not in candidate_by_id:
                raise ValueError(f"Cached candidate missing from corpus: {cid}")
            source_text = candidate_by_id[cid].get("text") or ""
            if sha256_text(source_text) != text_hash:
                raise ValueError(f"Candidate text hash mismatch: {doc_name}, {cid}")
            if candidate_by_id[cid]["candidate_type"] == "image":
                raise ValueError(f"Image candidate found in BGE cache: {cid}")

        for qid, text_hash in zip(question_ids, question_hashes):
            if qid not in question_by_id:
                raise ValueError(f"Cached question missing from corpus: {qid}")
            query = question_by_id[qid].get("query") or ""
            if sha256_text(query) != text_hash:
                raise ValueError(f"Question text hash mismatch: {doc_name}, {qid}")

        # Normalize again to protect against float16 rounding.
        candidate_norms = np.linalg.norm(
            candidate_embeddings, axis=1, keepdims=True
        )
        question_norms = np.linalg.norm(
            question_embeddings, axis=1, keepdims=True
        )

        if np.any(candidate_norms == 0) or np.any(question_norms == 0):
            raise ValueError(f"Zero-length embedding found in {doc_name}")

        candidate_embeddings /= candidate_norms
        question_embeddings /= question_norms

        candidate_count += len(candidate_ids)
        candidate_type_counts.update(
            candidate_by_id[cid]["candidate_type"]
            for cid in candidate_ids
        )
        question_count += len(questions)

        candidate_index = {
            cid: i for i, cid in enumerate(candidate_ids)
        }
        question_index = {
            qid: i for i, qid in enumerate(question_ids)
        }

        # Rank all cached text candidates for each question.
        for question in questions:
            qid = str(question["question_id"])

            # Empty-query questions have no BGE embedding.
            if qid not in question_index:
                continue

            query_vector = question_embeddings[question_index[qid]]
            scores = candidate_embeddings @ query_vector

            order = sorted(
                range(len(candidate_ids)),
                key=lambda i: (
                    -float(scores[i]),
                    candidate_ids[i],
                ),
            )

            ranked_question_count += 1

            for rank, index in enumerate(order, 1):
                cid = candidate_ids[index]
                candidate = candidate_by_id[cid]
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
                    "query": question.get("query", ""),
                    "candidate_type": candidate["candidate_type"],
                    "page_number": candidate["page_number"],
                    "bge_score": float(scores[index]),
                    "bge_rank": rank,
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
            f"Questions ranked: {len(question_ids)} | "
            f"BGE candidates: {len(candidate_ids)}"
        )

    print("\nEvaluating BGE-M3 rankings...")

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
        "evaluation": "Held-out SciEGQA benchmark BGE-M3 baseline",
        "method": (
            "BGE-M3 cosine similarity over all cached non-image "
            "text candidates per document"
        ),
        "model": MODEL_NAME,
        "embedding_dimension": MODEL_DIMENSION,
        "documents": len(selected_docs),
        "ranked_question_count": ranked_question_count,
        "source_question_count": question_count,
        "ranked_candidate_count": len(ranked_rows),
        "unique_candidate_count": candidate_count,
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
            "conditional_denominator": (
                "Explicit positives in the BGE-M3 cached text candidate pool."
            ),
            "macro_population": "Questions with at least one explicit positive.",
            "image_candidates": "Excluded from the BGE-M3 candidate pool.",
            "similarity": "Cosine similarity after L2 normalization.",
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

    print("\n===== BGE-M3 BASELINE COMPLETE =====")
    print("Documents:", len(selected_docs))
    print("Source questions:", question_count)
    print("Questions ranked:", ranked_question_count)
    print("Ranked candidate rows:", len(ranked_rows))
    print("Unique candidates:", candidate_count)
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
