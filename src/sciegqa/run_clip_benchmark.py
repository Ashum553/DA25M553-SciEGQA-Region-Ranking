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
VISUAL_ROOT = ROOT / "data/processed/visual_benchmark/benchmark"
CACHE_ROOT = ROOT / "data/processed/stage2_clip_cache_benchmark/benchmark"
OUTPUT_ROOT = ROOT / "data/processed/baseline_clip"

MODEL_NAME = "openai/clip-vit-base-patch32"
MODEL_DIMENSION = 512
K_VALUES = (1, 5, 10, 20)

POOLS = {
    "all_visual": {"image", "table"},
    "image_only": {"image"},
    "table_only": {"table"},
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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

    print("CLIP benchmark baseline")
    print("Model:", MODEL_NAME)
    print("Embedding dimension:", MODEL_DIMENSION)
    print("Pools:", ", ".join(POOLS))
    print("Documents:", len(selected_docs))
    print("Output:", output_dir)

    ranked_rows = []
    rankings = {
        pool: defaultdict(dict) for pool in POOLS
    }
    positives = {
        pool: defaultdict(set) for pool in POOLS
    }

    annotation_counts = Counter()
    candidate_type_counts = Counter()

    source_question_count = 0
    ranked_question_count = 0
    unique_visual_candidates = set()
    seen_positive_records = set()

    for doc_index, doc_dir in enumerate(selected_docs, 1):
        doc_name = doc_dir.name
        print(f"\n[{doc_index}/{len(selected_docs)}] {doc_name}")

        questions = read_jsonl(doc_dir / "questions.jsonl")
        source_question_count += len(questions)

        visual_candidates = [
            row for row in read_jsonl(VISUAL_ROOT / "visual_candidates.jsonl")
            if row["doc_name"] == doc_name
        ]

        labels = [
            row for row in read_jsonl(
                VISUAL_ROOT / "visual_question_labels.jsonl"
            )
            if row["question_id"] in {
                str(q["question_id"]) for q in questions
            }
        ]

        candidate_by_id = {
            row["candidate_id"]: row for row in visual_candidates
        }

        if len(candidate_by_id) != len(visual_candidates):
            raise ValueError(f"Duplicate visual candidate IDs in {doc_name}")

        cache_path = CACHE_ROOT / f"{doc_name}.npz"
        if not cache_path.exists():
            raise FileNotFoundError(f"Missing CLIP cache: {cache_path}")

        with np.load(cache_path, allow_pickle=False) as data:
            model_name = str(data["model_name"].item())
            dimension = int(data["embedding_dim"])
            normalized = bool(data["normalized"])
            split = str(data["split"].item())

            if model_name != MODEL_NAME:
                raise ValueError(f"Unexpected CLIP model in {doc_name}")
            if dimension != MODEL_DIMENSION:
                raise ValueError(f"Unexpected CLIP dimension in {doc_name}")
            if split != "benchmark":
                raise ValueError(f"Wrong cache split in {doc_name}: {split}")

            cached_ids = data["image_candidate_ids"].astype(str).tolist()
            crop_hashes = data["image_sha256"].astype(str).tolist()
            image_embeddings = data["image_embeddings"].astype(np.float32)

            question_ids = data["question_ids"].astype(str).tolist()
            question_hashes = data["question_sha256"].astype(str).tolist()
            question_embeddings = data["question_embeddings"].astype(np.float32)

        if not normalized:
            raise ValueError(f"CLIP embeddings are not normalized: {doc_name}")

        if image_embeddings.shape != (len(cached_ids), MODEL_DIMENSION):
            raise ValueError(f"Invalid image embedding shape: {doc_name}")
        if question_embeddings.shape != (len(question_ids), MODEL_DIMENSION):
            raise ValueError(f"Invalid question embedding shape: {doc_name}")

        if not np.isfinite(image_embeddings).all():
            raise ValueError(f"Non-finite image embeddings: {doc_name}")
        if not np.isfinite(question_embeddings).all():
            raise ValueError(f"Non-finite question embeddings: {doc_name}")

        if len(set(cached_ids)) != len(cached_ids):
            raise ValueError(f"Duplicate cached crop IDs: {doc_name}")
        if len(set(question_ids)) != len(question_ids):
            raise ValueError(f"Duplicate cached question IDs: {doc_name}")

        cache_id_to_hash = dict(zip(cached_ids, crop_hashes))
        cache_question_to_hash = dict(zip(question_ids, question_hashes))

        # Validate every visual crop against the cached content hash.
        for cid, candidate in candidate_by_id.items():
            if cid not in cache_id_to_hash:
                raise ValueError(
                    f"Visual candidate missing from CLIP cache: {doc_name}, {cid}"
                )

            crop_path = ROOT / candidate["crop_path"]
            if not crop_path.exists():
                raise FileNotFoundError(crop_path)

            if sha256_file(crop_path) != cache_id_to_hash[cid]:
                raise ValueError(
                    f"Visual crop hash mismatch: {doc_name}, {cid}"
                )

        # Match question embeddings and validate question text hashes.
        question_index = {
            qid: i for i, qid in enumerate(question_ids)
        }
        image_index = {
            cid: i for i, cid in enumerate(cached_ids)
        }

        question_by_id = {
            str(q["question_id"]): q for q in questions
        }

        for qid, question in question_by_id.items():
            if qid not in question_index:
                raise ValueError(
                    f"Question missing from CLIP cache: {doc_name}, {qid}"
                )

            expected_hash = hashlib.sha256(
                (question.get("query") or "").encode("utf-8")
            ).hexdigest()

            if cache_question_to_hash[qid] != expected_hash:
                raise ValueError(
                    f"Question text hash mismatch: {doc_name}, {qid}"
                )

        candidate_type_counts.update(
            row["candidate_type"] for row in visual_candidates
        )
        unique_visual_candidates.update(
            (doc_name, cid) for cid in candidate_by_id
        )

        # Validate positive annotations and construct each pool's qrels.
        for row in labels:
            status = row.get("label_status", "missing")
            annotation_counts[status] += 1

            if status != "positive":
                continue

            qid = str(row["question_id"])
            cid = row["candidate_id"]
            key = (doc_name, qid, cid)

            if key in seen_positive_records:
                raise ValueError(f"Duplicate positive visual label: {key}")
            seen_positive_records.add(key)

            if cid not in candidate_by_id:
                raise ValueError(
                    f"Positive label references unknown visual candidate: {key}"
                )

            candidate_type = candidate_by_id[cid]["candidate_type"]

            for pool, allowed_types in POOLS.items():
                if candidate_type in allowed_types:
                    positives[pool][(doc_name, qid)].add(cid)

        # Rank visual candidates for every question in this document.
        if visual_candidates:
            for question in questions:
                qid = str(question["question_id"])
                qvec = question_embeddings[question_index[qid]]

                scored = []
                for candidate in visual_candidates:
                    cid = candidate["candidate_id"]
                    vector = image_embeddings[image_index[cid]]
                    score = float(np.dot(qvec, vector))

                    scored.append({
                        "doc_name": doc_name,
                        "question_id": qid,
                        "candidate_id": cid,
                        "candidate_type": candidate["candidate_type"],
                        "page_number": candidate["page_number"],
                        "clip_score": score,
                    })

                pool_orders = {}
                for pool, allowed_types in POOLS.items():
                    pool_rows = [
                        row for row in scored
                        if row["candidate_type"] in allowed_types
                    ]
                    pool_rows.sort(
                        key=lambda row: (
                            -row["clip_score"],
                            row["candidate_id"],
                        )
                    )

                    pool_orders[pool] = pool_rows

                    for rank, row in enumerate(pool_rows, 1):
                        key = (doc_name, qid)
                        rankings[pool][key][row["candidate_id"]] = rank

                ranked_question_count += 1

                all_ids = {
                    row["candidate_id"]: row for row in pool_orders["all_visual"]
                }

                for cid, row in all_ids.items():
                    ranked_rows.append({
                        **row,
                        "rank_all_visual": rankings["all_visual"][
                            (doc_name, qid)
                        ][cid],
                        "rank_image_only": rankings["image_only"][
                            (doc_name, qid)
                        ].get(cid),
                        "rank_table_only": rankings["table_only"][
                            (doc_name, qid)
                        ].get(cid),
                    })

        print(
            f"  Questions: {len(questions)} | "
            f"Visual candidates: {len(visual_candidates)} | "
            f"Positive visual labels: "
            f"{sum(r.get('label_status') == 'positive' for r in labels)}"
        )

    print("\nEvaluating CLIP visual rankings...")

    pool_summaries = {}

    for pool in POOLS:
        question_results = []
        union_positive_count = 0
        covered_questions = set()

        for key, positive_ids in positives[pool].items():
            rank_map = rankings[pool].get(key, {})
            available = positive_ids & set(rank_map)
            union_positive_count += len(available)

            if available:
                covered_questions.add(key)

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

        total_positives = sum(
            len(ids) for ids in positives[pool].values()
        )

        pool_summaries[pool] = {
            "positive_bearing_question_count": len(question_results),
            "questions_with_positive_in_candidate_pool": len(covered_questions),
            "questions_without_positive_in_candidate_pool": (
                len(question_results) - len(covered_questions)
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
            "end_to_end_macro_metrics": macro_average(
                question_results, "end_to_end"
            ),
            "conditional_candidate_pool_macro_metrics": macro_average(
                covered_results, "conditional_candidate_pool"
            ),
            "per_question_metrics": question_results,
        }

    summary = {
        "evaluation": "Held-out SciEGQA benchmark CLIP visual baseline",
        "model": MODEL_NAME,
        "embedding_dimension": MODEL_DIMENSION,
        "similarity": "Dot product of L2-normalized CLIP embeddings",
        "documents": len(selected_docs),
        "source_question_count": source_question_count,
        "ranked_question_count": ranked_question_count,
        "ranked_candidate_rows": len(ranked_rows),
        "unique_visual_candidate_count": len(unique_visual_candidates),
        "candidate_type_counts": dict(candidate_type_counts),
        "annotation_status_counts": dict(annotation_counts),
        "pools": {
            pool: {
                key: value
                for key, value in result.items()
                if key != "per_question_metrics"
            }
            for pool, result in pool_summaries.items()
        },
        "evaluation_policy": {
            "relevance": "Only explicit positive visual annotations count as relevant.",
            "unlabelled": "Not treated as confirmed negatives.",
            "uncertain": "Excluded from positive and negative judgments.",
            "missing": "Not treated as confirmed negatives.",
            "macro_population": (
                "Questions with at least one explicit positive in the respective pool."
            ),
            "image_only": "Ranks image candidates only.",
            "table_only": "Ranks table candidates only.",
            "all_visual": "Ranks image and table candidates together.",
        },
    }

    output_dir.mkdir(parents=True)

    with (output_dir / "ranked_candidates.jsonl").open("w") as f:
        for row in ranked_rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")

    with (output_dir / "evaluation_summary.json").open("w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    for pool, result in pool_summaries.items():
        with (output_dir / f"{pool}_per_question_metrics.jsonl").open("w") as f:
            for row in result["per_question_metrics"]:
                f.write(json.dumps(row, allow_nan=False) + "\n")

        with (output_dir / f"{pool}_per_question_metrics.csv").open(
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

            for row in result["per_question_metrics"]:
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

    print("\n===== CLIP VISUAL BASELINE COMPLETE =====")
    print("Documents:", len(selected_docs))
    print("Questions:", source_question_count)
    print("Questions ranked:", ranked_question_count)
    print("Unique visual candidates:", len(unique_visual_candidates))
    print("Candidate types:", dict(candidate_type_counts))

    for pool, result in pool_summaries.items():
        print(f"\n--- {pool.upper()} ---")
        print(
            "Positive annotations:",
            result["total_annotated_positive_candidates"],
        )
        print(
            "Positives retrieved:",
            result["positive_candidates_in_pool"],
        )
        print(
            "Positive coverage:",
            f"{result['candidate_pool_positive_coverage']:.4%}",
        )
        print("End-to-end metrics:")
        print(json.dumps(result["end_to_end_macro_metrics"], indent=2))
        print("Conditional metrics:")
        print(json.dumps(
            result["conditional_candidate_pool_macro_metrics"], indent=2
        ))

    print("\nSaved to:", output_dir)


if __name__ == "__main__":
    main()
