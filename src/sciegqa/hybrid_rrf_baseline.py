
import json
import math
import re
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = PROJECT_ROOT / "data" / "processed" / "pilot"

CANDIDATES_FILE = PILOT_DIR / "candidates.jsonl"
QUESTIONS_FILE = PILOT_DIR / "questions.jsonl"
LABELS_FILE = PILOT_DIR / "question_labels.jsonl"
CACHE_FILE = PILOT_DIR / "bge_m3_embeddings.npz"

OUTPUT_FILE = PILOT_DIR / "hybrid_rrf_results.json"

RRF_K = 60
TOP_K_VALUES = (1, 5, 10)


def load_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def tokenize(text):
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def text_hash(text):
    """Hash the original, unchanged text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def recall_at_k(ranked_ids, relevant_ids, k):
    if not relevant_ids:
        return None

    return len(set(ranked_ids[:k]) & relevant_ids) / len(relevant_ids)


def reciprocal_rank(ranked_ids, relevant_ids):
    for rank, candidate_id in enumerate(ranked_ids, start=1):
        if candidate_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(ranked_ids, relevant_ids, k):
    if not relevant_ids:
        return None

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, candidate_id in enumerate(ranked_ids[:k], start=1)
        if candidate_id in relevant_ids
    )

    ideal_count = min(len(relevant_ids), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg else 0.0


def load_embedding_cache():
    if not CACHE_FILE.exists():
        raise FileNotFoundError(
            f"BGE-M3 embedding cache not found: {CACHE_FILE}"
        )

    data = np.load(CACHE_FILE, allow_pickle=False)

    candidate_cache = {
        key: vector
        for key, vector in zip(
            data["candidate_keys"].tolist(),
            data["candidate_embeddings"]
        )
    }

    question_cache = {
        key: vector
        for key, vector in zip(
            data["question_keys"].tolist(),
            data["question_embeddings"]
        )
    }

    return candidate_cache, question_cache


def average_metrics(question_results):
    metric_names = [
        "recall@1", "recall@5", "recall@10",
        "mrr", "ndcg@1", "ndcg@5", "ndcg@10"
    ]

    return {
        name: sum(
            result["metrics"][name]
            for result in question_results
        ) / len(question_results)
        for name in metric_names
    }


def main():
    candidates = load_jsonl(CANDIDATES_FILE)
    questions = load_jsonl(QUESTIONS_FILE)
    labels = load_jsonl(LABELS_FILE)

    candidate_cache, question_cache = load_embedding_cache()

    print("Candidates:", len(candidates))
    print("Questions:", len(questions))
    print("Labels:", len(labels))
    print("Cached candidate embeddings:", len(candidate_cache))
    print("Cached question embeddings:", len(question_cache))

    # Validate unique candidate IDs.
    candidate_ids = [c["candidate_id"] for c in candidates]

    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Duplicate candidate IDs found.")

    # Group candidates by source document.
    candidates_by_doc = defaultdict(list)

    for candidate in candidates:
        candidates_by_doc[candidate["doc_name"]].append(candidate)

    # Build confirmed positive relevance sets.
    positives_by_question = defaultdict(set)

    for label in labels:
        if label["label_status"] == "positive":
            positives_by_question[label["question_id"]].add(
                label["candidate_id"]
            )

    # Validate candidate embeddings.
    # IMPORTANT: Hash original text, not stripped text.
    for candidate in candidates:
        raw_text = candidate.get("text", "")

        if not raw_text.strip():
            continue

        key = (
            candidate["candidate_id"]
            + ":"
            + text_hash(raw_text)
        )

        if key not in candidate_cache:
            raise ValueError(
                f"Missing BGE-M3 embedding: "
                f"{candidate['candidate_id']}"
            )

    # Validate question embeddings.
    for question in questions:
        key = (
            question["question_id"]
            + ":"
            + text_hash(question["query"])
        )

        if key not in question_cache:
            raise ValueError(
                f"Missing question embedding: "
                f"{question['question_id']}"
            )

    print("\nEmbedding cache validation passed.")

    question_results = []

    for question in questions:
        question_id = question["question_id"]
        doc_name = question["doc_name"]
        query = question["query"]

        document_candidates = candidates_by_doc.get(doc_name, [])
        relevant_ids = positives_by_question.get(question_id, set())

        if not document_candidates or not relevant_ids:
            print("Skipping:", question_id)
            continue

        # Confirm positive candidates belong to this document.
        document_ids = {
            c["candidate_id"] for c in document_candidates
        }

        missing = relevant_ids - document_ids

        if missing:
            raise ValueError(
                f"Positive candidates missing for "
                f"{question_id}: {missing}"
            )

        # -------------------------------------------------
        # 1. BM25 ranking
        # -------------------------------------------------
        tokenized_corpus = [
            tokenize(candidate.get("text", ""))
            for candidate in document_candidates
        ]

        tokenized_query = tokenize(query)

        if not tokenized_query:
            raise ValueError(
                f"Question has no searchable tokens: {question_id}"
            )

        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = bm25.get_scores(tokenized_query)

        bm25_ranked = sorted(
            zip(document_candidates, bm25_scores),
            key=lambda item: (
                -float(item[1]),
                item[0]["candidate_id"]
            )
        )

        bm25_rank = {
            candidate["candidate_id"]: rank
            for rank, (candidate, score) in enumerate(
                bm25_ranked,
                start=1
            )
        }

        # -------------------------------------------------
        # 2. BGE-M3 dense ranking
        # -------------------------------------------------
        question_key = (
            question_id + ":" + text_hash(query)
        )

        query_vector = question_cache[question_key]

        dense_scores = {}

        for candidate in document_candidates:
            candidate_id = candidate["candidate_id"]

            # Preserve the original text for hashing.
            raw_text = candidate.get("text", "")

            if raw_text.strip():
                candidate_key = (
                    candidate_id + ":" + text_hash(raw_text)
                )

                candidate_vector = candidate_cache[candidate_key]

                # Embeddings are normalized, so dot product
                # is equivalent to cosine similarity.
                score = float(
                    np.dot(query_vector, candidate_vector)
                )
            else:
                # Text-only model cannot score image-only regions.
                score = 0.0

            dense_scores[candidate_id] = score

        dense_ranked = sorted(
            document_candidates,
            key=lambda candidate: (
                -dense_scores[candidate["candidate_id"]],
                candidate["candidate_id"]
            )
        )

        dense_rank = {
            candidate["candidate_id"]: rank
            for rank, candidate in enumerate(
                dense_ranked,
                start=1
            )
        }

        # -------------------------------------------------
        # 3. Reciprocal Rank Fusion
        # -------------------------------------------------
        fused_scores = {}

        for candidate in document_candidates:
            candidate_id = candidate["candidate_id"]

            fused_score = (
                1.0 / (RRF_K + bm25_rank[candidate_id])
                +
                1.0 / (RRF_K + dense_rank[candidate_id])
            )

            fused_scores[candidate_id] = fused_score

        hybrid_ranked = sorted(
            document_candidates,
            key=lambda candidate: (
                -fused_scores[candidate["candidate_id"]],
                candidate["candidate_id"]
            )
        )

        hybrid_ids = [
            candidate["candidate_id"]
            for candidate in hybrid_ranked
        ]

        # -------------------------------------------------
        # 4. Evaluation metrics
        # -------------------------------------------------
        metrics = {
            f"recall@{k}": recall_at_k(
                hybrid_ids,
                relevant_ids,
                k
            )
            for k in TOP_K_VALUES
        }

        metrics["mrr"] = reciprocal_rank(
            hybrid_ids,
            relevant_ids
        )

        for k in TOP_K_VALUES:
            metrics[f"ndcg@{k}"] = ndcg_at_k(
                hybrid_ids,
                relevant_ids,
                k
            )

        question_results.append({
            "question_id": question_id,
            "doc_name": doc_name,
            "query": query,
            "candidate_count": len(document_candidates),
            "positive_count": len(relevant_ids),
            "metrics": metrics,
            "top_10": [
                {
                    "candidate_id": candidate["candidate_id"],
                    "candidate_type": candidate["candidate_type"],
                    "page_number": candidate["page_number"],
                    "rrf_score": fused_scores[
                        candidate["candidate_id"]
                    ],
                    "bm25_rank": bm25_rank[
                        candidate["candidate_id"]
                    ],
                    "bge_m3_rank": dense_rank[
                        candidate["candidate_id"]
                    ],
                    "text_preview": candidate.get("text", "")[:250]
                }
                for candidate in hybrid_ranked[:10]
            ]
        })

        print(
            f"Evaluated {question_id}: "
            f"{len(document_candidates)} candidates"
        )

    if not question_results:
        raise ValueError("No questions were evaluated.")

    averages = average_metrics(question_results)

    output = {
        "method": "BM25 + BGE-M3 Reciprocal Rank Fusion",
        "bm25_method": "BM25Okapi",
        "dense_method": "BAAI/bge-m3",
        "fusion_method": "Reciprocal Rank Fusion",
        "rrf_constant": RRF_K,
        "evaluated_questions": len(question_results),
        "candidate_count": len(candidates),
        "positive_label_count": sum(
            len(positives_by_question.get(q["question_id"], set()))
            for q in questions
        ),
        "metric_averages": averages,
        "question_results": question_results
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n========== HYBRID RRF RESULTS ==========")
    print("Evaluated questions:", len(question_results))

    for name, value in averages.items():
        print(f"{name:12s}: {value:.4f}")

    print("\nResults saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
