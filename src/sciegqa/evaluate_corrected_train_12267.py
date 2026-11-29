
import json
import re
import hashlib
import math
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


BASE = Path("data/processed/pilot")
TARGET_QID = "train_12267"
TARGET_CID = "f8262ad84e73"
RRF_K = 60


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize(text):
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def cache_key(identifier, text):
    digest = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()
    return f"{identifier}:{digest}"


def calculate_metrics(ranks, relevant_count):
    result = {}

    for k in (1, 5, 10, 20, 50):
        hits = sum(rank <= k for rank in ranks)

        result[f"recall@{k}"] = (
            hits / relevant_count if relevant_count else 0.0
        )

        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in ranks if rank <= k
        )

        ideal_count = min(relevant_count, k)
        idcg = sum(
            1.0 / math.log2(i + 2)
            for i in range(ideal_count)
        )

        result[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0

    result["mrr"] = (
        1.0 / min(ranks) if ranks else 0.0
    )

    return result


def main():
    candidates = read_jsonl(BASE / "candidates.jsonl")
    questions = read_jsonl(BASE / "questions.jsonl")
    labels = read_jsonl(BASE / "question_labels.jsonl")
    corrected = read_jsonl(
        Path("metadata/corrected_relevance_judgments.jsonl")
    )

    question = next(
        q for q in questions
        if q["question_id"] == TARGET_QID
    )

    doc_candidates = [
        c for c in candidates
        if c["doc_name"] == question["doc_name"]
    ]

    candidate = next(
        c for c in doc_candidates
        if c["candidate_id"] == TARGET_CID
    )

    query = question["query"]

    # Load the existing BGE-M3 cache.
    cache = np.load(BASE / "bge_m3_embeddings.npz")

    candidate_keys = cache["candidate_keys"].tolist()
    candidate_embeddings = cache["candidate_embeddings"]

    question_keys = cache["question_keys"].tolist()
    question_embeddings = cache["question_embeddings"]

    candidate_cache = {
        key: i for i, key in enumerate(candidate_keys)
    }
    question_cache = {
        key: i for i, key in enumerate(question_keys)
    }

    query_key = cache_key(TARGET_QID, query)

    if query_key not in question_cache:
        raise ValueError("Question embedding not found in cache.")

    query_vector = question_embeddings[
        question_cache[query_key]
    ]

    # BM25 scores for every candidate in this document.
    tokenized = [
        tokenize(c.get("text", ""))
        for c in doc_candidates
    ]

    bm25 = BM25Okapi(tokenized)
    query_tokens = tokenize(query)
    bm25_scores = bm25.get_scores(query_tokens)

    bm25_order = sorted(
        range(len(doc_candidates)),
        key=lambda i: (
            -float(bm25_scores[i]),
            doc_candidates[i]["candidate_id"]
        )
    )

    bm25_ranks = {
        doc_candidates[index]["candidate_id"]: rank
        for rank, index in enumerate(bm25_order, start=1)
    }

    # BGE-M3 cosine scores from normalized cached embeddings.
    dense_scores = {}

    for c in doc_candidates:
        text = c.get("text", "")
        key = cache_key(c["candidate_id"], text)

        if not text.strip():
            dense_scores[c["candidate_id"]] = 0.0
        elif key not in candidate_cache:
            raise ValueError(
                f"Missing BGE embedding: {c['candidate_id']}"
            )
        else:
            vector = candidate_embeddings[
                candidate_cache[key]
            ]
            dense_scores[c["candidate_id"]] = float(
                np.dot(query_vector, vector)
            )

    dense_order = sorted(
        doc_candidates,
        key=lambda c: (
            -dense_scores[c["candidate_id"]],
            c["candidate_id"]
        )
    )

    dense_ranks = {
        c["candidate_id"]: rank
        for rank, c in enumerate(dense_order, start=1)
    }

    # Reciprocal Rank Fusion.
    hybrid_scores = {}

    for c in doc_candidates:
        cid = c["candidate_id"]

        hybrid_scores[cid] = (
            1.0 / (RRF_K + bm25_ranks[cid])
            + 1.0 / (RRF_K + dense_ranks[cid])
        )

    hybrid_order = sorted(
        doc_candidates,
        key=lambda c: (
            -hybrid_scores[c["candidate_id"]],
            c["candidate_id"]
        )
    )

    hybrid_ranks = {
        c["candidate_id"]: rank
        for rank, c in enumerate(hybrid_order, start=1)
    }

    # Get the five original positive candidates.
    original_positive_ids = {
        r["candidate_id"]
        for r in labels
        if r["question_id"] == TARGET_QID
        and r["label_status"] == "positive"
    }

    # Get the manually corrected relevant candidates.
    corrected_positive_ids = {
        r["candidate_id"]
        for r in corrected
        if r["question_id"] == TARGET_QID
        and r["corrected_relevance"] == 1
    }

    rankings = {
        "BM25": bm25_ranks,
        "BGE-M3": dense_ranks,
        "Hybrid RRF": hybrid_ranks
    }

    print("QUESTION:", TARGET_QID)
    print("Query:", query)
    print("Document candidates:", len(doc_candidates))

    print("\nCORRECTED EVIDENCE CANDIDATE")
    print("Candidate:", TARGET_CID)
    print("Page:", candidate["page_number"])
    print("Type:", candidate["candidate_type"])

    for model, rank_map in rankings.items():
        print(f"{model} rank:", rank_map[TARGET_CID])

    print("\nORIGINAL POSITIVE CANDIDATE RANKS")

    for model, rank_map in rankings.items():
        ranks = sorted(
            rank_map[cid]
            for cid in original_positive_ids
        )
        print(model, ranks)

    print("\nORIGINAL VS CORRECTED METRICS")

    for model, rank_map in rankings.items():
        original_ranks = sorted(
            rank_map[cid]
            for cid in original_positive_ids
        )

        corrected_ranks = sorted(
            rank_map[cid]
            for cid in corrected_positive_ids
        )

        print(f"\n{model}")
        print(
            "Original:",
            json.dumps(
                calculate_metrics(
                    original_ranks,
                    len(original_positive_ids)
                ),
                indent=2
            )
        )
        print(
            "Corrected:",
            json.dumps(
                calculate_metrics(
                    corrected_ranks,
                    len(corrected_positive_ids)
                ),
                indent=2
            )
        )

    print("\nNo original files were modified.")


if __name__ == "__main__":
    main()
