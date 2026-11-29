
import json
import math
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = PROJECT_ROOT / "data" / "processed" / "pilot"

CANDIDATES_FILE = PILOT_DIR / "candidates.jsonl"
QUESTIONS_FILE = PILOT_DIR / "questions.jsonl"
LABELS_FILE = PILOT_DIR / "question_labels.jsonl"

CACHE_FILE = PILOT_DIR / "bge_m3_embeddings.npz"
OUTPUT_FILE = PILOT_DIR / "bge_m3_results.json"

MODEL_NAME = "BAAI/bge-m3"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

BATCH_SIZE = 1
MAX_SEQUENCE_LENGTH = 512
TOP_K_VALUES = (1, 5, 10)


def load_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def text_hash(text):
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


def load_cache():
    if not CACHE_FILE.exists():
        return {}, {}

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


def save_cache(candidate_cache, question_cache):
    candidate_keys = list(candidate_cache.keys())
    question_keys = list(question_cache.keys())

    candidate_embeddings = (
        np.stack([candidate_cache[k] for k in candidate_keys])
        if candidate_keys else np.empty((0, 1024), dtype=np.float32)
    )

    question_embeddings = (
        np.stack([question_cache[k] for k in question_keys])
        if question_keys else np.empty((0, 1024), dtype=np.float32)
    )

    np.savez_compressed(
        CACHE_FILE,
        candidate_keys=np.array(candidate_keys, dtype=str),
        candidate_embeddings=candidate_embeddings,
        question_keys=np.array(question_keys, dtype=str),
        question_embeddings=question_embeddings
    )


def main():
    candidates = load_jsonl(CANDIDATES_FILE)
    questions = load_jsonl(QUESTIONS_FILE)
    labels = load_jsonl(LABELS_FILE)

    print("Candidates:", len(candidates))
    print("Questions:", len(questions))
    print("Labels:", len(labels))
    print("Device:", DEVICE)

    # Check candidate IDs.
    candidate_ids = [c["candidate_id"] for c in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Duplicate candidate IDs detected.")

    # Group candidates by document.
    candidates_by_doc = defaultdict(list)
    for candidate in candidates:
        candidates_by_doc[candidate["doc_name"]].append(candidate)

    # Confirmed positive labels only.
    positives_by_question = defaultdict(set)
    for label in labels:
        if label["label_status"] == "positive":
            positives_by_question[label["question_id"]].add(
                label["candidate_id"]
            )

    print("\nLoading BGE-M3...")
    model = SentenceTransformer(
        MODEL_NAME,
        device=DEVICE,
        model_kwargs={"torch_dtype": torch.float16}
    )
    model.max_seq_length = MAX_SEQUENCE_LENGTH

    print("Model loaded.")
    print("Maximum sequence length:", model.max_seq_length)

    candidate_cache, question_cache = load_cache()

    # Cache key includes the text hash, so changed text is re-encoded.
    candidate_keys = {
        c["candidate_id"]: (
            c["candidate_id"] + ":" + text_hash(c.get("text", ""))
        )
        for c in candidates
    }

    question_keys = {
        q["question_id"]: (
            q["question_id"] + ":" + text_hash(q["query"])
        )
        for q in questions
    }

    missing_candidates = [
        c for c in candidates
        if c.get("text", "").strip()
        and candidate_keys[c["candidate_id"]] not in candidate_cache
    ]

    missing_questions = [
        q for q in questions
        if question_keys[q["question_id"]] not in question_cache
    ]

    print("\nNew candidate embeddings:", len(missing_candidates))
    print("New question embeddings:", len(missing_questions))

    # Encode candidate text in small batches.
    for start in range(0, len(missing_candidates), BATCH_SIZE):
        batch = missing_candidates[start:start + BATCH_SIZE]
        texts = [c["text"] for c in batch]

        vectors = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        for candidate, vector in zip(batch, vectors):
            candidate_cache[
                candidate_keys[candidate["candidate_id"]]
            ] = vector.astype(np.float32)

        print(
            f"Candidate embeddings: "
            f"{min(start + BATCH_SIZE, len(missing_candidates))}/"
            f"{len(missing_candidates)}"
        )

    # Encode question text.
    for question in missing_questions:
        vector = model.encode(
            [question["query"]],
            batch_size=1,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )[0]

        question_cache[
            question_keys[question["question_id"]]
        ] = vector.astype(np.float32)

    save_cache(candidate_cache, question_cache)

    print("\nEmbedding cache saved:", CACHE_FILE)

    # Rank candidates separately for each question.
    question_results = []

    for question in questions:
        question_id = question["question_id"]
        doc_name = question["doc_name"]

        document_candidates = candidates_by_doc.get(doc_name, [])
        relevant_ids = positives_by_question.get(question_id, set())

        if not document_candidates or not relevant_ids:
            print("Skipping question:", question_id)
            continue

        query_vector = question_cache[question_keys[question_id]]

        scored_candidates = []

        for candidate in document_candidates:
            text = candidate.get("text", "").strip()

            if text:
                key = candidate_keys[candidate["candidate_id"]]
                candidate_vector = candidate_cache[key]
                score = float(np.dot(query_vector, candidate_vector))
            else:
                # Text-only model cannot score image-only regions.
                score = 0.0

            scored_candidates.append((candidate, score))

        ranked = sorted(
            scored_candidates,
            key=lambda item: (
                -item[1],
                item[0]["candidate_id"]
            )
        )

        ranked_ids = [
            candidate["candidate_id"]
            for candidate, score in ranked
        ]

        document_ids = {
            c["candidate_id"] for c in document_candidates
        }

        missing_positives = relevant_ids - document_ids
        if missing_positives:
            raise ValueError(
                f"Positive candidates missing for {question_id}: "
                f"{missing_positives}"
            )

        metrics = {
            f"recall@{k}": recall_at_k(ranked_ids, relevant_ids, k)
            for k in TOP_K_VALUES
        }

        metrics["mrr"] = reciprocal_rank(ranked_ids, relevant_ids)

        for k in TOP_K_VALUES:
            metrics[f"ndcg@{k}"] = ndcg_at_k(
                ranked_ids, relevant_ids, k
            )

        question_results.append({
            "question_id": question_id,
            "doc_name": doc_name,
            "query": question["query"],
            "candidate_count": len(document_candidates),
            "positive_count": len(relevant_ids),
            "metrics": metrics,
            "top_10": [
                {
                    "candidate_id": candidate["candidate_id"],
                    "candidate_type": candidate["candidate_type"],
                    "page_number": candidate["page_number"],
                    "score": score,
                    "text_preview": candidate.get("text", "")[:250]
                }
                for candidate, score in ranked[:10]
            ]
        })

    if not question_results:
        raise ValueError("No questions could be evaluated.")

    metric_names = [
        "recall@1", "recall@5", "recall@10",
        "mrr", "ndcg@1", "ndcg@5", "ndcg@10"
    ]

    averages = {
        name: sum(r["metrics"][name] for r in question_results)
        / len(question_results)
        for name in metric_names
    }

    output = {
        "method": "BGE-M3 dense retrieval",
        "model": MODEL_NAME,
        "device": DEVICE,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "batch_size": BATCH_SIZE,
        "description": (
            "Text-only dense retrieval using normalized BGE-M3 embeddings "
            "and cosine similarity. Candidates are ranked within each "
            "question's source document."
        ),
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
        json.dump(output, file, indent=2, ensure_ascii=False)

    print("\n========== BGE-M3 BASELINE RESULTS ==========")
    print("Evaluated questions:", len(question_results))

    for name, value in averages.items():
        print(f"{name:12s}: {value:.4f}")

    print("\nResults saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
