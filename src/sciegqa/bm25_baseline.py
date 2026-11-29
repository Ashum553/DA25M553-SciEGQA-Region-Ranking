import json
import math
import re
from collections import defaultdict, Counter
from pathlib import Path

from rank_bm25 import BM25Okapi


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = PROJECT_ROOT / "data" / "processed" / "pilot"

CANDIDATES_FILE = PILOT_DIR / "candidates.jsonl"
QUESTIONS_FILE = PILOT_DIR / "questions.jsonl"
LABELS_FILE = PILOT_DIR / "question_labels.jsonl"
OUTPUT_FILE = PILOT_DIR / "bm25_results.json"

TOP_K_VALUES = (1, 5, 10)


def load_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def tokenize(text):
    """Normalize candidate/question text and split into word tokens."""
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def recall_at_k(ranked_ids, relevant_ids, k):
    if not relevant_ids:
        return None
    retrieved = set(ranked_ids[:k])
    return len(retrieved & relevant_ids) / len(relevant_ids)


def reciprocal_rank(ranked_ids, relevant_ids):
    for rank, candidate_id in enumerate(ranked_ids, start=1):
        if candidate_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids, relevant_ids, k):
    if not relevant_ids:
        return None

    dcg = 0.0
    for rank, candidate_id in enumerate(ranked_ids[:k], start=1):
        if candidate_id in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_count = min(len(relevant_ids), k)
    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg else 0.0


def main():
    candidates = load_jsonl(CANDIDATES_FILE)
    questions = load_jsonl(QUESTIONS_FILE)
    labels = load_jsonl(LABELS_FILE)

    print("Loaded candidates:", len(candidates))
    print("Loaded questions:", len(questions))
    print("Loaded labels:", len(labels))

    # Group candidates by their source document.
    candidates_by_doc = defaultdict(list)
    candidate_ids = set()

    for candidate in candidates:
        candidate_id = candidate["candidate_id"]

        if candidate_id in candidate_ids:
            raise ValueError(f"Duplicate candidate ID: {candidate_id}")

        candidate_ids.add(candidate_id)
        candidates_by_doc[candidate["doc_name"]].append(candidate)

    # Keep only confirmed positive labels.
    positives_by_question = defaultdict(set)

    for label in labels:
        if label["label_status"] == "positive":
            positives_by_question[label["question_id"]].add(
                label["candidate_id"]
            )

    # Rank each question against all candidates in its document.
    question_results = []

    for question in questions:
        question_id = question["question_id"]
        doc_name = question["doc_name"]
        query = question["query"]

        document_candidates = candidates_by_doc.get(doc_name, [])

        if not document_candidates:
            print(f"WARNING: No candidates found for {question_id}")
            continue

        # Build a BM25 corpus for this document.
        tokenized_corpus = [
            tokenize(candidate.get("text", ""))
            for candidate in document_candidates
        ]

        tokenized_query = tokenize(query)

        if not tokenized_query:
            raise ValueError(f"Question has no searchable tokens: {question_id}")

        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(tokenized_query)

        ranked = sorted(
            zip(document_candidates, scores),
            key=lambda item: (-float(item[1]), item[0]["candidate_id"])
        )

        ranked_ids = [
            candidate["candidate_id"]
            for candidate, score in ranked
        ]

        relevant_ids = positives_by_question.get(question_id, set())

        # Confirm that every positive label belongs to this document.
        document_candidate_ids = {
            candidate["candidate_id"] for candidate in document_candidates
        }

        missing_positives = relevant_ids - document_candidate_ids
        if missing_positives:
            raise ValueError(
                f"Positive candidates missing from document {doc_name}: "
                f"{missing_positives}"
            )

        if not relevant_ids:
            print(f"WARNING: No confirmed positive labels for {question_id}")
            continue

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
            "query": query,
            "candidate_count": len(document_candidates),
            "positive_count": len(relevant_ids),
            "metrics": metrics,
            "top_10": [
                {
                    "candidate_id": candidate["candidate_id"],
                    "candidate_type": candidate["candidate_type"],
                    "page_number": candidate["page_number"],
                    "score": float(score),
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
        name: sum(result["metrics"][name] for result in question_results)
        / len(question_results)
        for name in metric_names
    }

    output = {
        "method": "BM25",
        "description": (
            "Text-only BM25 ranking over all extracted candidates "
            "within each question's document."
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

    print("\n========== BM25 BASELINE RESULTS ==========")
    print("Evaluated questions:", len(question_results))

    for name, value in averages.items():
        print(f"{name:12s}: {value:.4f}")

    print("\nResults saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
