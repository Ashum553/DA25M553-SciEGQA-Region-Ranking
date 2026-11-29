
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

ROOT = Path("data/processed/pilot")

CANDIDATES_FILE = ROOT / "candidates.jsonl"
QUESTIONS_FILE = ROOT / "questions.jsonl"
LABELS_FILE = ROOT / "question_labels.jsonl"
CACHE_FILE = ROOT / "bge_m3_embeddings.npz"

OUTPUT_JSON = ROOT / "full_ranking_audit.json"
OUTPUT_CSV = ROOT / "positive_candidate_ranks.csv"

RRF_K = 60
K_VALUES = [1, 5, 10, 20, 50]


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

def load_jsonl(path):
    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def tokenize(text):
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def text_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

def recall_at_k(ranked_ids, relevant_ids, k):
    if not relevant_ids:
        return None

    retrieved = set(ranked_ids[:k])

    return (
        len(retrieved & relevant_ids)
        / len(relevant_ids)
    )


def reciprocal_rank(ranked_ids, relevant_ids):
    for rank, candidate_id in enumerate(
        ranked_ids,
        start=1
    ):
        if candidate_id in relevant_ids:
            return 1.0 / rank

    return 0.0


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

def main():

    print("\nLoading candidate corpus...")

    candidates = load_jsonl(CANDIDATES_FILE)
    questions = load_jsonl(QUESTIONS_FILE)
    labels = load_jsonl(LABELS_FILE)

    print("Candidates:", len(candidates))
    print("Questions:", len(questions))
    print("Label records:", len(labels))

    candidates_by_doc = defaultdict(list)

    candidate_by_id = {}

    for candidate in candidates:
        cid = candidate["candidate_id"]

        if cid in candidate_by_id:
            raise ValueError(
                f"Duplicate candidate ID: {cid}"
            )

        candidate_by_id[cid] = candidate

        candidates_by_doc[
            candidate["doc_name"]
        ].append(candidate)

    questions_by_id = {
        q["question_id"]: q
        for q in questions
    }

    # Only confirmed positive labels are relevant.
    positives_by_question = defaultdict(set)

    for label in labels:
        if label.get("label_status") == "positive":
            positives_by_question[
                label["question_id"]
            ].add(label["candidate_id"])

    # -----------------------------------------------------
    # LOAD EXISTING BGE-M3 CACHE
    # -----------------------------------------------------

    print("\nLoading BGE-M3 embedding cache...")

    with np.load(CACHE_FILE) as cache:

        candidate_cache = dict(
            zip(
                cache["candidate_keys"].tolist(),
                cache["candidate_embeddings"]
            )
        )

        question_cache = dict(
            zip(
                cache["question_keys"].tolist(),
                cache["question_embeddings"]
            )
        )

    print(
        "Cached candidate embeddings:",
        len(candidate_cache)
    )

    print(
        "Cached question embeddings:",
        len(question_cache)
    )

    # -----------------------------------------------------
    # VALIDATE CACHE KEYS
    # -----------------------------------------------------

    candidate_keys = {}

    for candidate in candidates:

        cid = candidate["candidate_id"]
        raw_text = candidate.get("text", "")

        if raw_text.strip():

            key = cid + ":" + text_hash(raw_text)

            if key not in candidate_cache:
                raise ValueError(
                    f"Missing candidate embedding: {cid}"
                )

            candidate_keys[cid] = key

    question_keys = {}

    for question in questions:

        qid = question["question_id"]
        query = question["query"]

        key = qid + ":" + text_hash(query)

        if key not in question_cache:
            raise ValueError(
                f"Missing question embedding: {qid}"
            )

        question_keys[qid] = key

    print("Cache validation passed.")

    # -----------------------------------------------------
    # RANKING AND EVALUATION
    # -----------------------------------------------------

    all_question_results = []
    all_positive_rows = []

    for index, question in enumerate(
        questions,
        start=1
    ):

        qid = question["question_id"]
        doc_name = question["doc_name"]
        query = question["query"]

        document_candidates = candidates_by_doc.get(
            doc_name,
            []
        )

        if not document_candidates:
            raise ValueError(
                f"No candidates for {qid}, document {doc_name}"
            )

        relevant_ids = positives_by_question.get(
            qid,
            set()
        )

        if not relevant_ids:
            raise ValueError(
                f"No positive labels for {qid}"
            )

        document_candidate_ids = {
            c["candidate_id"]
            for c in document_candidates
        }

        missing_positives = (
            relevant_ids - document_candidate_ids
        )

        if missing_positives:
            raise ValueError(
                f"Positive candidates missing from corpus "
                f"for {qid}: {missing_positives}"
            )

        # -------------------------------------------------
        # 1. BM25
        # -------------------------------------------------

        tokenized_corpus = [
            tokenize(c.get("text", ""))
            for c in document_candidates
        ]

        tokenized_query = tokenize(query)

        if not tokenized_query:
            raise ValueError(
                f"Question has no searchable tokens: {qid}"
            )

        bm25 = BM25Okapi(tokenized_corpus)

        bm25_scores = bm25.get_scores(
            tokenized_query
        )

        bm25_ranked = sorted(
            zip(document_candidates, bm25_scores),
            key=lambda item: (
                -float(item[1]),
                item[0]["candidate_id"]
            )
        )

        bm25_ids = [
            candidate["candidate_id"]
            for candidate, score in bm25_ranked
        ]

        bm25_rank = {
            cid: rank
            for rank, cid in enumerate(
                bm25_ids,
                start=1
            )
        }

        # -------------------------------------------------
        # 2. BGE-M3
        # -------------------------------------------------

        query_vector = question_cache[
            question_keys[qid]
        ]

        dense_scores = {}

        for candidate in document_candidates:

            cid = candidate["candidate_id"]
            raw_text = candidate.get("text", "")

            if raw_text.strip():

                candidate_vector = candidate_cache[
                    candidate_keys[cid]
                ]

                score = float(
                    np.dot(
                        query_vector,
                        candidate_vector
                    )
                )

            else:
                score = 0.0

            dense_scores[cid] = score

        dense_ranked = sorted(
            document_candidates,
            key=lambda candidate: (
                -dense_scores[
                    candidate["candidate_id"]
                ],
                candidate["candidate_id"]
            )
        )

        dense_ids = [
            candidate["candidate_id"]
            for candidate in dense_ranked
        ]

        dense_rank = {
            cid: rank
            for rank, cid in enumerate(
                dense_ids,
                start=1
            )
        }

        # -------------------------------------------------
        # 3. HYBRID RRF
        # -------------------------------------------------

        fused_scores = {}

        for candidate in document_candidates:

            cid = candidate["candidate_id"]

            fused_scores[cid] = (
                1.0 / (RRF_K + bm25_rank[cid])
                +
                1.0 / (RRF_K + dense_rank[cid])
            )

        hybrid_ranked = sorted(
            document_candidates,
            key=lambda candidate: (
                -fused_scores[
                    candidate["candidate_id"]
                ],
                candidate["candidate_id"]
            )
        )

        hybrid_ids = [
            candidate["candidate_id"]
            for candidate in hybrid_ranked
        ]

        # -------------------------------------------------
        # 4. METRICS
        # -------------------------------------------------

        rankings = {
            "BM25": bm25_ids,
            "BGE-M3": dense_ids,
            "Hybrid": hybrid_ids
        }

        method_metrics = {}

        for method, ranked_ids in rankings.items():

            metrics = {
                f"recall@{k}": recall_at_k(
                    ranked_ids,
                    relevant_ids,
                    k
                )
                for k in K_VALUES
            }

            metrics["mrr"] = reciprocal_rank(
                ranked_ids,
                relevant_ids
            )

            method_metrics[method] = metrics

        # -------------------------------------------------
        # 5. EXACT RANKS OF ALL POSITIVE CANDIDATES
        # -------------------------------------------------

        positive_details = []

        for cid in sorted(relevant_ids):

            candidate = candidate_by_id[cid]

            row = {
                "question_id": qid,
                "doc_name": doc_name,
                "candidate_id": cid,
                "candidate_type": candidate[
                    "candidate_type"
                ],
                "page_number": candidate[
                    "page_number"
                ],
                "bm25_rank": bm25_rank[cid],
                "bge_m3_rank": dense_rank[cid],
                "hybrid_rank": (
                    hybrid_ids.index(cid) + 1
                )
            }

            positive_details.append(row)
            all_positive_rows.append(row)

        result = {
            "question_id": qid,
            "doc_name": doc_name,
            "query": query,
            "candidate_count": len(document_candidates),
            "positive_count": len(relevant_ids),
            "metrics": method_metrics,
            "positive_candidate_ranks": positive_details
        }

        all_question_results.append(result)

        print(
            f"[{index}/{len(questions)}] {qid}: "
            f"{len(document_candidates)} candidates, "
            f"{len(relevant_ids)} positives"
        )

    # -----------------------------------------------------
    # 6. AGGREGATE METRICS
    # -----------------------------------------------------

    metric_averages = {}

    for method in ["BM25", "BGE-M3", "Hybrid"]:

        metric_averages[method] = {}

        metric_names = [
            f"recall@{k}" for k in K_VALUES
        ] + ["mrr"]

        for metric in metric_names:

            values = [
                result["metrics"][method][metric]
                for result in all_question_results
            ]

            metric_averages[method][metric] = float(
                np.mean(values)
            )

    # -----------------------------------------------------
    # 7. SAVE JSON
    # -----------------------------------------------------

    output = {
        "description": (
            "Full-ranking audit using original BM25, "
            "BGE-M3 and Hybrid RRF scoring."
        ),
        "rrf_constant": RRF_K,
        "evaluated_questions": len(all_question_results),
        "candidate_count": len(candidates),
        "positive_label_count": sum(
            len(v)
            for v in positives_by_question.values()
        ),
        "metric_averages": metric_averages,
        "question_results": all_question_results
    }

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False
        )

    # -----------------------------------------------------
    # 8. SAVE POSITIVE RANKS AS CSV
    # -----------------------------------------------------

    fieldnames = [
        "question_id",
        "doc_name",
        "candidate_id",
        "candidate_type",
        "page_number",
        "bm25_rank",
        "bge_m3_rank",
        "hybrid_rank"
    ]

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_positive_rows)

    # -----------------------------------------------------
    # 9. PRINT SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 75)
    print("FULL-RANKING AUDIT COMPLETE")
    print("=" * 75)

    print("\nAVERAGE METRICS")

    for method, metrics in metric_averages.items():

        print(f"\n{method}")

        for metric, value in metrics.items():
            print(
                f"  {metric}: {value:.4f}"
            )

    print("\nEXACT POSITIVE CANDIDATE RANKS")

    for result in all_question_results:

        print(
            f"\n{result['question_id']} "
            f"({result['doc_name']})"
        )

        for item in result[
            "positive_candidate_ranks"
        ]:

            print(
                f"  {item['candidate_id']} | "
                f"{item['candidate_type']} | "
                f"page {item['page_number']} | "
                f"BM25={item['bm25_rank']} | "
                f"BGE={item['bge_m3_rank']} | "
                f"Hybrid={item['hybrid_rank']}"
            )

    print("\nSaved files:")
    print(OUTPUT_JSON)
    print(OUTPUT_CSV)


if __name__ == "__main__":
    main()
