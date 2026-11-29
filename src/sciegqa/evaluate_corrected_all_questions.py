import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


BASE = Path("data/processed/pilot")
CORRECTED_PATH = Path("metadata/corrected_relevance_judgments.jsonl")
OUTPUT_JSON = BASE / "corrected_all_questions_evaluation.json"
OUTPUT_CSV = BASE / "corrected_evaluation_by_question.csv"
SUMMARY_CSV = BASE / "corrected_evaluation_summary.csv"

RRF_K = 60
K_VALUES = (1, 5, 10, 20, 50)
MODELS = ("BM25", "BGE-M3", "Hybrid RRF")


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize(text):
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def cache_key(identifier, text):
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"{identifier}:{digest}"


def calculate_metrics(relevant_ranks, relevant_count):
    metrics = {}

    for k in K_VALUES:
        hits = sum(rank <= k for rank in relevant_ranks)

        metrics[f"recall@{k}"] = (
            hits / relevant_count if relevant_count else 0.0
        )

        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in relevant_ranks
            if rank <= k
        )

        ideal_count = min(relevant_count, k)
        idcg = sum(
            1.0 / math.log2(i + 2)
            for i in range(ideal_count)
        )

        metrics[f"ndcg@{k}"] = (
            dcg / idcg if idcg else 0.0
        )

    metrics["mrr"] = (
        1.0 / min(relevant_ranks)
        if relevant_ranks else 0.0
    )

    return metrics


def macro_average(question_results, section, model):
    metric_names = [
        f"recall@{k}" for k in K_VALUES
    ] + [
        f"ndcg@{k}" for k in K_VALUES
    ] + ["mrr"]

    output = {}

    for metric in metric_names:
        values = [
            result[section][model][metric]
            for result in question_results
        ]
        output[metric] = (
            sum(values) / len(values) if values else 0.0
        )

    return output


def rank_candidates(doc_candidates, query, query_id,
                    candidate_cache, candidate_embeddings,
                    question_cache, question_embeddings):

    if not doc_candidates:
        raise ValueError(f"No candidates for question {query_id}")

    # BM25 ranking
    tokenized = [
        tokenize(c.get("text", ""))
        for c in doc_candidates
    ]

    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(tokenize(query))

    bm25_order = sorted(
        range(len(doc_candidates)),
        key=lambda i: (
            -float(bm25_scores[i]),
            doc_candidates[i]["candidate_id"]
        )
    )

    bm25_ranks = {
        doc_candidates[i]["candidate_id"]: rank
        for rank, i in enumerate(bm25_order, start=1)
    }

    # BGE-M3 ranking using the existing embedding cache
    query_key = cache_key(query_id, query)

    if query_key not in question_cache:
        raise ValueError(
            f"Missing question embedding for {query_id}"
        )

    query_vector = question_embeddings[
        question_cache[query_key]
    ]

    dense_scores = {}

    for candidate in doc_candidates:
        cid = candidate["candidate_id"]
        raw_text = candidate.get("text", "")
        key = cache_key(cid, raw_text)

        if not raw_text.strip():
            dense_scores[cid] = 0.0
        elif key not in candidate_cache:
            raise ValueError(
                f"Missing BGE embedding for candidate {cid}"
            )
        else:
            vector = candidate_embeddings[
                candidate_cache[key]
            ]
            dense_scores[cid] = float(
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

    # Hybrid Reciprocal Rank Fusion
    hybrid_scores = {}

    for candidate in doc_candidates:
        cid = candidate["candidate_id"]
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

    return {
        "BM25": bm25_ranks,
        "BGE-M3": dense_ranks,
        "Hybrid RRF": hybrid_ranks
    }


def main():
    candidates = read_jsonl(BASE / "candidates.jsonl")
    questions = read_jsonl(BASE / "questions.jsonl")
    labels = read_jsonl(BASE / "question_labels.jsonl")
    corrected = read_jsonl(CORRECTED_PATH)

    if not corrected:
        raise ValueError("No corrected judgments found.")

    # Validate uniqueness of corrected judgments.
    corrected_keys = [
        (r["question_id"], r["candidate_id"])
        for r in corrected
    ]

    if len(corrected_keys) != len(set(corrected_keys)):
        raise ValueError("Duplicate corrected judgments detected.")

    questions_by_id = {
        q["question_id"]: q for q in questions
    }

    candidates_by_doc = defaultdict(list)

    for candidate in candidates:
        candidates_by_doc[candidate["doc_name"]].append(candidate)

    corrected_by_question = defaultdict(list)

    for record in corrected:
        corrected_by_question[record["question_id"]].append(record)

    original_by_question = defaultdict(list)

    for record in labels:
        if record["label_status"] == "positive":
            original_by_question[record["question_id"]].append(
                record["candidate_id"]
            )

    # Load and validate the existing embedding cache.
    with np.load(BASE / "bge_m3_embeddings.npz") as cache:
        candidate_keys = cache["candidate_keys"].tolist()
        candidate_embeddings = cache["candidate_embeddings"].copy()

        question_keys = cache["question_keys"].tolist()
        question_embeddings = cache["question_embeddings"].copy()

    candidate_cache = {
        key: i for i, key in enumerate(candidate_keys)
    }

    question_cache = {
        key: i for i, key in enumerate(question_keys)
    }

    question_results = []
    csv_rows = []

    question_ids = sorted(corrected_by_question)

    for qid in question_ids:
        if qid not in questions_by_id:
            raise ValueError(f"Unknown question ID: {qid}")

        question = questions_by_id[qid]
        doc_name = question["doc_name"]
        query = question["query"]

        doc_candidates = candidates_by_doc[doc_name]

        candidate_ids = {
            c["candidate_id"] for c in doc_candidates
        }

        judged_records = corrected_by_question[qid]

        judged_ids = [
            r["candidate_id"] for r in judged_records
        ]

        missing = set(judged_ids) - candidate_ids

        if missing:
            raise ValueError(
                f"Judged candidates missing from document {doc_name}: "
                f"{sorted(missing)}"
            )

        relevant_ids = {
            r["candidate_id"]
            for r in judged_records
            if int(r["corrected_relevance"]) == 1
        }

        judged_set = set(judged_ids)

        # Full-document rankings for all three methods.
        rankings = rank_candidates(
            doc_candidates,
            query,
            qid,
            candidate_cache,
            candidate_embeddings,
            question_cache,
            question_embeddings
        )

        # Original positive labels.
        original_ids = set(original_by_question.get(qid, []))

        if not original_ids.issubset(candidate_ids):
            raise ValueError(
                f"Original positive candidate missing for {qid}"
            )

        original_metrics = {}
        corrected_pool_metrics = {}
        full_relevant_ranks = {}

        for model in MODELS:
            rank_map = rankings[model]

            # Original evaluation: full document ranking.
            original_ranks = sorted(
                rank_map[cid] for cid in original_ids
            )

            original_metrics[model] = calculate_metrics(
                original_ranks,
                len(original_ids)
            )

            # Corrected evaluation: only manually judged candidates.
            judged_order = sorted(
                judged_set,
                key=lambda cid: rank_map[cid]
            )

            judged_pool_ranks = {
                cid: rank
                for rank, cid in enumerate(judged_order, start=1)
            }

            corrected_relevant_pool_ranks = sorted(
                judged_pool_ranks[cid]
                for cid in relevant_ids
            )

            corrected_pool_metrics[model] = calculate_metrics(
                corrected_relevant_pool_ranks,
                len(relevant_ids)
            )

            # Preserve the actual full-document ranks of verified positives.
            full_relevant_ranks[model] = {
                cid: rank_map[cid]
                for cid in sorted(relevant_ids)
            }

            row = {
                "question_id": qid,
                "doc_name": doc_name,
                "model": model,
                "document_candidate_count": len(doc_candidates),
                "manually_judged_count": len(judged_set),
                "corrected_relevant_count": len(relevant_ids),
                "original_positive_count": len(original_ids),
                "corrected_relevant_full_document_ranks": ";".join(
                    str(rank_map[cid])
                    for cid in sorted(relevant_ids)
                ),
            }

            for metric, value in original_metrics[model].items():
                row[f"original_{metric}"] = value

            for metric, value in corrected_pool_metrics[model].items():
                row[f"corrected_judged_pool_{metric}"] = value

            csv_rows.append(row)

        question_results.append({
            "question_id": qid,
            "doc_name": doc_name,
            "query": query,
            "document_candidate_count": len(doc_candidates),
            "manually_judged_count": len(judged_set),
            "corrected_relevant_count": len(relevant_ids),
            "corrected_irrelevant_count": (
                len(judged_set) - len(relevant_ids)
            ),
            "original_positive_count": len(original_ids),
            "corrected_relevant_candidate_ids": sorted(relevant_ids),
            "corrected_relevant_full_document_ranks": full_relevant_ranks,
            "original_full_document_metrics": original_metrics,
            "corrected_manually_judged_pool_metrics": (
                corrected_pool_metrics
            )
        })

        print(
            f"Processed {qid}: "
            f"{len(doc_candidates)} document candidates, "
            f"{len(judged_set)} judged, "
            f"{len(relevant_ids)} corrected relevant"
        )

    # Macro-average results across the five reviewed questions.
    summary = {}

    for model in MODELS:
        summary[model] = {
            "original_full_document_metrics": macro_average(
                question_results,
                "original_full_document_metrics",
                model
            ),
            "corrected_manually_judged_pool_metrics": macro_average(
                question_results,
                "corrected_manually_judged_pool_metrics",
                model
            )
        }

    report = {
        "experiment": "SciEGQA consolidated manual correction evaluation",
        "scope": "five manually reviewed questions; partial corrected evaluation",
        "question_count": len(question_results),
        "corrected_judgment_count": len(corrected),
        "original_label_count": len(labels),
        "rrf_constant": RRF_K,
        "evaluation_policy": {
            "original": (
                "Original positive labels evaluated against the full "
                "document candidate ranking."
            ),
            "corrected": (
                "Corrected metrics calculated only within the manually "
                "judged candidate pool. Unreviewed candidates are excluded."
            ),
            "full_document_ranks": (
                "Full-document ranking positions of manually verified "
                "relevant candidates are reported separately."
            ),
            "preservation": (
                "Original labels, baseline results and embedding cache "
                "are not modified."
            )
        },
        "question_results": question_results,
        "macro_average_summary": summary
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if csv_rows:
        with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(csv_rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(csv_rows)

    summary_rows = []

    for model in MODELS:
        for evaluation_type, metrics in summary[model].items():
            row = {
                "model": model,
                "evaluation_type": evaluation_type,
                "question_count": len(question_results)
            }
            row.update(metrics)
            summary_rows.append(row)

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(summary_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n===== CONSOLIDATED EVALUATION COMPLETE =====")
    print("Questions:", len(question_results))
    print("Corrected judgments:", len(corrected))
    print("Original labels:", len(labels))

    print("\nMacro-average corrected judged-pool metrics:")
    for model in MODELS:
        print(
            model,
            json.dumps(
                summary[model]["corrected_manually_judged_pool_metrics"],
                indent=2
            )
        )

    print("\nSaved files:")
    print(OUTPUT_JSON)
    print(OUTPUT_CSV)
    print(SUMMARY_CSV)

    print("\nOriginal labels and baseline result files were not modified.")


if __name__ == "__main__":
    main()
