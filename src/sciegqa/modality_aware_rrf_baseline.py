
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


# ============================================================
# CONFIGURATION
# ============================================================

BASE = Path("data/processed/pilot")
METADATA = Path("metadata")
RRF_K = 60
K_VALUES = (1, 5, 10, 20, 50)

OUTPUT_JSON = BASE / "modality_aware_rrf_results.json"
OUTPUT_CSV = BASE / "modality_aware_rrf_question_results.csv"
OUTPUT_RANKS = BASE / "modality_aware_rrf_candidate_ranks.csv"


# ============================================================
# HELPERS
# ============================================================

def load_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize(text):
    return re.findall(r"\b[a-z0-9]+\b", (text or "").lower())


def cache_key(identifier, text):
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"{identifier}:{digest}"


def load_bge_cache():
    path = BASE / "bge_m3_embeddings.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing BGE-M3 cache: {path}")

    with np.load(path) as data:
        candidate_keys = data["candidate_keys"].tolist()
        candidate_embeddings = data["candidate_embeddings"]
        question_keys = data["question_keys"].tolist()
        question_embeddings = data["question_embeddings"]

    if len(candidate_keys) != len(candidate_embeddings):
        raise ValueError("Candidate embedding cache length mismatch.")
    if len(question_keys) != len(question_embeddings):
        raise ValueError("Question embedding cache length mismatch.")

    candidate_cache = dict(zip(candidate_keys, candidate_embeddings))
    question_cache = dict(zip(question_keys, question_embeddings))
    return candidate_cache, question_cache


def calculate_metrics(ranked_ids, relevant_ids):
    relevant_ids = set(relevant_ids)
    if not relevant_ids:
        return None

    ranks = [
        rank for rank, cid in enumerate(ranked_ids, 1)
        if cid in relevant_ids
    ]
    metrics = {}

    for k in K_VALUES:
        found = sum(rank <= k for rank in ranks)
        metrics[f"recall@{k}"] = found / len(relevant_ids)
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in ranks if rank <= k
        )
        ideal_count = min(len(relevant_ids), k)
        idcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in range(1, ideal_count + 1)
        )
        metrics[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0

    metrics["mrr"] = 1.0 / ranks[0] if ranks else 0.0
    return metrics


def macro_average(question_results, section):
    rows = [q[section] for q in question_results if q.get(section) is not None]
    if not rows:
        return None
    keys = rows[0].keys()
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in keys
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():
    print("Loading corpus...")
    candidates = load_jsonl(BASE / "candidates.jsonl")
    questions = load_jsonl(BASE / "questions.jsonl")
    labels = load_jsonl(BASE / "question_labels.jsonl")
    corrected = load_jsonl(METADATA / "corrected_relevance_judgments.jsonl")

    candidate_by_id = {c["candidate_id"]: c for c in candidates}
    question_by_id = {q["question_id"]: q for q in questions}
    if len(candidate_by_id) != len(candidates):
        raise ValueError("Duplicate candidate IDs detected.")
    if len(question_by_id) != len(questions):
        raise ValueError("Duplicate question IDs detected.")

    candidates_by_doc = defaultdict(list)
    for candidate in candidates:
        candidates_by_doc[candidate["doc_name"]].append(candidate)

    # Original SciEGQA positive labels (kept unchanged).
    original_positive = defaultdict(set)
    for label in labels:
        if label.get("label_status") != "positive":
            continue
        qid, cid = label["question_id"], label["candidate_id"]
        if qid not in question_by_id:
            raise ValueError(f"Unknown question in original labels: {qid}")
        if cid not in candidate_by_id:
            raise ValueError(f"Unknown candidate in original labels: {cid}")
        original_positive[qid].add(cid)

    # Separate manually corrected judgments (never overwrite original labels).
    corrected_by_question = defaultdict(dict)
    for item in corrected:
        qid, cid = item["question_id"], item["candidate_id"]
        if qid not in question_by_id:
            raise ValueError(f"Unknown corrected question: {qid}")
        if cid not in candidate_by_id:
            raise ValueError(f"Unknown corrected candidate: {cid}")
        if cid in corrected_by_question[qid]:
            raise ValueError(f"Duplicate corrected judgment: {qid}, {cid}")

        relevance = int(item["corrected_relevance"])
        if relevance not in (0, 1):
            raise ValueError(f"Invalid corrected relevance: {relevance}")
        if candidate_by_id[cid]["doc_name"] != question_by_id[qid]["doc_name"]:
            raise ValueError(f"Question/candidate document mismatch: {qid}, {cid}")
        corrected_by_question[qid][cid] = relevance

    # Load and validate BGE-M3 cache.
    print("Loading BGE-M3 embedding cache...")
    candidate_cache, question_cache = load_bge_cache()

    for candidate in candidates:
        raw_text = candidate.get("text", "") or ""
        if raw_text.strip():
            key = cache_key(candidate["candidate_id"], raw_text)
            if key not in candidate_cache:
                raise KeyError(f"Missing BGE candidate embedding: {candidate['candidate_id']}")

    for question in questions:
        key = cache_key(question["question_id"], question["query"])
        if key not in question_cache:
            raise KeyError(f"Missing BGE question embedding: {question['question_id']}")

    # Load CLIP's image-only rankings.
    clip_path = BASE / "clip_image_rankings.json"
    if not clip_path.exists():
        raise FileNotFoundError(f"Missing CLIP rankings: {clip_path}")
    clip_report = json.loads(clip_path.read_text(encoding="utf-8"))

    clip_question_ids = set()
    clip_ranks = {}
    for question_result in clip_report["question_results"]:
        qid = question_result["question_id"]
        if qid not in question_by_id:
            raise ValueError(f"Unknown question in CLIP results: {qid}")
        clip_question_ids.add(qid)
        seen_images = set()

        for item in question_result["ranked_images"]:
            cid = item["candidate_id"]
            if cid not in candidate_by_id:
                raise ValueError(f"Unknown CLIP candidate: {cid}")
            if candidate_by_id[cid]["candidate_type"] != "image":
                raise ValueError(f"CLIP candidate is not an image: {cid}")
            if candidate_by_id[cid]["doc_name"] != question_by_id[qid]["doc_name"]:
                raise ValueError(f"CLIP document mismatch: {qid}, {cid}")
            if cid in seen_images:
                raise ValueError(f"Duplicate CLIP candidate: {qid}, {cid}")
            seen_images.add(cid)
            key = (qid, cid)
            if key in clip_ranks:
                raise ValueError(f"Duplicate CLIP rank: {key}")
            clip_ranks[key] = int(item["rank"])

    # Compute complete modality-aware rankings.
    print("Computing modality-aware rankings...")
    question_results = []
    candidate_rank_rows = []

    for q_index, question in enumerate(questions, 1):
        qid = question["question_id"]
        doc_name = question["doc_name"]
        query = question["query"]
        doc_candidates = candidates_by_doc[doc_name]
        query_vector = question_cache[cache_key(qid, query)]

        # Text pool includes text, paragraph, text_window and table candidates.
        text_candidates = [
            c for c in doc_candidates if c["candidate_type"] != "image"
        ]
        image_candidates = [
            c for c in doc_candidates if c["candidate_type"] == "image"
        ]
        if not text_candidates:
            raise ValueError(f"No text candidates available for question {qid}.")

        # BM25 ranks text candidates only.
        tokenized_corpus = [tokenize(c.get("text", "")) for c in text_candidates]
        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = bm25.get_scores(tokenize(query))
        bm25_order = sorted(
            range(len(text_candidates)),
            key=lambda i: (-float(bm25_scores[i]), text_candidates[i]["candidate_id"])
        )
        bm25_ranks = {
            text_candidates[index]["candidate_id"]: rank
            for rank, index in enumerate(bm25_order, 1)
        }

        # BGE-M3 ranks text candidates only.
        dense_scores = {}
        for candidate in text_candidates:
            cid = candidate["candidate_id"]
            raw_text = candidate.get("text", "") or ""
            if not raw_text.strip():
                dense_scores[cid] = 0.0
            else:
                key = cache_key(cid, raw_text)
                dense_scores[cid] = float(np.dot(query_vector, candidate_cache[key]))

        bge_order = sorted(
            text_candidates,
            key=lambda c: (-dense_scores[c["candidate_id"]], c["candidate_id"])
        )
        bge_ranks = {
            candidate["candidate_id"]: rank
            for rank, candidate in enumerate(bge_order, 1)
        }

        # CLIP ranks images only. Validate complete image coverage when available.
        clip_ranks_for_question = {
            cid: rank for (ranked_qid, cid), rank in clip_ranks.items()
            if ranked_qid == qid
        }
        if qid in clip_question_ids:
            expected_image_ids = {c["candidate_id"] for c in image_candidates}
            supplied_image_ids = set(clip_ranks_for_question)
            if expected_image_ids != supplied_image_ids:
                missing = sorted(expected_image_ids - supplied_image_ids)
                unexpected = sorted(supplied_image_ids - expected_image_ids)
                raise ValueError(
                    f"CLIP/image candidate mismatch for {qid}. "
                    f"Missing CLIP ranks: {missing}; unexpected CLIP images: {unexpected}"
                )

        # Modality-aware RRF scores.
        # Text: mean of BM25 and BGE-M3 reciprocal-rank scores.
        # Image: CLIP reciprocal-rank score only.
        fused_scores = {}
        for candidate in text_candidates:
            cid = candidate["candidate_id"]
            fused_scores[cid] = 0.5 * (
                1.0 / (RRF_K + bm25_ranks[cid])
                + 1.0 / (RRF_K + bge_ranks[cid])
            )

        for candidate in image_candidates:
            cid = candidate["candidate_id"]
            clip_rank = clip_ranks_for_question.get(cid)
            if qid in clip_question_ids:
                if clip_rank is None:
                    raise ValueError(f"Missing CLIP ranking for image candidate: {qid}, {cid}")
                fused_scores[cid] = 1.0 / (RRF_K + clip_rank)
            else:
                # No CLIP result: keep image candidates in the full list,
                # but place them after text candidates rather than inventing a score.
                fused_scores[cid] = 0.0

        fused_order = sorted(
            doc_candidates,
            key=lambda c: (-fused_scores[c["candidate_id"]], c["candidate_id"])
        )
        fused_ids = [c["candidate_id"] for c in fused_order]
        fused_ranks = {cid: rank for rank, cid in enumerate(fused_ids, 1)}

        # Original benchmark labels.
        original_ids = original_positive.get(qid, set())
        original_metrics = calculate_metrics(fused_ids, original_ids)

        # Manually corrected judged pool, evaluated separately.
        judged = corrected_by_question.get(qid, {})
        judged_ids = set(judged)
        corrected_relevant_ids = {
            cid for cid, relevance in judged.items() if relevance == 1
        }
        judged_ranking = [cid for cid in fused_ids if cid in judged_ids]
        corrected_pool_metrics = calculate_metrics(judged_ranking, corrected_relevant_ids)
        verified_full_ranks = {
            cid: fused_ranks[cid] for cid in sorted(corrected_relevant_ids)
        }

        # Top 10 preview.
        top_10 = []
        for rank, candidate in enumerate(fused_order[:10], 1):
            cid = candidate["candidate_id"]
            top_10.append({
                "rank": rank,
                "candidate_id": cid,
                "candidate_type": candidate["candidate_type"],
                "page_number": candidate["page_number"],
                "score": fused_scores[cid],
                "bm25_rank": bm25_ranks.get(cid),
                "bge_rank": bge_ranks.get(cid),
                "clip_rank": clip_ranks_for_question.get(cid),
            })

        question_results.append({
            "question_id": qid,
            "doc_name": doc_name,
            "query": query,
            "candidate_count": len(doc_candidates),
            "text_candidate_count": len(text_candidates),
            "image_candidate_count": len(image_candidates),
            "clip_available": qid in clip_question_ids,
            "original_positive_count": len(original_ids),
            "corrected_judged_count": len(judged_ids),
            "corrected_relevant_count": len(corrected_relevant_ids),
            "original_metrics": original_metrics,
            "corrected_manually_judged_pool_metrics": corrected_pool_metrics,
            "corrected_relevant_full_document_ranks": verified_full_ranks,
            "top_10": top_10,
        })

        # Full rank table. Rank columns are null when a modality does not apply.
        for candidate in doc_candidates:
            cid = candidate["candidate_id"]
            candidate_rank_rows.append({
                "question_id": qid,
                "candidate_id": cid,
                "candidate_type": candidate["candidate_type"],
                "page_number": candidate["page_number"],
                "bm25_rank": bm25_ranks.get(cid),
                "bge_rank": bge_ranks.get(cid),
                "clip_rank": clip_ranks_for_question.get(cid),
                "modality_aware_rrf_rank": fused_ranks[cid],
                "modality_aware_rrf_score": fused_scores[cid],
            })

        print(
            f"[{q_index}/{len(questions)}] {qid}: "
            f"{len(doc_candidates)} candidates "
            f"({len(text_candidates)} text, {len(image_candidates)} image), "
            f"{len(judged_ids)} manually judged, "
            f"{len(corrected_relevant_ids)} corrected relevant"
        )

    # Macro averages across questions with applicable relevance judgments.
    original_macro = macro_average(question_results, "original_metrics")
    corrected_macro = macro_average(
        question_results, "corrected_manually_judged_pool_metrics"
    )

    report = {
        "method": "Modality-aware RRF: BM25+BGE-M3 for text; CLIP for images",
        "model": clip_report.get("model"),
        "rrf_constant": RRF_K,
        "candidate_count": len(candidates),
        "evaluated_questions": len(question_results),
        "corrected_judgment_count": len(corrected),
        "description": (
            "BM25 and BGE-M3 rank text, paragraph, text-window and table "
            "candidates within the text pool. CLIP ranks image candidates "
            "within the image pool. Text receives the mean of its two RRF "
            "scores; images receive the CLIP RRF score. The two pools are "
            "merged by score. If CLIP is unavailable for a question, image "
            "candidates receive score 0 and follow text candidates. This is "
            "a rank-based experimental fusion, not a learned or probability- "
            "calibrated cross-modal score. Original labels and corrected "
            "judgments are evaluated separately."
        ),
        "text_fusion": "mean of BM25 and BGE-M3 reciprocal-rank scores",
        "image_fusion": "CLIP reciprocal-rank score only",
        "no_clip_fallback": "image candidates placed after text candidates",
        "original_metric_macro_averages": {"modality_aware_rrf": original_macro},
        "corrected_judged_pool_macro_averages": {"modality_aware_rrf": corrected_macro},
        "question_results": question_results,
    }

    # Save outputs without overwriting the original multimodal experiment.
    OUTPUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "question_id", "doc_name", "query", "candidate_count",
            "text_candidate_count", "image_candidate_count", "clip_available",
            "original_positive_count", "corrected_judged_count",
            "corrected_relevant_count", "corrected_relevant_full_document_ranks",
        ])
        for q in question_results:
            writer.writerow([
                q["question_id"], q["doc_name"], q["query"],
                q["candidate_count"], q["text_candidate_count"],
                q["image_candidate_count"], q["clip_available"],
                q["original_positive_count"], q["corrected_judged_count"],
                q["corrected_relevant_count"],
                json.dumps(q["corrected_relevant_full_document_ranks"]),
            ])

    with OUTPUT_RANKS.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(candidate_rank_rows[0].keys()) if candidate_rank_rows else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(candidate_rank_rows)

    print("\n===== MODALITY-AWARE RRF COMPLETE =====")
    print("Questions:", len(question_results))
    print("Candidates:", len(candidates))
    print("Corrected judgments:", len(corrected))
    print("\nOriginal-label macro averages:")
    print(json.dumps(report["original_metric_macro_averages"], indent=2))
    print("\nCorrected judged-pool macro averages:")
    print(json.dumps(report["corrected_judged_pool_macro_averages"], indent=2))
    print("\nSaved files:")
    print(OUTPUT_JSON)
    print(OUTPUT_CSV)
    print(OUTPUT_RANKS)


if __name__ == "__main__":
    main()
