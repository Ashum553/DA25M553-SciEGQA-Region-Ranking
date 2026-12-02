#!/usr/bin/env python3
"""Generate benchmark Stage-1 BM25/BGE-M3 top-K text shortlists."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]

CORPUS = ROOT / "data/processed/benchmark_corpus"
BGE_CACHE = ROOT / "data/processed/benchmark_embeddings/bge_m3"
ALPHA_FILE = ROOT / "data/processed/stage1_10pct_retrieval/selected_alpha.json"
OUT_ROOT = ROOT / "data/processed/stage1_benchmark_shortlists"

MODEL = "BAAI/bge-m3"
DIM = 1024
DEFAULT_K = 50
TOKEN = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")


def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Bad JSON {path}:{line_no}: {exc}") from exc
    return rows


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokens(text):
    return TOKEN.findall(str(text).lower())


def minmax(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite Stage-1 scores")
    lo, hi = float(values.min()), float(values.max())
    if hi - lo <= 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def load_alpha():
    if not ALPHA_FILE.is_file():
        raise FileNotFoundError(ALPHA_FILE)

    data = json.loads(ALPHA_FILE.read_text(encoding="utf-8"))
    if data.get("selection_split") != "validation":
        raise ValueError("Alpha must come from development validation.")

    alpha = float(data["selected_alpha"])
    if not 0 <= alpha <= 1:
        raise ValueError(f"Invalid alpha: {alpha}")

    if not np.isclose(alpha, 0.30):
        raise ValueError(
            f"Expected the confirmed development alpha 0.30, found {alpha}"
        )

    return alpha


def benchmark_docs():
    document_root = CORPUS / "benchmark" / "documents"
    if not document_root.is_dir():
        raise FileNotFoundError(document_root)

    docs = sorted(p.name for p in document_root.iterdir() if p.is_dir())
    if len(docs) != 80:
        raise RuntimeError(
            f"Expected 80 benchmark document folders, found {len(docs)}"
        )
    return docs


def load_doc(doc):
    folder = CORPUS / "benchmark" / "documents" / doc

    candidates_all = read_jsonl(folder / "candidates.jsonl")
    questions = read_jsonl(folder / "questions.jsonl")
    label_rows = read_jsonl(folder / "question_labels.jsonl")

    candidates = [
        c for c in candidates_all
        if isinstance(c.get("text"), str) and c["text"].strip()
    ]
    if not candidates:
        raise ValueError(f"No text-bearing candidates in {doc}")

    cache_path = BGE_CACHE / "benchmark" / f"{doc}.npz"
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing BGE cache: {cache_path}")

    with np.load(cache_path, allow_pickle=False) as z:
        schema = int(z["schema_version"][0])
        if schema not in (1, 2):
            raise ValueError(f"Unexpected BGE schema {schema}: {doc}")

        if str(z["doc_name"][0]) != doc:
            raise ValueError(f"BGE document mismatch: {doc}")
        if str(z["model_name"][0]) != MODEL:
            raise ValueError(f"BGE model mismatch: {doc}")
        if int(z["embedding_dimension"][0]) != DIM:
            raise ValueError(f"BGE dimension mismatch: {doc}")

        cache_ids = z["candidate_ids"].astype(str)
        cache_hashes = z["candidate_text_sha256"].astype(str)
        cache_vecs = z["candidate_embeddings"].astype(np.float32)

        q_ids = z["question_ids"].astype(str)
        q_hashes = z["question_text_sha256"].astype(str)
        q_vecs = z["question_embeddings"].astype(np.float32)

    if cache_vecs.shape != (len(cache_ids), DIM):
        raise ValueError(f"BGE candidate array shape mismatch: {doc}")
    if len(cache_ids) != len(cache_hashes):
        raise ValueError(f"BGE candidate hash count mismatch: {doc}")
    if q_vecs.shape != (len(q_ids), DIM):
        raise ValueError(f"BGE question array shape mismatch: {doc}")
    if len(q_ids) != len(q_hashes):
        raise ValueError(f"BGE question hash count mismatch: {doc}")
    if not np.isfinite(cache_vecs).all() or not np.isfinite(q_vecs).all():
        raise ValueError(f"Non-finite BGE embeddings: {doc}")

    if len(set(cache_ids.tolist())) != len(cache_ids):
        raise ValueError(f"Duplicate cached candidate IDs: {doc}")
    if len(set(q_ids.tolist())) != len(q_ids):
        raise ValueError(f"Duplicate cached question IDs: {doc}")

    candidate_cache = {
        cid: (cache_hashes[i], cache_vecs[i])
        for i, cid in enumerate(cache_ids)
    }
    question_cache = {
        qid: (q_hashes[i], q_vecs[i])
        for i, qid in enumerate(q_ids)
    }

    vectors = []
    for c in candidates:
        cid = str(c["candidate_id"])
        if cid not in candidate_cache:
            raise ValueError(f"Candidate absent from BGE cache: {doc}/{cid}")

        expected_hash, vector = candidate_cache[cid]
        if expected_hash != sha(c["text"]):
            raise ValueError(f"Candidate text hash mismatch: {doc}/{cid}")
        vectors.append(vector)

    qvectors = {}
    for q in questions:
        qid = str(q["question_id"])
        query = str(q.get("query") or "").strip()
        if not query:
            continue

        if qid not in question_cache:
            raise ValueError(f"Question absent from BGE cache: {doc}/{qid}")

        expected_hash, vector = question_cache[qid]
        if expected_hash != sha(query):
            raise ValueError(f"Question text hash mismatch: {doc}/{qid}")
        qvectors[qid] = vector

    labels = {}
    for row in label_rows:
        qid = str(row["question_id"])
        cid = str(row["candidate_id"])
        if cid in labels.setdefault(qid, {}):
            raise ValueError(f"Duplicate label row: {doc}/{qid}/{cid}")
        labels[qid][cid] = row

    return (
        candidates, questions, labels,
        np.stack(vectors).astype(np.float32),
        qvectors, len(candidates_all)
    )


def process_doc(doc, alpha, k):
    candidates, questions, labels, candidate_matrix, qvectors, all_count = load_doc(doc)

    ids = [str(c["candidate_id"]) for c in candidates]
    bm25 = BM25Okapi([tokens(c["text"]) for c in candidates], k1=1.5, b=0.75)

    out_rows = []
    counts = Counter()

    for q in questions:
        qid = str(q["question_id"])
        query = str(q.get("query") or "").strip()

        if not query or qid not in qvectors:
            counts["empty_questions_skipped"] += 1
            continue

        bm_raw = bm25.get_scores(tokens(query))
        dense_raw = candidate_matrix @ qvectors[qid]

        bm_norm = minmax(bm_raw)
        dense_norm = minmax(dense_raw)
        fused = alpha * bm_norm + (1.0 - alpha) * dense_norm

        order = sorted(
            range(len(ids)),
            key=lambda i: (-float(fused[i]), ids[i])
        )
        top = order[:k]
        qlabels = labels.get(qid, {})

        for rank, i in enumerate(top, 1):
            c = candidates[i]
            label_row = qlabels.get(ids[i])

            status = (
                str(label_row.get("label_status", "missing")).lower()
                if label_row else "missing"
            )
            label = label_row.get("label") if label_row else None

            counts[f"label_{status}"] += 1

            out_rows.append({
                "split": "benchmark",
                "doc_name": doc,
                "question_id": qid,
                "query": query,
                "candidate_id": ids[i],
                "rank_stage1": rank,
                "bm25_raw": float(bm_raw[i]),
                "bge_cosine_raw": float(dense_raw[i]),
                "bm25_norm": float(bm_norm[i]),
                "bge_norm": float(dense_norm[i]),
                "stage1_score": float(fused[i]),
                "candidate_type": c.get("candidate_type"),
                "page_number": c.get("page_number"),
                "bbox": c.get("bbox"),
                "text": c.get("text", ""),
                "label": label,
                "label_status": status,
                "max_iou": label_row.get("max_iou") if label_row else None,
            })

        counts["questions_with_shortlist"] += 1
        counts["shortlist_rows"] += len(top)

    return out_rows, counts, len(questions), len(candidates), all_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["benchmark"], default="benchmark")
    parser.add_argument("--top-k", type=int, default=DEFAULT_K)
    parser.add_argument("--max-documents", type=int, default=0)
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be >= 1")

    alpha = load_alpha()
    docs = benchmark_docs()

    if args.max_documents:
        if args.max_documents < 1:
            parser.error("--max-documents must be positive")
        docs = docs[:args.max_documents]

    out_dir = OUT_ROOT / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)

    tmp = out_dir / "topk_candidates.jsonl.tmp"
    final = out_dir / "topk_candidates.jsonl"

    totals = Counter()
    processed = 0

    with tmp.open("w", encoding="utf-8") as f:
        for index, doc in enumerate(docs, 1):
            rows, counts, q_count, text_count, all_count = process_doc(
                doc, alpha, args.top_k
            )

            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

            totals.update(counts)
            totals["questions_total"] += q_count
            totals["text_candidates"] += text_count
            totals["all_candidate_rows"] += all_count
            processed += 1

            print(
                f"[{index}/{len(docs)}] {doc}: {q_count} questions, "
                f"{text_count} text candidates, {len(rows)} shortlist rows",
                flush=True
            )

    tmp.replace(final)

    summary = {
        "split": "benchmark",
        "sample": "Held-out SciEGQA benchmark; 80 documents",
        "documents_processed": processed,
        "top_k": args.top_k,
        "development_validation_selected_alpha": alpha,
        "fusion": "0.30 * BM25_minmax + 0.70 * BGE_M3_minmax",
        "questions_total": totals["questions_total"],
        "questions_with_shortlist": totals["questions_with_shortlist"],
        "empty_questions_skipped": totals["empty_questions_skipped"],
        "text_candidates": totals["text_candidates"],
        "all_candidate_rows": totals["all_candidate_rows"],
        "shortlist_rows": totals["shortlist_rows"],
        "label_status_rows": {
            key.removeprefix("label_"): value
            for key, value in totals.items()
            if key.startswith("label_")
        },
        "label_policy": (
            "Explicit labels are preserved. Missing, uncertain and "
            "unlabelled candidates are not converted into negatives."
        ),
        "output": str(final.relative_to(ROOT)),
    }

    (out_dir / "shortlist_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== BENCHMARK STAGE-1 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
