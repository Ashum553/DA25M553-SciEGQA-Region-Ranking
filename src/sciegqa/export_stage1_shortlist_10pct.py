#!/usr/bin/env python3
"""Export Stage-1 top-K text/table shortlists for Stage-2 preparation.

Run from repository root:
  python src/sciegqa/export_stage1_shortlist_10pct.py --split train --max-documents 3
  python src/sciegqa/export_stage1_shortlist_10pct.py --split validation --max-documents 3

This exports the Stage-1 hybrid ranking (BM25 + BGE-M3) for every
non-empty question in each selected document. Labels are attached only
where question_labels.jsonl contains an explicit row. Missing labels
remain missing; uncertain labels are never converted to negatives.
"""
from __future__ import annotations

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
CORPUS = ROOT / "data/processed/full_corpus_line_windows"
BGE_CACHE = ROOT / "data/processed/embeddings/bge_m3"
SAMPLE_MANIFEST = ROOT / "metadata/sampling_10pct/document_selection_manifest.csv"
ALPHA_FILE = ROOT / "data/processed/stage1_10pct_retrieval/selected_alpha.json"
OUT_ROOT = ROOT / "data/processed/stage1_10pct_shortlists"
MODEL = "BAAI/bge-m3"
DIM = 1024
DEFAULT_K = 50
TOKEN = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")


def read_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Bad JSON {path}:{line_no}: {exc}") from exc
    return rows


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokens(text: str):
    return TOKEN.findall(str(text).lower())


def minmax(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite Stage-1 scores")
    lo, hi = float(values.min()), float(values.max())
    if hi - lo <= 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def selected_docs():
    chosen = {"train": [], "validation": []}
    with SAMPLE_MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("sampling_status") == "selected":
                split = row["split"]
                if split in chosen:
                    chosen[split].append(row["doc_name"])
    return {s: sorted(set(v)) for s, v in chosen.items()}


def load_alpha():
    if not ALPHA_FILE.exists():
        raise FileNotFoundError(f"Missing validation alpha file: {ALPHA_FILE}")
    data = json.loads(ALPHA_FILE.read_text(encoding="utf-8"))
    alpha = float(data["selected_alpha"])
    if not 0 <= alpha <= 1:
        raise ValueError(f"Invalid selected alpha: {alpha}")
    return alpha


def load_doc(split, doc):
    folder = CORPUS / split / "documents" / doc
    candidates_all = read_jsonl(folder / "candidates.jsonl")
    questions = read_jsonl(folder / "questions.jsonl")
    label_rows = read_jsonl(folder / "question_labels.jsonl")

    # Same text-bearing candidate definition as Stage-1 evaluation.
    candidates = [
        c for c in candidates_all
        if isinstance(c.get("text"), str) and c["text"].strip()
    ]

    cache_path = BGE_CACHE / split / f"{doc}.npz"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing BGE cache: {cache_path}")

    with np.load(cache_path, allow_pickle=False) as z:
        schema = int(z["schema_version"][0])
        if schema not in (1, 2):
            raise ValueError(f"Unexpected BGE schema {schema} for {doc}")
        if str(z["doc_name"][0]) != doc or str(z["model_name"][0]) != MODEL:
            raise ValueError(f"BGE cache metadata mismatch for {doc}")
        if int(z["embedding_dimension"][0]) != DIM:
            raise ValueError(f"BGE dimension mismatch for {doc}")
        cache_ids = z["candidate_ids"].astype(str)
        cache_hashes = z["candidate_text_sha256"].astype(str)
        cache_vecs = z["candidate_embeddings"].astype(np.float32)
        q_ids = z["question_ids"].astype(str)
        q_hashes = z["question_text_sha256"].astype(str)
        q_vecs = z["question_embeddings"].astype(np.float32)

    if cache_vecs.shape != (len(cache_ids), DIM) or len(cache_ids) != len(cache_hashes):
        raise ValueError(f"Malformed BGE candidate arrays in {doc}")
    if q_vecs.shape != (len(q_ids), DIM) or len(q_ids) != len(q_hashes):
        raise ValueError(f"Malformed BGE question arrays in {doc}")
    if not np.isfinite(cache_vecs).all() or not np.isfinite(q_vecs).all():
        raise ValueError(f"Non-finite BGE cache values in {doc}")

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
        labels.setdefault(str(row["question_id"]), {})[
            str(row["candidate_id"])
        ] = row

    return candidates, questions, labels, np.stack(vectors), qvectors, len(candidates_all)


def process_doc(split, doc, alpha, k):
    candidates, questions, labels, candidate_matrix, qvectors, all_count = load_doc(split, doc)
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
        order = sorted(range(len(ids)), key=lambda i: (-float(fused[i]), ids[i]))
        top = order[:k]
        qlabels = labels.get(qid, {})

        for rank, i in enumerate(top, 1):
            c = candidates[i]
            label_row = qlabels.get(ids[i])
            status = str(label_row.get("label_status", "missing")).lower() if label_row else "missing"
            label = label_row.get("label") if label_row else None
            if status == "positive" and label == 1:
                counts["positive_in_shortlist"] += 1
            elif status == "unlabelled":
                counts["unlabelled_in_shortlist"] += 1
            elif status == "uncertain":
                counts["uncertain_in_shortlist"] += 1
            else:
                counts["missing_label_in_shortlist"] += 1

            out_rows.append({
                "split": split,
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
    parser.add_argument("--split", choices=["train", "validation"], required=True)
    parser.add_argument("--top-k", type=int, default=DEFAULT_K)
    parser.add_argument("--max-documents", type=int, default=0)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")

    alpha = load_alpha()
    docs = selected_docs()[args.split]
    if args.max_documents:
        docs = docs[:args.max_documents]

    out_dir = OUT_ROOT / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "topk_candidates.jsonl.tmp"
    final = out_dir / "topk_candidates.jsonl"

    totals = Counter()
    processed = 0
    with tmp.open("w", encoding="utf-8") as f:
        for index, doc in enumerate(docs, 1):
            rows, counts, q_count, text_count, all_count = process_doc(
                args.split, doc, alpha, args.top_k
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
                f"{text_count} text-bearing candidates, {len(rows)} shortlist rows",
                flush=True
            )

    tmp.replace(final)
    summary = {
        "split": args.split,
        "sample": "10% document-level sample, seed 553",
        "documents_processed": processed,
        "top_k": args.top_k,
        "validation_selected_alpha": alpha,
        "questions_total": totals["questions_total"],
        "questions_with_shortlist": totals["questions_with_shortlist"],
        "empty_questions_skipped": totals["empty_questions_skipped"],
        "text_candidates": totals["text_candidates"],
        "all_candidate_rows": totals["all_candidate_rows"],
        "shortlist_rows": totals["shortlist_rows"],
        "positive_in_shortlist": totals["positive_in_shortlist"],
        "unlabelled_in_shortlist": totals["unlabelled_in_shortlist"],
        "uncertain_in_shortlist": totals["uncertain_in_shortlist"],
        "missing_label_in_shortlist": totals["missing_label_in_shortlist"],
        "label_policy": "positive=1; unlabelled retained as potential negatives only when explicit label row exists; uncertain excluded; missing labels excluded",
        "output": str(final.relative_to(ROOT)),
    }
    (out_dir / "shortlist_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== STAGE-1 SHORTLIST SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
