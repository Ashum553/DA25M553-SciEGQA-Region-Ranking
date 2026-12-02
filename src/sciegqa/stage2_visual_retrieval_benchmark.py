#!/usr/bin/env python3
"""Retrieve top-K visual candidates per question using cached CLIP embeddings.

Uses existing per-document CLIP caches. Does not load or run the CLIP model.
Ranks image and table candidates within each document by cosine similarity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CORPUS_ROOT = ROOT / "data/processed/benchmark_corpus"
VISUAL_ROOT = ROOT / "data/processed/visual_benchmark"
CACHE_ROOT = ROOT / "data/processed/stage2_clip_cache_benchmark"
OUTPUT_ROOT = ROOT / "data/processed/stage2_visual_retrieval_benchmark"
MODEL_NAME = "openai/clip-vit-base-patch32"
EMBED_DIM = 512


def read_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON {path}:{line_no}") from exc
    return rows


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_visual_manifest(split: str):
    path = VISUAL_ROOT / split / "visual_candidates.jsonl"
    rows = read_jsonl(path)
    by_doc = defaultdict(dict)
    for row in rows:
        # The split is established by the manifest directory; older
        # crop manifests may not contain a per-row split field.
        row_split = row.get("split")
        if row_split and row_split != split:
            raise ValueError(f"Split mismatch in visual manifest: {row.get('candidate_id')}")
        if row.get("candidate_type") not in {"image", "table"}:
            raise ValueError(f"Unexpected visual type: {row.get('candidate_type')}")
        doc = str(row["doc_name"])
        cid = str(row["candidate_id"])
        if cid in by_doc[doc]:
            raise ValueError(f"Duplicate visual candidate: {doc}/{cid}")
        by_doc[doc][cid] = row
    return by_doc


def load_visual_labels(split: str):
    path = VISUAL_ROOT / split / "visual_question_labels.jsonl"
    labels = defaultdict(dict)
    if not path.exists():
        raise FileNotFoundError(path)
    for row in read_jsonl(path):
        # Corpus label rows are stored per-document before aggregation and
        # identify the association by question_id + candidate_id.
        key = str(row["question_id"])
        cid = str(row["candidate_id"])
        if cid in labels[key]:
            raise ValueError(f"Duplicate visual label row: {key}/{cid}")
        labels[key][cid] = row
    return labels


def load_questions(split: str, doc_name: str):
    path = CORPUS_ROOT / split / "documents" / doc_name / "questions.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    questions = {}
    for row in read_jsonl(path):
        qid = str(row["question_id"])
        query = str(row.get("query") or "").strip()
        if query:
            if qid in questions:
                raise ValueError(f"Duplicate question ID: {doc_name}/{qid}")
            questions[qid] = query
    return questions


def load_clip_cache(path: Path):
    with np.load(path, allow_pickle=False) as z:
        model_name = str(z["model_name"].item())
        dim = int(z["embedding_dim"].item())
        if model_name != MODEL_NAME:
            raise ValueError(f"Unexpected CLIP model in {path.name}: {model_name}")
        if dim != EMBED_DIM:
            raise ValueError(f"Unexpected CLIP dimension in {path.name}: {dim}")

        candidate_ids = z["image_candidate_ids"].astype(str)
        image_vectors = z["image_embeddings"].astype(np.float32)
        question_ids = z["question_ids"].astype(str)
        question_hashes = z["question_sha256"].astype(str)
        question_vectors = z["question_embeddings"].astype(np.float32)

    if image_vectors.shape != (len(candidate_ids), EMBED_DIM):
        raise ValueError(f"Image embedding shape mismatch: {path.name}")
    if question_vectors.shape != (len(question_ids), EMBED_DIM):
        raise ValueError(f"Question embedding shape mismatch: {path.name}")
    if len(set(candidate_ids.tolist())) != len(candidate_ids):
        raise ValueError(f"Duplicate image candidate IDs: {path.name}")
    if len(set(question_ids.tolist())) != len(question_ids):
        raise ValueError(f"Duplicate question IDs: {path.name}")
    if not np.isfinite(image_vectors).all() or not np.isfinite(question_vectors).all():
        raise ValueError(f"Non-finite embeddings: {path.name}")

    return candidate_ids, image_vectors, question_ids, question_hashes, question_vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["benchmark"], required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-documents", type=int, default=0,
                        help="Optional pilot limit; 0 processes all cache documents.")
    parser.add_argument("--document", type=str, default=None,
                        help="Process one specific benchmark document.")
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be >= 1")

    split = args.split
    manifest_by_doc = load_visual_manifest(split)
    labels = load_visual_labels(split)
    cache_paths = sorted((CACHE_ROOT / split).glob("*.npz"))
    if not cache_paths:
        raise RuntimeError(f"No CLIP cache files found for {split}")
    if args.document:
        cache_paths = [
            path for path in cache_paths
            if path.stem == args.document
        ]
        if not cache_paths:
            raise RuntimeError(
                f"No CLIP cache found for benchmark document: {args.document}"
            )
        if args.document not in manifest_by_doc:
            raise RuntimeError(
                f"No eligible visual candidates for benchmark document: {args.document}"
            )

    if args.max_documents:
        if args.max_documents < 1:
            parser.error("--max-documents must be positive")
        cache_paths = cache_paths[:args.max_documents]

    output_dir = OUTPUT_ROOT / split
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_path = output_dir / "topk_visual_candidates.jsonl.tmp"
    output_path = output_dir / "topk_visual_candidates.jsonl"

    totals = Counter()
    type_totals = Counter()
    processed_docs = 0

    with temp_path.open("w", encoding="utf-8") as out:
        for index, cache_path in enumerate(cache_paths, 1):
            doc_name = cache_path.stem
            visual = manifest_by_doc.get(doc_name, {})
            if not visual:
                print(f"[SKIP] {doc_name}: no eligible visual candidates")
                continue

            questions = load_questions(split, doc_name)
            cids, image_vectors, qids, qhashes, question_vectors = load_clip_cache(cache_path)

            # CLIP cache intentionally contains text crops as well as
            # figures/tables. Select only IDs present in the visual manifest.
            cache_index = {
                str(cid): i for i, cid in enumerate(cids)
            }
            missing_cache = set(visual) - set(cache_index)
            if missing_cache:
                raise ValueError(
                    f"Visual candidates missing from CLIP cache for {doc_name}: "
                    f"{len(missing_cache)}"
                )

            visual_ids = sorted(visual)
            visual_indices = [cache_index[cid] for cid in visual_ids]
            candidate_rows = [visual[cid] for cid in visual_ids]
            image_vectors = image_vectors[visual_indices]
            qid_to_vector = {}
            for qid, stored_hash, vector in zip(qids, qhashes, question_vectors):
                qid = str(qid)
                if qid not in questions:
                    raise ValueError(f"Question absent from corpus: {doc_name}/{qid}")
                if sha256_text(questions[qid]) != str(stored_hash):
                    raise ValueError(f"Question text hash mismatch: {doc_name}/{qid}")
                qid_to_vector[qid] = vector

            for qid, query in questions.items():
                if qid not in qid_to_vector:
                    # Empty questions are intentionally absent from CLIP cache;
                    # non-empty questions must have a cached embedding.
                    raise ValueError(f"Non-empty question absent from CLIP cache: {doc_name}/{qid}")

                qvec = qid_to_vector[qid]
                scores = image_vectors @ qvec
                if not np.isfinite(scores).all():
                    raise ValueError(f"Non-finite visual scores: {doc_name}/{qid}")

                order = sorted(
                    range(len(candidate_rows)),
                    key=lambda i: (-float(scores[i]), str(candidate_rows[i]["candidate_id"]))
                )[:args.top_k]

                qlabels = labels.get(qid, {})
                for rank, i in enumerate(order, 1):
                    candidate = candidate_rows[i]
                    cid = str(candidate["candidate_id"])
                    label_row = qlabels.get(cid)
                    status = (
                        str(label_row.get("label_status", "missing")).lower()
                        if label_row else "missing"
                    )
                    label = label_row.get("label") if label_row else None

                    record = {
                        "split": split,
                        "doc_name": doc_name,
                        "question_id": qid,
                        "query": query,
                        "candidate_id": cid,
                        "candidate_type": candidate["candidate_type"],
                        "page_number": candidate.get("page_number"),
                        "bbox": candidate.get("bbox"),
                        "crop_path": candidate.get("crop_path"),
                        "rank_visual": rank,
                        "clip_similarity": float(scores[i]),
                        "label": label,
                        "label_status": status,
                        "max_iou": label_row.get("max_iou") if label_row else None,
                    }
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    totals["shortlist_rows"] += 1
                    totals[f"label_{status}"] += 1
                    type_totals[str(candidate["candidate_type"])] += 1

                totals["questions_ranked"] += 1

            totals["visual_candidates"] += len(candidate_rows)
            totals["questions_with_clip_cache"] += len(qid_to_vector)
            processed_docs += 1
            print(
                f"[{index}/{len(cache_paths)}] {doc_name}: "
                f"{len(candidate_rows)} visual candidates, "
                f"{len(qid_to_vector)} questions",
                flush=True,
            )

    temp_path.replace(output_path)

    summary = {
        "split": split,
        "sample": "Held-out SciEGQA benchmark; 80 documents",
        "model": MODEL_NAME,
        "embedding_dimension": EMBED_DIM,
        "top_k_visual": args.top_k,
        "documents_processed": processed_docs,
        "visual_candidates": totals["visual_candidates"],
        "questions_ranked": totals["questions_ranked"],
        "questions_with_clip_cache": totals["questions_with_clip_cache"],
        "shortlist_rows": totals["shortlist_rows"],
        "candidate_type_rows": dict(type_totals),
        "label_status_rows": {
            key.removeprefix("label_"): value
            for key, value in totals.items()
            if key.startswith("label_")
        },
        "label_policy": (
            "Labels are copied only from explicit visual_question_labels rows; "
            "uncertain and missing remain distinct and are not converted to negatives."
        ),
        "output": str(output_path.relative_to(ROOT)),
    }
    (output_dir / "visual_retrieval_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== VISUAL RETRIEVAL SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("PASS: cached CLIP visual retrieval completed.")


if __name__ == "__main__":
    main()
