#!/usr/bin/env python3
"""Build resumable, document-level BGE-M3 embedding caches for SciEGQA."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
CORPUS_ROOT = ROOT / "data" / "processed" / "full_corpus_line_windows"
CACHE_ROOT = ROOT / "data" / "processed" / "embeddings" / "bge_m3"
MODEL_NAME = "BAAI/bge-m3"
MODEL_DIMENSION = 1024
SCHEMA_VERSION = 2


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}, line {line_number}: {exc}") from exc
    return rows


def load_document_inputs(doc_dir: Path):
    candidate_rows = read_jsonl(doc_dir / "candidates.jsonl")
    question_rows = read_jsonl(doc_dir / "questions.jsonl")
    label_rows = read_jsonl(doc_dir / "question_labels.jsonl")

    candidates = []
    seen_candidate_ids = set()
    for row in candidate_rows:
        candidate_id = row.get("candidate_id")
        text = row.get("text") or ""
        if not candidate_id:
            raise ValueError(f"Candidate without candidate_id in {doc_dir}")
        if candidate_id in seen_candidate_ids:
            raise ValueError(f"Duplicate candidate_id {candidate_id} in {doc_dir}")
        seen_candidate_ids.add(candidate_id)
        if text.strip():
            candidates.append((candidate_id, text))

    questions = []
    skipped_questions = []
    seen_question_ids = set()
    for row in question_rows:
        question_id = row.get("question_id")
        query = row.get("query") or ""
        if not question_id:
            raise ValueError(f"Question missing question_id in {doc_dir}")
        if question_id in seen_question_ids:
            raise ValueError(f"Duplicate question_id {question_id} in {doc_dir}")
        seen_question_ids.add(question_id)

        # Preserve empty-query annotations, but do not send empty strings to BGE-M3.
        if not query.strip():
            skipped_questions.append((question_id, query))
        else:
            questions.append((question_id, query))

    # Validate labels against all question IDs, including empty-query annotations.
    bad_question_refs = {r.get("question_id") for r in label_rows} - seen_question_ids
    bad_candidate_refs = {r.get("candidate_id") for r in label_rows} - seen_candidate_ids
    if bad_question_refs or bad_candidate_refs:
        raise ValueError(
            f"Label references missing IDs in {doc_dir.name}: "
            f"{len(bad_question_refs)} unknown question IDs, "
            f"{len(bad_candidate_refs)} unknown candidate IDs"
        )

    return candidates, questions, skipped_questions, len(candidate_rows), len(label_rows)


def cache_is_valid(cache_path: Path, doc_name: str, candidates, questions, skipped_questions) -> bool:
    if not cache_path.exists():
        return False
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            cache_version = int(data["schema_version"][0])
            if cache_version not in (1, SCHEMA_VERSION):
                return False
            # Schema 1 has no explicit empty-query audit arrays. It is reusable
            # only when the source document has no empty-query annotations.
            if cache_version == 1 and skipped_questions:
                return False
            if str(data["doc_name"][0]) != doc_name:
                return False
            expected_candidate_ids = [x[0] for x in candidates]
            expected_candidate_hashes = [sha256_text(x[1]) for x in candidates]
            expected_question_ids = [x[0] for x in questions]
            expected_question_hashes = [sha256_text(x[1]) for x in questions]
            expected_skipped_ids = [x[0] for x in skipped_questions]
            expected_skipped_hashes = [sha256_text(x[1]) for x in skipped_questions]
            if data["candidate_ids"].tolist() != expected_candidate_ids:
                return False
            if data["candidate_text_sha256"].tolist() != expected_candidate_hashes:
                return False
            if data["question_ids"].tolist() != expected_question_ids:
                return False
            if data["question_text_sha256"].tolist() != expected_question_hashes:
                return False
            if cache_version >= 2:
                if data["skipped_question_ids"].tolist() != expected_skipped_ids:
                    return False
                if data["skipped_question_text_sha256"].tolist() != expected_skipped_hashes:
                    return False
            elif skipped_questions:
                return False
            cemb = data["candidate_embeddings"]
            qemb = data["question_embeddings"]
            if cemb.shape != (len(candidates), MODEL_DIMENSION):
                return False
            if qemb.shape != (len(questions), MODEL_DIMENSION):
                return False
            if cemb.dtype != np.float16 or qemb.dtype != np.float16:
                return False
            if not np.isfinite(cemb).all() or not np.isfinite(qemb).all():
                return False
        return True
    except Exception:
        return False


def encode_texts(model, texts, batch_size: int, description: str):
    if not texts:
        return np.empty((0, MODEL_DIMENSION), dtype=np.float16)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype=np.float16)
    if vectors.shape != (len(texts), MODEL_DIMENSION):
        raise ValueError(f"Unexpected {description} embedding shape: {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ValueError(f"Non-finite values in {description} embeddings")
    return vectors


def process_document(doc_dir: Path, split: str, model, batch_size: int, force: bool):
    doc_name = doc_dir.name
    candidates, questions, skipped_questions, total_candidate_rows, total_label_rows = load_document_inputs(doc_dir)
    output_dir = CACHE_ROOT / split
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{doc_name}.npz"

    if not force and cache_is_valid(output_path, doc_name, candidates, questions, skipped_questions):
        return "cached", len(candidates), len(questions), len(skipped_questions), total_candidate_rows, total_label_rows

    candidate_ids = [x[0] for x in candidates]
    candidate_texts = [x[1] for x in candidates]
    question_ids = [x[0] for x in questions]
    question_texts = [x[1] for x in questions]

    candidate_embeddings = encode_texts(model, candidate_texts, batch_size, "candidate")
    question_embeddings = encode_texts(model, question_texts, batch_size, "question")

    temp_path = output_path.with_name(output_path.name + f".tmp.{os.getpid()}")
    try:
        with temp_path.open("wb") as handle:
            np.savez(
                handle,
                schema_version=np.asarray([SCHEMA_VERSION], dtype=np.int16),
                doc_name=np.asarray([doc_name]),
                model_name=np.asarray([MODEL_NAME]),
                embedding_dimension=np.asarray([MODEL_DIMENSION], dtype=np.int16),
                candidate_ids=np.asarray(candidate_ids, dtype="U"),
                candidate_text_sha256=np.asarray([sha256_text(x) for x in candidate_texts], dtype="U64"),
                candidate_embeddings=candidate_embeddings,
                question_ids=np.asarray(question_ids, dtype="U"),
                question_text_sha256=np.asarray([sha256_text(x) for x in question_texts], dtype="U64"),
                question_embeddings=question_embeddings,
                skipped_question_ids=np.asarray([x[0] for x in skipped_questions], dtype="U"),
                skipped_question_text_sha256=np.asarray(
                    [sha256_text(x[1]) for x in skipped_questions], dtype="U64"
                ),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    return "created", len(candidates), len(questions), len(skipped_questions), total_candidate_rows, total_label_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "validation"], required=True)
    parser.add_argument("--limit-documents", type=int, default=0,
                        help="Process only the first N sorted documents (0 = all).")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--force", action="store_true", help="Rebuild even valid existing cache files.")
    parser.add_argument(
        "--selection-manifest",
        default=None,
        help="CSV with doc_name, split, sampling_status columns; process only selected rows.",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    split_dir = CORPUS_ROOT / args.split / "documents"
    if not split_dir.exists():
        raise SystemExit(f"Document directory not found: {split_dir}")
    doc_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir())
    if args.selection_manifest:
        import csv
        selection_path = Path(args.selection_manifest)
        if not selection_path.is_absolute():
            selection_path = ROOT / selection_path
        if not selection_path.exists():
            raise SystemExit(f"Selection manifest not found: {selection_path}")
        with selection_path.open("r", encoding="utf-8", newline="") as handle:
            selection_rows = list(csv.DictReader(handle))
        selected_ids = {
            row["doc_name"] for row in selection_rows
            if row.get("split") == args.split and row.get("sampling_status") == "selected"
        }
        if not selected_ids:
            raise SystemExit(f"No selected documents found for split={args.split} in {selection_path}")
        missing_dirs = selected_ids - {p.name for p in doc_dirs}
        if missing_dirs:
            raise SystemExit(f"Selected document directories missing: {sorted(missing_dirs)[:10]}")
        doc_dirs = [p for p in doc_dirs if p.name in selected_ids]
    if args.limit_documents:
        doc_dirs = doc_dirs[:args.limit_documents]
    if not doc_dirs:
        raise SystemExit(f"No document directories found under {split_dir}")

    print(f"Split: {args.split}")
    print(f"Documents selected: {len(doc_dirs)}")
    print(f"Device: {args.device}; batch size: {args.batch_size}")
    print(f"Output: {CACHE_ROOT / args.split}")
    print("Loading BGE-M3...")
    model = SentenceTransformer(
        MODEL_NAME,
        device=args.device,
        model_kwargs={"torch_dtype": __import__("torch").float16},
    )
    model.max_seq_length = 512
    print(f"Model loaded; dimension={model.get_embedding_dimension()}")

    created = cached = failed = 0
    total_candidates = total_questions = total_skipped_questions = 0
    started = time.time()
    log_path = CACHE_ROOT / args.split / "embedding_run_errors.jsonl"
    (CACHE_ROOT / args.split).mkdir(parents=True, exist_ok=True)

    for index, doc_dir in enumerate(doc_dirs, start=1):
        try:
            status, n_candidates, n_questions, n_skipped, _, _ = process_document(
                doc_dir, args.split, model, args.batch_size, args.force
            )
            if status == "created":
                created += 1
            else:
                cached += 1
            total_candidates += n_candidates
            total_questions += n_questions
            total_skipped_questions += n_skipped
            print(
                f"[{index}/{len(doc_dirs)}] {doc_dir.name}: {status}; "
                f"{n_candidates} candidate texts, {n_questions} embedded questions, "
                f"{n_skipped} empty-query questions preserved/skipped",
                flush=True,
            )
        except Exception as exc:
            failed += 1
            error = {
                "split": args.split,
                "doc_name": doc_dir.name,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(error, ensure_ascii=False) + "\n")
            print(f"[{index}/{len(doc_dirs)}] {doc_dir.name}: FAILED: {type(exc).__name__}: {exc}", flush=True)

    print("\n=== EMBEDDING RUN SUMMARY ===")
    print("Split:", args.split)
    print("Documents selected:", len(doc_dirs))
    print("New cache files:", created)
    print("Already cached:", cached)
    print("Failed documents:", failed)
    print("Text-bearing candidates processed/cached:", total_candidates)
    print("Non-empty questions processed/cached:", total_questions)
    print("Empty-query questions preserved/skipped:", total_skipped_questions)
    print("Elapsed seconds:", round(time.time() - started, 2))
    if failed:
        print("Error log:", log_path)
        sys.exit(1)


if __name__ == "__main__":
    main()
