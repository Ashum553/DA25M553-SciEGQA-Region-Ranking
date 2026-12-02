#!/usr/bin/env python3
"""Build per-document CLIP image/question embedding caches for the 10% sample."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[2]
TEXT_ROOT = ROOT / "data/processed/stage2_text_crops_benchmark"
VISUAL_ROOT = ROOT / "data/processed/visual_benchmark"
CORPUS_ROOT = ROOT / "data/processed/benchmark_corpus"
OUTPUT_ROOT = ROOT / "data/processed/stage2_clip_cache_benchmark"
MODEL_NAME = "openai/clip-vit-base-patch32"
EMBED_DIM = 512


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON: {path}:{line_no}") from exc


def sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_doc_crops(split, doc_name):
    records = []
    for manifest in (
        TEXT_ROOT / split / "text_candidates.jsonl",
        VISUAL_ROOT / split / "visual_candidates.jsonl",
    ):
        for row in read_jsonl(manifest):
            if row["doc_name"] == doc_name:
                records.append(row)

    keys = [(r["doc_name"], r["candidate_id"]) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate crop candidate across manifests: {doc_name}")
    return records


def load_doc_questions(split, doc_name):
    path = CORPUS_ROOT / split / "documents" / doc_name / "questions.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    questions = []
    seen = set()
    for q in read_jsonl(path):
        if q.get("doc_name") != doc_name:
            raise ValueError(f"Question document mismatch: {q.get('question_id')}")
        qid = q["question_id"]
        if qid in seen:
            raise ValueError(f"Duplicate question ID: {qid}")
        seen.add(qid)
        query = q.get("query", "")
        if query and query.strip():
            questions.append((qid, query))
    return questions


def get_feature(output):
    # Transformers versions differ in whether get_*_features returns a tensor
    # or a model-output object. Support both without changing the representation.
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    raise TypeError(f"Unsupported CLIP feature output: {type(output)}")


def embed_doc(records, questions, model, processor, device, image_batch, text_batch):
    image_ids, image_hashes, image_parts = [], [], []
    for row in records:
        path = ROOT / row["crop_path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        image_ids.append(row["candidate_id"])
        image_hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        image_parts.append(path)

    image_vectors = []
    for start in range(0, len(image_parts), image_batch):
        batch_paths = image_parts[start:start + image_batch]
        images = []
        try:
            for path in batch_paths:
                with Image.open(path) as im:
                    images.append(im.convert("RGB").copy())
            inputs = processor(images=images, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)
            with torch.inference_mode():
                output = model.get_image_features(pixel_values=pixel_values)
                vectors = get_feature(output)
                vectors = torch.nn.functional.normalize(vectors, p=2, dim=-1)
            image_vectors.append(vectors.detach().cpu().numpy().astype(np.float16))
            del inputs, pixel_values, output, vectors
        finally:
            for im in images:
                im.close()

    image_embeddings = (
        np.concatenate(image_vectors, axis=0)
        if image_vectors else np.empty((0, EMBED_DIM), dtype=np.float16)
    )

    question_ids = [qid for qid, _ in questions]
    question_texts = [query for _, query in questions]
    question_hashes = [sha256_text(q) for q in question_texts]
    question_vectors = []
    for start in range(0, len(question_texts), text_batch):
        texts = question_texts[start:start + text_batch]
        inputs = processor(
            text=texts, return_tensors="pt", padding=True, truncation=True
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            output = model.get_text_features(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
            )
            vectors = get_feature(output)
            vectors = torch.nn.functional.normalize(vectors, p=2, dim=-1)
        question_vectors.append(vectors.detach().cpu().numpy().astype(np.float16))
        del inputs, output, vectors

    question_embeddings = (
        np.concatenate(question_vectors, axis=0)
        if question_vectors else np.empty((0, EMBED_DIM), dtype=np.float16)
    )

    return {
        "image_candidate_ids": np.asarray(image_ids, dtype=str),
        "image_sha256": np.asarray(image_hashes, dtype=str),
        "image_embeddings": image_embeddings,
        "question_ids": np.asarray(question_ids, dtype=str),
        "question_sha256": np.asarray(question_hashes, dtype=str),
        "question_embeddings": question_embeddings,
        "model_name": np.asarray(MODEL_NAME),
        "embedding_dim": np.asarray(EMBED_DIM, dtype=np.int32),
        "normalized": np.asarray(True),
        "split": np.asarray(records[0]["split"] if records else ""),
    }


def validate_cache(cache, expected_images, expected_questions):
    if cache["image_embeddings"].shape != (expected_images, EMBED_DIM):
        raise RuntimeError("Image embedding shape mismatch")
    if cache["question_embeddings"].shape != (expected_questions, EMBED_DIM):
        raise RuntimeError("Question embedding shape mismatch")
    if not np.isfinite(cache["image_embeddings"]).all():
        raise RuntimeError("Non-finite image embedding")
    if not np.isfinite(cache["question_embeddings"]).all():
        raise RuntimeError("Non-finite question embedding")
    if len(set(cache["image_candidate_ids"].tolist())) != expected_images:
        raise RuntimeError("Duplicate candidate IDs in per-document cache")
    if len(set(cache["question_ids"].tolist())) != expected_questions:
        raise RuntimeError("Duplicate question IDs in per-document cache")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["benchmark"], required=True)
    parser.add_argument("--max-documents", type=int, default=0,
                        help="Pilot limit; 0 processes all documents with benchmark crop records.")
    parser.add_argument("--image-batch-size", type=int, default=2)
    parser.add_argument("--text-batch-size", type=int, default=4)
    parser.add_argument("--force", action="store_true",
                        help="Rebuild existing per-document caches.")
    args = parser.parse_args()
    if args.image_batch_size < 1 or args.text_batch_size < 1:
        raise ValueError("Batch sizes must be positive")

    # Selected documents are sourced from the crop manifests, not the full corpus.
    doc_names = set()
    for manifest in (
        TEXT_ROOT / args.split / "text_candidates.jsonl",
        VISUAL_ROOT / args.split / "visual_candidates.jsonl",
    ):
        for row in read_jsonl(manifest):
            doc_names.add(row["doc_name"])
    docs = sorted(doc_names)
    if args.max_documents:
        if args.max_documents < 1:
            raise ValueError("--max-documents must be positive")
        docs = docs[:args.max_documents]
    if not docs:
        raise RuntimeError(f"No crop records found for {args.split}")

    output_dir = OUTPUT_ROOT / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("=== STAGE-2 CLIP CACHE ===")
    print("Split:", args.split)
    print("Documents:", len(docs))
    print("Device:", device)
    print("Model:", MODEL_NAME)
    print("Image batch:", args.image_batch_size)
    print("Text batch:", args.text_batch_size)

    print("Loading CLIP model...")
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    processed = skipped = total_images = total_questions = 0
    for index, doc_name in enumerate(docs, 1):
        cache_path = output_dir / f"{doc_name}.npz"
        if cache_path.exists() and not args.force:
            try:
                with np.load(cache_path, allow_pickle=False) as z:
                    if str(z["model_name"].item()) == MODEL_NAME:
                        validate_cache(
                            z,
                            len(z["image_candidate_ids"]),
                            len(z["question_ids"]),
                        )
                        skipped += 1
                        total_images += len(z["image_candidate_ids"])
                        total_questions += len(z["question_ids"])
                        print(f"[{index}/{len(docs)}] {doc_name}: cache valid, reused")
                        continue
            except Exception as exc:
                print(f"[{index}/{len(docs)}] {doc_name}: rebuilding invalid cache ({exc})")

        records = load_doc_crops(args.split, doc_name)
        questions = load_doc_questions(args.split, doc_name)
        cache = embed_doc(
            records, questions, model, processor, device,
            args.image_batch_size, args.text_batch_size
        )
        validate_cache(cache, len(records), len(questions))
        temp_path = cache_path.with_name(cache_path.stem + ".tmp.npz")
        np.savez_compressed(temp_path, **cache)
        os.replace(temp_path, cache_path)

        processed += 1
        total_images += len(records)
        total_questions += len(questions)
        print(
            f"[{index}/{len(docs)}] {doc_name}: "
            f"{len(records)} image crops, {len(questions)} questions — saved"
        )

    print("\n=== CLIP CACHE SUMMARY ===")
    print("Documents processed:", processed)
    print("Existing caches reused:", skipped)
    print("Image embeddings accounted for:", total_images)
    print("Question embeddings accounted for:", total_questions)
    print("Cache directory:", output_dir.relative_to(ROOT))
    print("Embedding dimension:", EMBED_DIM)
    print("PASS: per-document CLIP cache stage completed.")


if __name__ == "__main__":
    main()
