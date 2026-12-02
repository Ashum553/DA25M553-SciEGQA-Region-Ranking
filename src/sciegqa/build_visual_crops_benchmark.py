#!/usr/bin/env python3
"""Generate visual crops for the selected 10% SciEGQA sample.

Keeps all table candidates and image candidates whose width and height are
both >= min_image_side. Original corpus files are never modified.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CORPUS_ROOT = ROOT / "data/processed/benchmark_corpus"
PDF_DIR = ROOT / "data/processed/benchmark_corpus/pdfs"
OUTPUT_ROOT = ROOT / "data/processed/visual_benchmark"


def read_selected_docs(split):
    if split != "benchmark":
        raise ValueError("This script processes only the benchmark split.")

    documents_dir = CORPUS_ROOT / "benchmark" / "documents"
    docs = sorted(
        path.name for path in documents_dir.iterdir()
        if path.is_dir()
    )

    if len(docs) != 80:
        raise RuntimeError(
            f"Expected 80 benchmark documents, found {len(docs)}"
        )
    return docs


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON: {path}:{line_no}") from exc


def load_visual_candidates(candidate_file, min_image_side):
    kept = []
    counts = Counter()
    excluded_small_images = 0

    for c in read_jsonl(candidate_file):
        kind = c.get("candidate_type")
        if kind not in ("image", "table"):
            continue

        x0, y0, x1, y1 = map(float, c["bbox"])
        width, height = x1 - x0, y1 - y0
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid bbox for {c.get('candidate_id')}: {c['bbox']}")

        counts[f"{kind}_seen"] += 1
        if kind == "image" and (width < min_image_side or height < min_image_side):
            excluded_small_images += 1
            continue

        c["_crop_bbox"] = [int(x0), int(y0), int(x1), int(y1)]
        c["crop_width"] = int(x1) - int(x0)
        c["crop_height"] = int(y1) - int(y0)
        kept.append(c)
        counts[f"{kind}_kept"] += 1

    return kept, counts, excluded_small_images


def load_visual_labels(label_file, kept_ids):
    """Retain all question-region judgments for kept visual candidates."""
    labels = []
    for row in read_jsonl(label_file):
        if row.get("candidate_id") in kept_ids:
            labels.append(row)
    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["benchmark"], required=True)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--min-image-side", type=int, default=64)
    parser.add_argument("--max-documents", type=int, default=0,
                        help="Optional pilot limit; 0 processes all selected documents.")
    parser.add_argument("--document", type=str, default=None,
                        help="Process one specific benchmark document.")
    args = parser.parse_args()

    if args.dpi <= 0 or args.min_image_side <= 0:
        raise ValueError("DPI and minimum image side must be positive.")

    docs = read_selected_docs(args.split)

    if args.document:
        if args.document not in docs:
            raise ValueError(f"Document not found in benchmark: {args.document}")
        docs = [args.document]

    if args.max_documents < 0:
        raise ValueError("--max-documents cannot be negative")
    if args.max_documents:
        docs = docs[:args.max_documents]

    output_dir = OUTPUT_ROOT / args.split
    crop_root = output_dir / "crops"
    output_dir.mkdir(parents=True, exist_ok=True)
    crop_root.mkdir(parents=True, exist_ok=True)

    scale = args.dpi / 72.0
    manifest_path = output_dir / "visual_candidates.jsonl"
    labels_path = output_dir / "visual_question_labels.jsonl"
    manifest_tmp = manifest_path.with_suffix(".jsonl.tmp")
    labels_tmp = labels_path.with_suffix(".jsonl.tmp")

    summary = Counter()
    type_counts = Counter()
    missing_docs = []
    seen_ids = set()

    # Write temporary manifests and replace only after successful completion.
    with manifest_tmp.open("w", encoding="utf-8") as mf, \
         labels_tmp.open("w", encoding="utf-8") as lf:

        for doc_index, doc_name in enumerate(docs, 1):
            doc_dir = CORPUS_ROOT / args.split / "documents" / doc_name
            candidate_file = doc_dir / "candidates.jsonl"
            label_file = doc_dir / "question_labels.jsonl"
            pdf_path = PDF_DIR / f"{doc_name}.pdf"

            if not candidate_file.is_file() or not label_file.is_file() or not pdf_path.is_file():
                missing_docs.append(doc_name)
                continue

            candidates, counts, excluded = load_visual_candidates(
                candidate_file, args.min_image_side
            )
            summary.update(counts)
            summary["small_images_excluded"] += excluded

            candidate_ids = [c["candidate_id"] for c in candidates]
            if len(candidate_ids) != len(set(candidate_ids)):
                raise ValueError(f"Duplicate visual candidate IDs in {doc_name}")
            duplicate = seen_ids.intersection(candidate_ids)
            if duplicate:
                raise ValueError(f"Candidate ID collision across documents: {next(iter(duplicate))}")
            seen_ids.update(candidate_ids)

            labels = load_visual_labels(label_file, set(candidate_ids))
            positive_ids = {
                row["candidate_id"] for row in labels
                if row.get("label") == 1 or row.get("label_status") == "positive"
            }

            by_page = defaultdict(list)
            for c in candidates:
                by_page[int(c["page_number"])].append(c)

            doc_crop_dir = crop_root / doc_name
            doc_crop_dir.mkdir(parents=True, exist_ok=True)

            pdf = pymupdf.open(pdf_path)
            try:
                for page_number, page_candidates in sorted(by_page.items()):
                    if not 1 <= page_number <= len(pdf):
                        raise ValueError(
                            f"Invalid page {page_number} in {doc_name}; PDF has {len(pdf)} pages"
                        )

                    page = pdf[page_number - 1]
                    pix = page.get_pixmap(
                        matrix=pymupdf.Matrix(scale, scale),
                        alpha=False
                    )
                    page_image = Image.frombytes(
                        "RGB", (pix.width, pix.height), pix.samples
                    )
                    del pix
                    summary["pages_rendered"] += 1

                    for c in page_candidates:
                        x0, y0, x1, y1 = c["_crop_bbox"]
                        if not (
                            0 <= x0 < x1 <= page_image.width
                            and 0 <= y0 < y1 <= page_image.height
                        ):
                            raise ValueError(
                                f"Crop outside page for {doc_name}/{c['candidate_id']}: "
                                f"bbox={c['bbox']}, page={(page_image.width, page_image.height)}"
                            )

                        crop = page_image.crop((x0, y0, x1, y1))
                        if crop.width == 0 or crop.height == 0:
                            raise ValueError(f"Empty crop: {c['candidate_id']}")

                        crop_path = doc_crop_dir / f"{c['candidate_id']}.png"
                        crop.save(crop_path, format="PNG")
                        crop.close()

                        record = {
                            k: v for k, v in c.items() if not k.startswith("_")
                        }
                        record["crop_path"] = str(crop_path.relative_to(ROOT))
                        record["crop_width"] = x1 - x0
                        record["crop_height"] = y1 - y0
                        record["is_positive_for_any_question"] = (
                            c["candidate_id"] in positive_ids
                        )
                        mf.write(json.dumps(record, ensure_ascii=False) + "\n")
                        type_counts[c["candidate_type"]] += 1
                        summary["crops_generated"] += 1

                    page_image.close()
            finally:
                pdf.close()

            for row in labels:
                lf.write(json.dumps(row, ensure_ascii=False) + "\n")
            summary["visual_label_records"] += len(labels)
            summary["positive_visual_label_records"] += sum(
                1 for row in labels
                if row.get("label") == 1 or row.get("label_status") == "positive"
            )
            summary["documents_processed"] += 1

            print(
                f"[{doc_index}/{len(docs)}] {doc_name}: "
                f"{len(candidates)} crops, {len(labels)} visual label records"
            )

    if missing_docs:
        manifest_tmp.unlink(missing_ok=True)
        labels_tmp.unlink(missing_ok=True)
        raise RuntimeError(
            "Missing selected document inputs; no final manifests written: "
            + ", ".join(missing_docs)
        )

    manifest_tmp.replace(manifest_path)
    labels_tmp.replace(labels_path)

    print("\n=== VISUAL CROP SUMMARY ===")
    print("Split:", args.split)
    print("Selected documents:", len(docs))
    print("Processed documents:", summary["documents_processed"])
    print("Image candidates seen:", summary["image_seen"])
    print("Small images excluded:", summary["small_images_excluded"])
    print("Image crops:", type_counts["image"])
    print("Table candidates seen:", summary["table_seen"])
    print("Table crops:", type_counts["table"])
    print("Total crops:", summary["crops_generated"])
    print("Pages rendered:", summary["pages_rendered"])
    print("Visual label records:", summary["visual_label_records"])
    print("Positive visual label records:", summary["positive_visual_label_records"])
    print("Manifest:", manifest_path.relative_to(ROOT))
    print("Labels:", labels_path.relative_to(ROOT))
    print("Crop directory:", crop_root.relative_to(ROOT))
    print("PASS: visual crop generation and manifests completed.")


if __name__ == "__main__":
    main()
