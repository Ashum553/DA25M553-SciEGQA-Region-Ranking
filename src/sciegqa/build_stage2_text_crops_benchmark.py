#!/usr/bin/env python3
"""Create deduplicated 300-DPI crops for Stage-1 shortlisted text regions."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SHORTLIST_ROOT = ROOT / "data/processed/stage1_benchmark_shortlists"
PDF_DIR = ROOT / "data/processed/benchmark_corpus/pdfs"
OUTPUT_ROOT = ROOT / "data/processed/stage2_text_crops_benchmark"
TEXT_TYPES = {"text", "paragraph", "text_line_window", "text_window"}


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON: {path}:{line_no}") from exc


def selected_docs(split):
    if split != "benchmark":
        raise ValueError("This script processes only the benchmark split.")

    documents_dir = (
        ROOT / "data/processed/benchmark_corpus/benchmark/documents"
    )
    docs = sorted(
        path.name for path in documents_dir.iterdir()
        if path.is_dir()
    )

    if len(docs) != 80:
        raise RuntimeError(
            f"Expected 80 benchmark documents, found {len(docs)}"
        )
    return docs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["benchmark"], required=True)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--max-documents", type=int, default=0,
                        help="Pilot limit; 0 processes all selected documents.")
    args = parser.parse_args()
    if args.dpi <= 0:
        raise ValueError("--dpi must be positive")

    docs = selected_docs(args.split)
    if args.max_documents:
        if args.max_documents < 1:
            raise ValueError("--max-documents must be positive")
        docs = docs[:args.max_documents]
    selected = set(docs)

    shortlist_path = SHORTLIST_ROOT / args.split / "topk_candidates.jsonl"
    rows = [r for r in read_jsonl(shortlist_path) if r["doc_name"] in selected]
    if not rows:
        raise RuntimeError(f"No shortlist rows found for selected {args.split} documents")
    docs_with_rows = {r["doc_name"] for r in rows}
    absent = sorted(selected - docs_with_rows)
    if absent:
        raise RuntimeError("Selected documents missing from shortlist: " + ", ".join(absent))

    unique = {}
    associations = []
    for r in rows:
        if r.get("candidate_type") not in TEXT_TYPES:
            continue
        key = (r["doc_name"], r["candidate_id"])
        signature = (
            r["page_number"], tuple(r["bbox"]), r.get("text", ""),
            r["candidate_type"]
        )
        if key in unique:
            if unique[key]["_signature"] != signature:
                raise ValueError(f"Inconsistent metadata for candidate {key}")
        else:
            unique[key] = {**r, "_signature": signature}
        associations.append({
            "split": args.split,
            "doc_name": r["doc_name"],
            "question_id": r["question_id"],
            "candidate_id": r["candidate_id"],
            "rank_stage1": r["rank_stage1"],
            "stage1_score": r["stage1_score"],
            "label": r.get("label"),
            "label_status": r.get("label_status"),
            "max_iou": r.get("max_iou"),
        })

    output_dir = OUTPUT_ROOT / args.split
    crop_root = output_dir / "crops"
    output_dir.mkdir(parents=True, exist_ok=True)
    crop_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "text_candidates.jsonl"
    labels_path = output_dir / "text_question_labels.jsonl"
    manifest_tmp = manifest_path.with_suffix(".jsonl.tmp")
    labels_tmp = labels_path.with_suffix(".jsonl.tmp")

    by_doc_page = defaultdict(list)
    for (doc_name, candidate_id), record in unique.items():
        by_doc_page[(doc_name, int(record["page_number"]))].append(
            (candidate_id, record)
        )

    scale = args.dpi / 72.0
    pages_rendered = 0
    crops_generated = 0
    try:
        with manifest_tmp.open("w", encoding="utf-8") as mf, \
             labels_tmp.open("w", encoding="utf-8") as lf:
            for doc_index, doc_name in enumerate(docs, 1):
                pdf_path = PDF_DIR / f"{doc_name}.pdf"
                if not pdf_path.is_file():
                    raise FileNotFoundError(pdf_path)

                doc_items = [
                    (page_no, items)
                    for (name, page_no), items in by_doc_page.items()
                    if name == doc_name
                ]
                doc_crop_dir = crop_root / doc_name
                doc_crop_dir.mkdir(parents=True, exist_ok=True)
                pdf = pymupdf.open(pdf_path)
                try:
                    for page_number, items in sorted(doc_items):
                        if not 1 <= page_number <= len(pdf):
                            raise ValueError(
                                f"Invalid page {page_number} in {doc_name}; "
                                f"PDF has {len(pdf)} pages"
                            )
                        page = pdf[page_number - 1]
                        pix = page.get_pixmap(
                            matrix=pymupdf.Matrix(scale, scale), alpha=False
                        )
                        page_image = Image.frombytes(
                            "RGB", (pix.width, pix.height), pix.samples
                        )
                        del pix
                        pages_rendered += 1
                        try:
                            for candidate_id, r in items:
                                x0, y0, x1, y1 = map(int, r["bbox"])
                                if not (
                                    0 <= x0 < x1 <= page_image.width
                                    and 0 <= y0 < y1 <= page_image.height
                                ):
                                    raise ValueError(
                                        f"Crop outside page for {doc_name}/{candidate_id}: "
                                        f"bbox={r['bbox']}, page={page_image.size}"
                                    )
                                crop = page_image.crop((x0, y0, x1, y1))
                                if crop.width == 0 or crop.height == 0:
                                    raise ValueError(f"Empty crop: {candidate_id}")
                                crop_path = doc_crop_dir / f"{candidate_id}.png"
                                crop.save(crop_path, format="PNG")
                                crop.close()
                                out = {
                                    "split": args.split,
                                    "doc_name": doc_name,
                                    "candidate_id": candidate_id,
                                    "candidate_type": r["candidate_type"],
                                    "page_number": page_number,
                                    "bbox": r["bbox"],
                                    "text": r.get("text", ""),
                                    "crop_width": x1 - x0,
                                    "crop_height": y1 - y0,
                                    "crop_path": str(crop_path.relative_to(ROOT)),
                                }
                                mf.write(json.dumps(out, ensure_ascii=False) + "\n")
                                crops_generated += 1
                        finally:
                            page_image.close()
                finally:
                    pdf.close()

                doc_crop_count = sum(
                    len(items) for (name, _), items in by_doc_page.items()
                    if name == doc_name
                )
                print(f"[{doc_index}/{len(docs)}] {doc_name}: {doc_crop_count} unique text crops")

            for association in associations:
                lf.write(json.dumps(association, ensure_ascii=False) + "\n")

        manifest_tmp.replace(manifest_path)
        labels_tmp.replace(labels_path)
    except Exception:
        manifest_tmp.unlink(missing_ok=True)
        labels_tmp.unlink(missing_ok=True)
        raise

    print("\n=== STAGE-2 TEXT CROP SUMMARY ===")
    print("Split:", args.split)
    print("Selected documents:", len(docs))
    print("Shortlist rows:", len(rows))
    print("Unique text-region crops:", len(unique))
    print("Text question-candidate associations:", len(associations))
    print("Pages rendered:", pages_rendered)
    print("Crops generated:", crops_generated)
    print("DPI:", args.dpi)
    print("Manifest:", manifest_path.relative_to(ROOT))
    print("Labels:", labels_path.relative_to(ROOT))
    print("Crop directory:", crop_root.relative_to(ROOT))
    print("PASS: Stage-2 text crop generation completed.")


if __name__ == "__main__":
    main()
