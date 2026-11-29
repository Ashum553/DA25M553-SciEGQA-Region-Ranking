"""
Build a small SciEGQA pilot corpus.

Candidate generation is annotation-independent and runs on every page.
Ground-truth annotations are used only after extraction to create labels
and calculate candidate-coverage diagnostics.
"""

import json
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf

from region_extractor import (
    SCALE,
    POSITIVE_IOU,
    UNCERTAIN_IOU,
    calculate_iou,
    extract_page_candidates,
)

ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data/raw/SciEGQA-Train.jsonl"
PDF_DIR = ROOT / "data/processed/pilot/pdfs"
OUTPUT_DIR = ROOT / "data/processed/pilot"

MAX_DOCUMENTS = 2
MAX_PAGES_PER_DOCUMENT = 40
DOWNLOAD_TIMEOUT = 45

PDF_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def select_training_records():
    """Select all questions for the first two unique training PDFs."""

    selected_docs = []
    selected_records = []

    with TRAIN_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            doc_name = record["doc_name"]

            if doc_name not in selected_docs:
                if len(selected_docs) >= MAX_DOCUMENTS:
                    continue
                selected_docs.append(doc_name)

            if doc_name in selected_docs:
                selected_records.append({
                    "question_id": f"train_{line_number}",
                    "record": record,
                })

    if not selected_docs or not selected_records:
        raise RuntimeError("No pilot training records were selected.")

    return selected_docs, selected_records


def download_pdf(doc_name):
    """Download and validate a PDF, reusing a valid cached copy."""

    pdf_path = PDF_DIR / f"{doc_name}.pdf"

    if pdf_path.exists():
        try:
            with pymupdf.open(pdf_path) as pdf:
                if pdf.page_count > 0:
                    return pdf_path
        except Exception:
            print("Invalid cached PDF; downloading again:", doc_name)

        pdf_path.unlink()

    url = f"https://arxiv.org/pdf/{doc_name}"
    temp_path = PDF_DIR / f"{doc_name}.download"

    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "SciEGQA-Research-Pilot/1.0"},
        )

        with urllib.request.urlopen(
            request, timeout=DOWNLOAD_TIMEOUT
        ) as response:
            with temp_path.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)

        with pymupdf.open(temp_path) as pdf:
            if pdf.page_count == 0:
                raise ValueError("PDF has no pages")

        temp_path.replace(pdf_path)
        return pdf_path

    finally:
        if temp_path.exists():
            temp_path.unlink()


def extract_document(doc_name, pdf_path):
    """Extract all page candidates without using evidence annotations."""

    candidates = []

    with pymupdf.open(pdf_path) as pdf:
        page_count = pdf.page_count

        if page_count > MAX_PAGES_PER_DOCUMENT:
            raise ValueError(
                f"Document has {page_count} pages; "
                f"pilot limit is {MAX_PAGES_PER_DOCUMENT}"
            )

        for page_index in range(page_count):
            page_number = page_index + 1
            page = pdf[page_index]

            page_candidates = extract_page_candidates(
                page, page_number, doc_name
            )

            # PyMuPDF page coordinates and the dataset annotations are
            # compared in the same 300-DPI pixel coordinate system.
            width = round(page.rect.width * SCALE)
            height = round(page.rect.height * SCALE)

            valid_count = 0
            for candidate in page_candidates:
                x0, y0, x1, y1 = candidate["bbox"]

                if (
                    0 <= x0 < x1 <= width
                    and 0 <= y0 < y1 <= height
                ):
                    candidates.append(candidate)
                    valid_count += 1
                else:
                    print(
                        "Skipping invalid candidate:",
                        candidate["candidate_id"],
                        candidate["bbox"],
                        "page size:",
                        (width, height),
                    )

            print(
                f"  Page {page_number}/{page_count}: "
                f"{valid_count} valid candidates "
                f"(from {len(page_candidates)} extracted)"
            )

    return candidates, page_count


def create_question_labels(question_items, document_candidates):
    """
    Match candidates to annotations for the relevant evidence pages.

    Candidates on non-evidence pages remain in the corpus but are not
    assigned question-specific labels. Unmatched candidates are not
    treated as negatives.
    """

    by_page = defaultdict(list)
    for candidate in document_candidates:
        by_page[candidate["page_number"]].append(candidate)

    labels = []
    question_summaries = []
    coverage_details = []

    for item in question_items:
        record = item["record"]
        question_id = item["question_id"]

        evidence_by_page = defaultdict(list)
        for page_index, page_number in enumerate(record["evidence_page"]):
            evidence_by_page[page_number].extend(record["bbox"][page_index])

        positive_ids = set()
        uncertain_count = 0
        annotation_best_ious = []

        for page_number, evidence_boxes in evidence_by_page.items():
            page_candidates = by_page.get(page_number, [])

            # Compute best candidate overlap for each individual
            # evidence annotation, not merely the union of annotations.
            for box_index, evidence_box in enumerate(evidence_boxes):
                scored = [
                    (
                        calculate_iou(candidate["bbox"], evidence_box),
                        candidate,
                    )
                    for candidate in page_candidates
                ]
                best_iou, best_candidate = max(
                    scored,
                    key=lambda pair: pair[0],
                    default=(0.0, None),
                )

                detail = {
                    "question_id": question_id,
                    "doc_name": record["doc_name"],
                    "page_number": page_number,
                    "evidence_box_index": box_index,
                    "evidence_box": evidence_box,
                    "best_iou": round(best_iou, 4),
                    "best_candidate_id": (
                        best_candidate["candidate_id"]
                        if best_candidate else None
                    ),
                    "best_candidate_type": (
                        best_candidate["candidate_type"]
                        if best_candidate else None
                    ),
                    "covered_at_positive_threshold": (
                        best_iou >= POSITIVE_IOU
                    ),
                    "covered_at_uncertain_threshold": (
                        best_iou >= UNCERTAIN_IOU
                    ),
                }
                coverage_details.append(detail)
                annotation_best_ious.append(detail)

            for candidate in page_candidates:
                max_iou = max(
                    (
                        calculate_iou(candidate["bbox"], box)
                        for box in evidence_boxes
                    ),
                    default=0.0,
                )

                if max_iou >= POSITIVE_IOU:
                    label = 1
                    status = "positive"
                    positive_ids.add(candidate["candidate_id"])
                elif max_iou >= UNCERTAIN_IOU:
                    label = None
                    status = "uncertain"
                    uncertain_count += 1
                else:
                    label = None
                    status = "unlabelled"

                labels.append({
                    "question_id": question_id,
                    "candidate_id": candidate["candidate_id"],
                    "max_iou": round(max_iou, 4),
                    "label": label,
                    "label_status": status,
                })

        question_summaries.append({
            "question_id": question_id,
            "doc_name": record["doc_name"],
            "query": record["query"],
            "answer": record["answer"],
            "evidence_pages": record["evidence_page"],
            "evidence_boxes": record["bbox"],
            "evidence_annotation_count": len(annotation_best_ious),
            "annotations_with_positive_candidate": sum(
                d["covered_at_positive_threshold"]
                for d in annotation_best_ious
            ),
            "annotations_with_candidate_at_uncertain_threshold": sum(
                d["covered_at_uncertain_threshold"]
                for d in annotation_best_ious
            ),
            "positive_candidate_count": len(positive_ids),
            "uncertain_candidate_count": uncertain_count,
        })

    return labels, question_summaries, coverage_details


def write_jsonl(path, records):
    """Write JSONL to a temporary file, then atomically replace the target."""

    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    temp_path.replace(path)


def write_json(path, record):
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temp_path.replace(path)


def validate_outputs(candidates, labels, questions, coverage_details):
    """Run structural checks before reporting a successful pilot build."""

    candidate_ids = [c["candidate_id"] for c in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        duplicates = [
            candidate_id
            for candidate_id, count in Counter(candidate_ids).items()
            if count > 1
        ]
        raise ValueError(f"Duplicate candidate IDs found: {duplicates[:10]}")

    allowed_types = {"text", "paragraph", "text_window", "image", "table"}
    unexpected_types = {
        c["candidate_type"] for c in candidates
    } - allowed_types
    if unexpected_types:
        raise ValueError(f"Unexpected candidate types: {unexpected_types}")

    question_ids = [q["question_id"] for q in questions]
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Duplicate question IDs found.")

    candidate_id_set = set(candidate_ids)
    dangling_labels = [
        row["candidate_id"]
        for row in labels
        if row["candidate_id"] not in candidate_id_set
    ]
    if dangling_labels:
        raise ValueError("Some labels refer to missing candidate IDs.")

    for detail in coverage_details:
        if not 0.0 <= detail["best_iou"] <= 1.0:
            raise ValueError("Invalid IoU in annotation coverage report.")


def main():
    start = time.time()

    selected_docs, selected_records = select_training_records()

    print("Selected documents:", selected_docs)
    print("Selected questions:", len(selected_records))

    all_candidates = []
    all_labels = []
    all_questions = []
    all_coverage = []
    document_stats = []

    for doc_name in selected_docs:
        print("\n" + "=" * 60)
        print("Processing:", doc_name)

        # Fail the build if a document fails. Do not silently replace a
        # complete pilot corpus with a partial one.
        pdf_path = download_pdf(doc_name)
        candidates, page_count = extract_document(doc_name, pdf_path)

        questions = [
            item for item in selected_records
            if item["record"]["doc_name"] == doc_name
        ]

        labels, summaries, coverage = create_question_labels(
            questions, candidates
        )

        all_candidates.extend(candidates)
        all_labels.extend(labels)
        all_questions.extend(summaries)
        all_coverage.extend(coverage)

        stats = {
            "doc_name": doc_name,
            "status": "success",
            "pages": page_count,
            "questions": len(questions),
            "candidates": len(candidates),
            "candidate_types": dict(
                Counter(c["candidate_type"] for c in candidates)
            ),
            "evidence_annotations": len(coverage),
            "annotations_with_positive_candidate": sum(
                item["covered_at_positive_threshold"]
                for item in coverage
            ),
            "annotations_with_candidate_at_uncertain_threshold": sum(
                item["covered_at_uncertain_threshold"]
                for item in coverage
            ),
            "questions_with_positive": sum(
                q["positive_candidate_count"] > 0
                for q in summaries
            ),
        }

        document_stats.append(stats)
        print("Document summary:", json.dumps(stats, indent=2))

    validate_outputs(
        all_candidates,
        all_labels,
        all_questions,
        all_coverage,
    )

    label_status_counts = Counter(
        row["label_status"] for row in all_labels
    )

    total_annotations = len(all_coverage)
    positive_coverage = sum(
        row["covered_at_positive_threshold"] for row in all_coverage
    )
    uncertain_coverage = sum(
        row["covered_at_uncertain_threshold"] for row in all_coverage
    )

    report = {
        "documents": document_stats,
        "total_candidates": len(all_candidates),
        "candidate_types": dict(
            Counter(c["candidate_type"] for c in all_candidates)
        ),
        "unique_candidate_ids": len({
            c["candidate_id"] for c in all_candidates
        }),
        "total_questions": len(all_questions),
        "total_label_records": len(all_labels),
        "label_status_counts": dict(label_status_counts),
        "questions_with_positive": sum(
            q["positive_candidate_count"] > 0
            for q in all_questions
        ),
        "evidence_annotation_count": total_annotations,
        "annotations_with_positive_candidate": positive_coverage,
        "annotations_with_candidate_at_uncertain_threshold": uncertain_coverage,
        "annotation_coverage_at_iou_0_50": (
            round(positive_coverage / total_annotations, 4)
            if total_annotations else 0.0
        ),
        "annotation_coverage_at_iou_0_10": (
            round(uncertain_coverage / total_annotations, 4)
            if total_annotations else 0.0
        ),
        "elapsed_seconds": round(time.time() - start, 2),
    }

    # Write only after every document and validation check succeeds.
    write_jsonl(OUTPUT_DIR / "candidates.jsonl", all_candidates)
    write_jsonl(OUTPUT_DIR / "question_labels.jsonl", all_labels)
    write_jsonl(OUTPUT_DIR / "questions.jsonl", all_questions)
    write_jsonl(OUTPUT_DIR / "annotation_coverage.jsonl", all_coverage)
    write_json(OUTPUT_DIR / "pilot_report.json", report)

    print("\n" + "=" * 60)
    print("PILOT EXTRACTION COMPLETE")
    print(json.dumps(report, indent=2))
    print("\nCoverage details:", OUTPUT_DIR / "annotation_coverage.jsonl")


if __name__ == "__main__":
    main()
