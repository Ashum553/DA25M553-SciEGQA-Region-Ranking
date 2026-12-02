
"""
SciEGQA full-corpus candidate extraction.

Features:
- Processes one PDF at a time.
- Separates training and validation outputs.
- Reuses the existing region_extractor.py.
- Preserves original question IDs from raw JSONL line numbers.
- Caches downloaded PDFs.
- Supports resumable document-level processing.
- Generates annotation coverage and relevance labels.
- Does not modify raw datasets or pilot outputs.

Initial test:
python src/sciegqa/build_full_corpus.py --split train --limit 3
"""

import argparse
import csv
import hashlib
import json
import random
import time
import urllib.request
import urllib.error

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


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data/raw/SciEGQA-Train.jsonl"

MANIFEST_FILE = (
    ROOT / "metadata/splits/document_split_manifest.csv"
)

# Experimental corpus with the new text_line_window candidates.
OUTPUT_ROOT = ROOT / "data/processed/full_corpus_line_windows"

# Reuse PDFs already downloaded for the original corpus.
PDF_DIR = ROOT / "data/processed/full_corpus/pdfs"

DOWNLOAD_TIMEOUT = 60
DOWNLOAD_ATTEMPTS = 3
USER_AGENT = "SciEGQA-Research-Corpus/1.0"

EXPECTED_COUNTS = {
    "train": {
        "documents": 2793,
        "questions": 23719,
    },
    "validation": {
        "documents": 698,
        "questions": 7051,
    },
}


# Documents deliberately excluded from extraction.
SKIP_DOCS = {
    "2412.20605",
}


# ============================================================
# 2. BASIC UTILITIES
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def sanitize_unicode(value):
    """
    Recursively replace invalid Unicode surrogate code points.

    Some PDF text extractors can return lone surrogates for malformed
    glyphs. Such strings cannot be written with UTF-8 when
    ensure_ascii=False. Replacing only invalid surrogate code points
    keeps normal Unicode text unchanged.
    """
    if isinstance(value, str):
        return "".join(
            "\uFFFD" if 0xD800 <= ord(char) <= 0xDFFF else char
            for char in value
        )

    if isinstance(value, dict):
        return {
            sanitize_unicode(key): sanitize_unicode(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [sanitize_unicode(item) for item in value]

    if isinstance(value, tuple):
        return tuple(sanitize_unicode(item) for item in value)

    return value


def write_jsonl_atomic(path, records):
    """Write JSONL safely using a temporary file."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(path.suffix + ".tmp")

    with temp_path.open("w", encoding="utf-8") as file:

        for record in records:
            safe_record = sanitize_unicode(record)
            file.write(
                json.dumps(safe_record, ensure_ascii=False) + "\n"
            )

    temp_path.replace(path)


def write_json_atomic(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(path.suffix + ".tmp")

    safe_record = sanitize_unicode(record)
    temp_path.write_text(
        json.dumps(safe_record, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    temp_path.replace(path)


def load_manifest():

    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(MANIFEST_FILE)

    assignments = {}

    with MANIFEST_FILE.open(
        encoding="utf-8", newline=""
    ) as file:

        import csv

        reader = csv.DictReader(file)

        for row in reader:

            doc_name = row["doc_name"]
            split = row["split"]

            if doc_name in assignments:
                raise ValueError(
                    f"Duplicate manifest document: {doc_name}"
                )

            assignments[doc_name] = split

    return assignments



def select_stratified_documents(doc_names, sample_size, seed=553):
    """Select a reproducible, category- and question-count-aware sample.

    Documents with multiple subject categories are counted once as
    documents, while contributing to each of their subject categories.
    A deterministic greedy procedure balances category representation
    and question-count bands. This is a sampling heuristic, not an exact
    proportional-stratification algorithm.
    """

    if sample_size < 1:
        raise ValueError("Sample size must be at least 1.")

    if sample_size > len(doc_names):
        raise ValueError(
            f"Requested {sample_size} documents, "
            f"but only {len(doc_names)} are available."
        )

    metadata = {}

    with MANIFEST_FILE.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            doc_name = row["doc_name"]
            if doc_name not in doc_names:
                continue

            categories = tuple(
                sorted(
                    category.strip()
                    for category in row["categories"].split(";")
                    if category.strip()
                )
            )
            question_count = int(row["question_count"])

            if question_count <= 5:
                question_bin = "small_1_5"
            elif question_count <= 10:
                question_bin = "medium_6_10"
            elif question_count <= 15:
                question_bin = "large_11_15"
            else:
                question_bin = "very_large_16_plus"

            metadata[doc_name] = {
                "categories": categories,
                "question_count": question_count,
                "question_bin": question_bin,
            }

    missing = set(doc_names) - set(metadata)
    if missing:
        raise ValueError(
            "Missing manifest metadata for documents: "
            + ", ".join(sorted(missing)[:10])
        )

    rng = random.Random(seed)
    shuffled_names = list(doc_names)
    rng.shuffle(shuffled_names)

    category_totals = Counter()
    bin_totals = Counter()

    for item in metadata.values():
        category_totals.update(item["categories"])
        bin_totals[item["question_bin"]] += 1

    total_category_memberships = sum(category_totals.values())
    category_targets = {
        category: sample_size * count / total_category_memberships
        for category, count in category_totals.items()
    }
    bin_targets = {
        question_bin: sample_size * count / len(doc_names)
        for question_bin, count in bin_totals.items()
    }

    selected = []
    selected_categories = Counter()
    selected_bins = Counter()
    remaining = set(shuffled_names)

    while len(selected) < sample_size:
        best_doc = None
        best_score = float("-inf")

        # Iteration follows seeded order, so ties are reproducible.
        for doc_name in shuffled_names:
            if doc_name not in remaining:
                continue

            item = metadata[doc_name]
            category_scores = [
                max(
                    0.0,
                    category_targets[category]
                    - selected_categories[category],
                ) / max(category_targets[category], 1.0)
                for category in item["categories"]
            ]
            category_score = (
                sum(category_scores) / len(category_scores)
                if category_scores else 0.0
            )

            question_bin = item["question_bin"]
            bin_score = max(
                0.0,
                bin_targets[question_bin] - selected_bins[question_bin],
            ) / max(bin_targets[question_bin], 1.0)

            score = 0.75 * category_score + 0.25 * bin_score
            if score > best_score:
                best_score = score
                best_doc = doc_name

        if best_doc is None:
            raise RuntimeError("Sampling stopped before reaching sample size.")

        selected.append(best_doc)
        remaining.remove(best_doc)
        selected_categories.update(metadata[best_doc]["categories"])
        selected_bins[metadata[best_doc]["question_bin"]] += 1

    return sorted(selected), metadata


def write_sample_manifest(selected_docs, metadata, sample_size, seed, split):
    """Save the selected split documents and sampling metadata."""

    if split not in {"train", "validation"}:
        raise ValueError(f"Unsupported split for sample manifest: {split}")

    output_dir = OUTPUT_ROOT / "sampling"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}_sample_{sample_size}_seed_{seed}.csv"

    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "doc_name",
                "categories",
                "question_count",
                "question_bin",
                "sample_size",
                "seed",
            ],
        )
        writer.writeheader()
        for doc_name in selected_docs:
            item = metadata[doc_name]
            writer.writerow({
                "doc_name": doc_name,
                "categories": ";".join(item["categories"]),
                "question_count": item["question_count"],
                "question_bin": item["question_bin"],
                "sample_size": sample_size,
                "seed": seed,
            })

    return output_path


# ============================================================
# 3. LOAD ORIGINAL RECORDS AND PRESERVE QUESTION IDS
# ============================================================

def load_split_questions(split, assignments):
    """
    Read the ORIGINAL training JSONL.

    Question IDs use original source line numbers, not line
    numbers from the materialized split files.
    """

    questions_by_document = defaultdict(list)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    total_questions = 0

    with TRAIN_FILE.open(encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            record = json.loads(line)

            doc_name = record.get("doc_name")

            if not doc_name:
                raise ValueError(
                    f"Missing doc_name at line {line_number}"
                )

            if doc_name not in assignments:
                raise ValueError(
                    f"Document missing from split manifest: "
                    f"{doc_name}"
                )

            if assignments[doc_name] != split:
                continue

            question_item = {
                "question_id": f"train_{line_number}",
                "record": record,
            }

            questions_by_document[doc_name].append(
                question_item
            )

            total_questions += 1

    expected = EXPECTED_COUNTS[split]

    if len(questions_by_document) != expected["documents"]:
        raise ValueError(
            f"{split}: expected {expected['documents']} "
            f"documents, found {len(questions_by_document)}"
        )

    if total_questions != expected["questions"]:
        raise ValueError(
            f"{split}: expected {expected['questions']} "
            f"questions, found {total_questions}"
        )

    return questions_by_document


# ============================================================
# 4. PDF DOWNLOAD AND CACHE
# ============================================================

def download_pdf(doc_name):

    PDF_DIR.mkdir(parents=True, exist_ok=True)

    pdf_path = PDF_DIR / f"{doc_name}.pdf"
    source_path = PDF_DIR / f"{doc_name}.pdf.source.json"
    temp_path = PDF_DIR / f"{doc_name}.download"

    # Reuse a valid cached PDF.
    if pdf_path.exists():
        try:
            with pymupdf.open(pdf_path) as pdf:
                if pdf.page_count > 0:
                    return pdf_path
        except Exception:
            print("Invalid cached PDF; downloading again:", doc_name)
        pdf_path.unlink()

    # Try the current/default arXiv PDF first. If that exact endpoint returns
    # HTTP 404 (e.g. a withdrawn paper), try the original v1 PDF.
    url_options = [
        (f"https://arxiv.org/pdf/{doc_name}", "default"),
        (f"https://arxiv.org/pdf/{doc_name}v1", "v1"),
    ]

    last_error = None

    for url, version_label in url_options:
        use_next_url = False

        for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
            try:
                print(
                    f"Downloading {doc_name} [{version_label}] "
                    f"(attempt {attempt}/{DOWNLOAD_ATTEMPTS})"
                )

                request = urllib.request.Request(
                    url,
                    headers={"User-Agent": USER_AGENT},
                )

                with urllib.request.urlopen(
                    request,
                    timeout=DOWNLOAD_TIMEOUT,
                ) as response:
                    with temp_path.open("wb") as output:
                        while True:
                            chunk = response.read(1024 * 1024)
                            if not chunk:
                                break
                            output.write(chunk)

                # Validate before moving into the persistent PDF cache.
                with pymupdf.open(temp_path) as pdf:
                    if pdf.page_count <= 0:
                        raise ValueError("Downloaded PDF has no pages")
                    page_count = pdf.page_count

                temp_path.replace(pdf_path)

                source_metadata = {
                    "doc_name": doc_name,
                    "source_url": url,
                    "version_fallback": version_label,
                    "page_count": page_count,
                }
                source_path.write_text(
                    json.dumps(source_metadata, indent=2),
                    encoding="utf-8",
                )

                print("Downloaded PDF pages:", page_count)
                print("PDF source version:", version_label)
                return pdf_path

            except urllib.error.HTTPError as error:
                last_error = error
                print(
                    f"Download attempt {attempt} failed:",
                    repr(error),
                )

                if temp_path.exists():
                    temp_path.unlink()

                # A 404 is not transient: move directly to the next URL.
                if error.code == 404:
                    use_next_url = True
                    break

                if attempt < DOWNLOAD_ATTEMPTS:
                    time.sleep(3 * attempt)

            except Exception as error:
                last_error = error
                print(
                    f"Download attempt {attempt} failed:",
                    repr(error),
                )

                if temp_path.exists():
                    temp_path.unlink()

                if attempt < DOWNLOAD_ATTEMPTS:
                    time.sleep(3 * attempt)

        if use_next_url:
            print(
                f"Default PDF unavailable for {doc_name}; "
                "trying the original v1 PDF."
            )
        elif last_error is not None:
            print(f"Moving to next PDF URL for {doc_name}.")

    raise RuntimeError(
        f"Could not download PDF {doc_name} from default or v1 URL"
    ) from last_error


# ============================================================
# 5. EXTRACT CANDIDATE REGIONS
# ============================================================

def extract_document(doc_name, pdf_path):

    candidates = []

    with pymupdf.open(pdf_path) as pdf:

        page_count = pdf.page_count

        print("PDF page count:", page_count)

        for page_index in range(page_count):

            page_number = page_index + 1

            page = pdf[page_index]

            page_candidates = extract_page_candidates(
                page,
                page_number,
                doc_name,
            )

            width = round(page.rect.width * SCALE)
            height = round(page.rect.height * SCALE)

            valid_count = 0
            invalid_count = 0

            for candidate in page_candidates:

                x0, y0, x1, y1 = candidate["bbox"]

                valid = (
                    0 <= x0 < x1 <= width
                    and 0 <= y0 < y1 <= height
                )

                if valid:

                    candidates.append(candidate)
                    valid_count += 1

                else:

                    invalid_count += 1

                    print(
                        "Invalid candidate skipped:",
                        candidate["candidate_id"],
                        candidate["bbox"],
                        "page size:",
                        (width, height),
                    )

            print(
                f"Page {page_number}/{page_count}: "
                f"{valid_count} valid candidates; "
                f"{invalid_count} invalid candidates"
            )

    # Candidate IDs must be unique within the document.
    candidate_ids = [
        candidate["candidate_id"]
        for candidate in candidates
    ]

    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError(
            f"Duplicate candidate IDs in {doc_name}"
        )

    return candidates, page_count


# ============================================================
# 6. GENERATE QUESTION LABELS
# ============================================================

def create_question_labels(question_items, document_candidates):
    """
    Reuses the existing pilot annotation-matching policy.

    Positive:
        IoU >= POSITIVE_IOU

    Uncertain:
        UNCERTAIN_IOU <= IoU < POSITIVE_IOU

    Unlabelled:
        IoU < UNCERTAIN_IOU

    Candidates on non-evidence pages receive no labels.
    """

    by_page = defaultdict(list)

    for candidate in document_candidates:

        by_page[candidate["page_number"]].append(
            candidate
        )

    labels = []
    question_summaries = []
    coverage_details = []

    for item in question_items:

        record = item["record"]
        question_id = item["question_id"]

        evidence_by_page = defaultdict(list)

        for page_index, page_number in enumerate(
            record["evidence_page"]
        ):

            evidence_by_page[page_number].extend(
                record["bbox"][page_index]
            )

        positive_ids = set()
        uncertain_count = 0
        annotation_best_ious = []

        for page_number, evidence_boxes in evidence_by_page.items():

            page_candidates = by_page.get(
                page_number, []
            )

            # Coverage of each individual evidence annotation.
            for box_index, evidence_box in enumerate(
                evidence_boxes
            ):

                scored = [
                    (
                        calculate_iou(
                            candidate["bbox"],
                            evidence_box,
                        ),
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

            # Label candidates only on evidence pages.
            for candidate in page_candidates:

                max_iou = max(
                    (
                        calculate_iou(
                            candidate["bbox"],
                            box,
                        )
                        for box in evidence_boxes
                    ),
                    default=0.0,
                )

                if max_iou >= POSITIVE_IOU:

                    label = 1
                    status = "positive"

                    positive_ids.add(
                        candidate["candidate_id"]
                    )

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

                    "max_iou": round(max_iou, 8),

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

            "evidence_annotation_count": len(
                annotation_best_ious
            ),

            "annotations_with_positive_candidate": sum(
                detail["covered_at_positive_threshold"]
                for detail in annotation_best_ious
            ),

            "annotations_with_candidate_at_uncertain_threshold": sum(
                detail["covered_at_uncertain_threshold"]
                for detail in annotation_best_ious
            ),

            "positive_candidate_count": len(positive_ids),

            "uncertain_candidate_count": uncertain_count,
        })

    return labels, question_summaries, coverage_details


# ============================================================
# 7. DOCUMENT OUTPUT PATHS
# ============================================================

def get_document_output_paths(split, doc_name):

    document_dir = (
        OUTPUT_ROOT
        / split
        / "documents"
        / doc_name
    )

    return {

        "directory": document_dir,

        "candidates": document_dir / "candidates.jsonl",

        "labels": document_dir / "question_labels.jsonl",

        "questions": document_dir / "questions.jsonl",

        "coverage": document_dir / "annotation_coverage.jsonl",

        "report": document_dir / "document_report.json",
    }


def is_document_complete(paths):

    required = [
        paths["candidates"],
        paths["labels"],
        paths["questions"],
        paths["coverage"],
        paths["report"],
    ]

    if not all(path.exists() for path in required):
        return False

    try:

        report = json.loads(
            paths["report"].read_text(encoding="utf-8")
        )

        return (
            report.get("status") == "success"
            and report.get("candidate_count") >= 0
        )

    except Exception:

        return False


# ============================================================
# 8. PROCESS ONE DOCUMENT
# ============================================================

def process_document(split, doc_name, question_items):

    paths = get_document_output_paths(
        split,
        doc_name,
    )

    paths["directory"].mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 65)
    print("SPLIT:", split.upper())
    print("DOCUMENT:", doc_name)
    print("QUESTIONS:", len(question_items))
    print("=" * 65)

    # Download or reuse PDF.
    pdf_path = download_pdf(doc_name)

    # Extract all candidate regions.
    candidates, page_count = extract_document(
        doc_name,
        pdf_path,
    )

    # Generate labels only after annotation-independent extraction.
    labels, questions, coverage = create_question_labels(
        question_items,
        candidates,
    )

    # Validate question IDs.
    question_ids = [
        question["question_id"]
        for question in questions
    ]

    if len(question_ids) != len(set(question_ids)):
        raise ValueError(
            f"Duplicate question IDs in {doc_name}"
        )

    candidate_ids = {
        candidate["candidate_id"]
        for candidate in candidates
    }

    dangling_labels = [
        row["candidate_id"]
        for row in labels
        if row["candidate_id"] not in candidate_ids
    ]

    if dangling_labels:
        raise ValueError(
            f"Dangling labels in {doc_name}"
        )

    # Candidate types.
    candidate_types = Counter(
        candidate["candidate_type"]
        for candidate in candidates
    )

    allowed_types = {
        "text",
        "paragraph",
        "text_window",
        "text_line_window",
        "image",
        "table",
    }

    if set(candidate_types) - allowed_types:
        raise ValueError(
            f"Unexpected candidate types in {doc_name}"
        )

    # Label status counts.
    label_status_counts = Counter(
        row["label_status"]
        for row in labels
    )

    positive_questions = sum(
        question["positive_candidate_count"] > 0
        for question in questions
    )

    positive_annotations = sum(
        detail["covered_at_positive_threshold"]
        for detail in coverage
    )

    uncertain_annotations = sum(
        detail["covered_at_uncertain_threshold"]
        for detail in coverage
    )

    # Build document report.
    report = {

        "doc_name": doc_name,

        "split": split,

        "status": "success",

        "page_count": page_count,

        "question_count": len(questions),

        "candidate_count": len(candidates),

        "candidate_types": dict(candidate_types),

        "label_record_count": len(labels),

        "label_status_counts": dict(label_status_counts),

        "positive_question_count": positive_questions,

        "evidence_annotation_count": len(coverage),

        "annotations_with_positive_candidate": (
            positive_annotations
        ),

        "annotations_with_uncertain_or_positive_candidate": (
            uncertain_annotations
        ),

        "annotation_coverage_iou_0_50": (
            round(
                positive_annotations / len(coverage),
                4,
            )
            if coverage else None
        ),

        "annotation_coverage_iou_0_10": (
            round(
                uncertain_annotations / len(coverage),
                4,
            )
            if coverage else None
        ),

        "pdf_sha256": sha256_file(pdf_path),

        "question_ids": question_ids,

        "extractor": "region_extractor.py",

        "positive_iou_threshold": POSITIVE_IOU,

        "uncertain_iou_threshold": UNCERTAIN_IOU,
    }

    # Write outputs atomically.
    write_jsonl_atomic(
        paths["candidates"],
        candidates,
    )

    write_jsonl_atomic(
        paths["labels"],
        labels,
    )

    write_jsonl_atomic(
        paths["questions"],
        questions,
    )

    write_jsonl_atomic(
        paths["coverage"],
        coverage,
    )

    # Report is written last.
    # This acts as the completion marker.
    write_json_atomic(
        paths["report"],
        report,
    )

    print("\nDOCUMENT COMPLETED")

    print("Pages:", page_count)
    print("Candidates:", len(candidates))
    print("Questions:", len(questions))
    print("Labels:", len(labels))
    print("Candidate types:", dict(candidate_types))
    print("Label statuses:", dict(label_status_counts))
    print("Questions with positive candidates:", positive_questions)

    return report


# ============================================================
# 9. MAIN EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Build the SciEGQA full candidate corpus."
    )

    parser.add_argument(
        "--split",
        required=True,
        choices=["train", "validation"],
        help="Which document split to process.",
    )

    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process the first N documents alphabetically (legacy behaviour).",
    )
    selection_group.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Select N validation documents using reproducible stratified sampling.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=553,
        help="Random seed for --sample (default: 553).",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least 1.")
    if args.sample is not None and args.sample < 1:
        raise ValueError("--sample must be at least 1.")

    start_time = time.time()

    print("=" * 65)
    print("SciEGQA FULL CORPUS BUILDER")
    print("=" * 65)

    print("Selected split:", args.split)
    print("Document limit:", args.limit or "No limit")
    print("Stratified sample size:", args.sample or "Not used")
    print("Sampling seed:", args.seed)

    # Load document assignments.
    assignments = load_manifest()

    # Load questions with original source-line IDs.
    questions_by_document = load_split_questions(
        args.split,
        assignments,
    )

    doc_names = sorted(questions_by_document)

    if args.sample is not None:
        doc_names, sample_metadata = select_stratified_documents(
            doc_names,
            sample_size=args.sample,
            seed=args.seed,
        )
        sample_manifest_path = write_sample_manifest(
            doc_names,
            sample_metadata,
            sample_size=args.sample,
            seed=args.seed,
            split=args.split,
        )
        print("Sampling method: category + question-count-aware greedy selection")
        print("Sampling seed:", args.seed)
        print("Saved sample manifest:", sample_manifest_path)

        selected_category_counts = Counter()
        selected_question_bins = Counter()
        for doc_name in doc_names:
            selected_category_counts.update(
                sample_metadata[doc_name]["categories"]
            )
            selected_question_bins[
                sample_metadata[doc_name]["question_bin"]
            ] += 1

        print("Selected category memberships:", dict(selected_category_counts))
        print("Selected question-count bands:", dict(selected_question_bins))

    elif args.limit is not None:
        doc_names = doc_names[:args.limit]

    print("\nDocuments selected for this run:", len(doc_names))

    processed = 0
    skipped = 0
    failed = 0

    run_reports = []

    # Process one document at a time.
    for index, doc_name in enumerate(doc_names, start=1):

        paths = get_document_output_paths(
            args.split,
            doc_name,
        )

        print(
            f"\nProgress: {index}/{len(doc_names)}",
            flush=True,
        )

        # Skip documents deliberately excluded from this extraction run.
        if doc_name in SKIP_DOCS:
            print("Manually excluded; skipping:", doc_name, flush=True)
            skipped += 1
            continue

        # Skip documents with complete, valid outputs.
        if is_document_complete(paths):

            print(
                "Already completed; skipping:",
                doc_name,
            )

            skipped += 1
            continue

        try:

            report = process_document(
                args.split,
                doc_name,
                questions_by_document[doc_name],
            )

            run_reports.append(report)
            processed += 1

        except Exception as error:

            failed += 1

            print("\nDOCUMENT FAILED:", doc_name)
            print("Error:", repr(error))

            # Record the failure and continue with the next document.
            print("Continuing to the next document...", flush=True)
            continue

        # Brief pause between PDF requests.
        time.sleep(1)

    elapsed = round(
        time.time() - start_time,
        2,
    )

    print("\n" + "=" * 65)
    print("CORPUS EXTRACTION RUN FINISHED")
    print("=" * 65)

    print("Split:", args.split)
    print("Documents selected:", len(doc_names))
    print("Newly processed:", processed)
    print("Already completed/skipped:", skipped)
    print("Failed:", failed)
    print("Elapsed seconds:", elapsed)

    print(
        "Document outputs:",
        OUTPUT_ROOT / args.split / "documents"
    )

    print("\nThis run did not modify raw datasets or pilot outputs.")


if __name__ == "__main__":
    main()
