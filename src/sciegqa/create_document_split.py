
"""
SciEGQA: Reproducible 80:20 document-level split.

Policy:
1. Identify documents shared by training and benchmark datasets.
2. Exclude overlapping documents from model development.
3. Keep all questions belonging to a document together.
4. Allocate approximately 80% of development documents to training
   and 20% to validation.
5. Balance categories approximately, including multi-category papers.
6. Preserve original JSONL datasets without modification.
7. Save a complete document assignment manifest and audit report.
"""

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data/raw/SciEGQA-Train.jsonl"
BENCHMARK_FILE = ROOT / "data/raw/SciEGQA_Bench.jsonl"

OUTPUT_DIR = ROOT / "metadata/splits"

VALIDATION_RATIO = 0.20
RANDOM_SEED = 553

EXPECTED_TRAIN_DOCUMENTS = 3494
EXPECTED_TRAIN_QUESTIONS = 30780

EXPECTED_BENCHMARK_DOCUMENTS = 80
EXPECTED_BENCHMARK_QUESTIONS = 1623

EXPECTED_OVERLAP_DOCUMENTS = 3
EXPECTED_OVERLAP_TRAIN_QUESTIONS = 10
EXPECTED_OVERLAP_BENCHMARK_QUESTIONS = 66


# ============================================================
# 2. FILE HASH
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# 3. LOAD DOCUMENT METADATA
# ============================================================

def load_document_metadata(path):

    documents = defaultdict(
        lambda: {
            "categories": set(),
            "question_count": 0,
        }
    )

    total_questions = 0

    with path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number} "
                    f"in {path}: {error}"
                )

            doc_name = record.get("doc_name")
            category = record.get("category")

            if not doc_name or not category:
                raise ValueError(
                    f"Missing doc_name/category at line "
                    f"{line_number} in {path}"
                )

            documents[doc_name]["categories"].add(category)

            documents[doc_name]["question_count"] += 1

            total_questions += 1

    return documents, total_questions


# ============================================================
# 4. CATEGORY-AWARE DOCUMENT SPLITTING
# ============================================================

def create_validation_split(documents):

    rng = random.Random(RANDOM_SEED)

    doc_names = sorted(documents)
    rng.shuffle(doc_names)

    total_documents = len(doc_names)

    validation_target = round(
        total_documents * VALIDATION_RATIO
    )

    # Map each category to its documents.
    category_documents = defaultdict(list)

    for doc_name in doc_names:

        for category in documents[doc_name]["categories"]:
            category_documents[category].append(doc_name)

    # Total document count per category.
    category_totals = {
        category: len(names)
        for category, names in category_documents.items()
    }

    # Approximate validation target per category.
    category_targets = {
        category: round(count * VALIDATION_RATIO)
        for category, count in category_totals.items()
    }

    selected = set()
    selected_category_counts = Counter()

    while len(selected) < validation_target:

        deficits = {
            category: max(
                0,
                category_targets[category]
                - selected_category_counts[category]
            )
            for category in category_targets
        }

        available_categories = [
            category
            for category in category_targets
            if deficits[category] > 0
            and any(
                doc not in selected
                for doc in category_documents[category]
            )
        ]

        # If category targets are fulfilled, fill the remaining
        # validation document quota from the remaining documents.
        if not available_categories:

            remaining = [
                doc for doc in doc_names
                if doc not in selected
            ]

            if not remaining:
                break

            chosen = rng.choice(remaining)
            selected.add(chosen)

            for category in documents[chosen]["categories"]:
                selected_category_counts[category] += 1

            continue

        # Choose the category with the largest relative deficit.
        priority_category = max(
            available_categories,
            key=lambda category: (
                deficits[category]
                / max(category_targets[category], 1),
                rng.random(),
            ),
        )

        candidates = [
            doc
            for doc in category_documents[priority_category]
            if doc not in selected
        ]

        # Prefer documents that help fill several category deficits.
        def score_document(doc_name):

            score = 0.0

            for category in documents[doc_name]["categories"]:

                target = category_targets[category]
                deficit = deficits[category]

                if target > 0 and deficit > 0:

                    score += deficit / target

            return score

        scores = {
            doc: score_document(doc)
            for doc in candidates
        }

        best_score = max(scores.values())

        best_candidates = [
            doc
            for doc, score in scores.items()
            if abs(score - best_score) < 1e-12
        ]

        chosen = rng.choice(best_candidates)

        selected.add(chosen)

        for category in documents[chosen]["categories"]:
            selected_category_counts[category] += 1

    if len(selected) != validation_target:

        raise RuntimeError(
            f"Expected {validation_target} validation documents; "
            f"selected {len(selected)}."
        )

    return selected, category_targets


# ============================================================
# 5. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("SciEGQA DOCUMENT-LEVEL SPLIT")
    print("=" * 65)

    # --------------------------------------------------------
    # A. Verify source files
    # --------------------------------------------------------

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    if not BENCHMARK_FILE.exists():
        raise FileNotFoundError(BENCHMARK_FILE)

    # --------------------------------------------------------
    # B. Load training dataset
    # --------------------------------------------------------

    print("\n[1/7] Loading training dataset...")

    train_documents, train_questions = (
        load_document_metadata(TRAIN_FILE)
    )

    print("Training documents:", len(train_documents))
    print("Training questions:", train_questions)

    if len(train_documents) != EXPECTED_TRAIN_DOCUMENTS:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_DOCUMENTS} training "
            f"documents, found {len(train_documents)}."
        )

    if train_questions != EXPECTED_TRAIN_QUESTIONS:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_QUESTIONS} training "
            f"questions, found {train_questions}."
        )

    # --------------------------------------------------------
    # C. Load benchmark dataset
    # --------------------------------------------------------

    print("\n[2/7] Loading benchmark dataset...")

    benchmark_documents, benchmark_questions = (
        load_document_metadata(BENCHMARK_FILE)
    )

    print("Benchmark documents:", len(benchmark_documents))
    print("Benchmark questions:", benchmark_questions)

    if len(benchmark_documents) != EXPECTED_BENCHMARK_DOCUMENTS:
        raise ValueError(
            f"Expected {EXPECTED_BENCHMARK_DOCUMENTS} benchmark "
            f"documents, found {len(benchmark_documents)}."
        )

    if benchmark_questions != EXPECTED_BENCHMARK_QUESTIONS:
        raise ValueError(
            f"Expected {EXPECTED_BENCHMARK_QUESTIONS} benchmark "
            f"questions, found {benchmark_questions}."
        )

    # --------------------------------------------------------
    # D. Identify and exclude document overlap
    # --------------------------------------------------------

    print("\n[3/7] Checking document overlap...")

    train_doc_ids = set(train_documents)
    benchmark_doc_ids = set(benchmark_documents)

    overlap_docs = train_doc_ids & benchmark_doc_ids

    overlap_train_questions = sum(
        train_documents[doc]["question_count"]
        for doc in overlap_docs
    )

    overlap_benchmark_questions = sum(
        benchmark_documents[doc]["question_count"]
        for doc in overlap_docs
    )

    print("Overlapping documents:", len(overlap_docs))
    print("Affected training questions:", overlap_train_questions)
    print("Affected benchmark questions:", overlap_benchmark_questions)

    if len(overlap_docs) != EXPECTED_OVERLAP_DOCUMENTS:
        raise ValueError(
            f"Expected {EXPECTED_OVERLAP_DOCUMENTS} overlapping "
            f"documents, found {len(overlap_docs)}. "
            "Review the dataset overlap before proceeding."
        )

    if overlap_train_questions != EXPECTED_OVERLAP_TRAIN_QUESTIONS:
        raise ValueError(
            "Unexpected number of training questions in "
            "overlapping documents."
        )

    if overlap_benchmark_questions != EXPECTED_OVERLAP_BENCHMARK_QUESTIONS:
        raise ValueError(
            "Unexpected number of benchmark questions in "
            "overlapping documents."
        )

    print("\nExcluded document IDs:")

    for doc in sorted(overlap_docs):
        print(
            f"  {doc}: "
            f"{train_documents[doc]['question_count']} training "
            f"questions, "
            f"{benchmark_documents[doc]['question_count']} "
            f"benchmark questions"
        )

    # --------------------------------------------------------
    # E. Build development pool
    # --------------------------------------------------------

    print("\n[4/7] Preparing development pool...")

    development_documents = {
        doc: info
        for doc, info in train_documents.items()
        if doc not in overlap_docs
    }

    development_questions = sum(
        info["question_count"]
        for info in development_documents.values()
    )

    print(
        "Development documents:",
        len(development_documents)
    )

    print(
        "Development questions:",
        development_questions
    )

    if len(development_documents) != (
        EXPECTED_TRAIN_DOCUMENTS - EXPECTED_OVERLAP_DOCUMENTS
    ):
        raise ValueError("Unexpected development document count.")

    if development_questions != (
        EXPECTED_TRAIN_QUESTIONS - EXPECTED_OVERLAP_TRAIN_QUESTIONS
    ):
        raise ValueError("Unexpected development question count.")

    # --------------------------------------------------------
    # F. Create 80:20 split
    # --------------------------------------------------------

    print("\n[5/7] Creating category-aware 80:20 split...")

    validation_docs, category_targets = (
        create_validation_split(development_documents)
    )

    development_doc_ids = set(development_documents)

    training_docs = development_doc_ids - validation_docs

    # --------------------------------------------------------
    # G. Validate separation
    # --------------------------------------------------------

    print("\n[6/7] Validating split separation...")

    if training_docs & validation_docs:
        raise ValueError("Training-validation document leakage.")

    if training_docs | validation_docs != development_doc_ids:
        raise ValueError("Some development documents are unassigned.")

    if (training_docs | validation_docs) & benchmark_doc_ids:
        raise ValueError("Benchmark document leakage detected.")

    if overlap_docs & (training_docs | validation_docs):
        raise ValueError("Excluded documents entered development split.")

    # --------------------------------------------------------
    # H. Calculate statistics
    # --------------------------------------------------------

    split_stats = {
        "train": {
            "documents": len(training_docs),
            "questions": 0,
            "categories": Counter(),
        },
        "validation": {
            "documents": len(validation_docs),
            "questions": 0,
            "categories": Counter(),
        },
    }

    assignments = []

    for doc in sorted(train_doc_ids):

        info = train_documents[doc]

        if doc in overlap_docs:
            split = "excluded_benchmark_overlap"

        elif doc in validation_docs:
            split = "validation"

        else:
            split = "train"

        assignments.append({
            "doc_name": doc,
            "split": split,
            "categories": sorted(info["categories"]),
            "question_count": info["question_count"],
        })

        if split in ("train", "validation"):

            split_stats[split]["questions"] += (
                info["question_count"]
            )

            split_stats[split]["categories"].update(
                info["categories"]
            )

    # Check every category occurs in both development splits.
    all_categories = {
        category
        for info in development_documents.values()
        for category in info["categories"]
    }

    for split in ("train", "validation"):

        missing = (
            all_categories
            - set(split_stats[split]["categories"])
        )

        if missing:
            raise ValueError(
                f"Categories missing from {split}: {sorted(missing)}"
            )

    # Check question reconciliation.
    assigned_development_questions = (
        split_stats["train"]["questions"]
        + split_stats["validation"]["questions"]
    )

    if assigned_development_questions != development_questions:
        raise ValueError("Development question counts do not reconcile.")

    # --------------------------------------------------------
    # I. Save manifest and report
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = (
        OUTPUT_DIR / "document_split_manifest.csv"
    )

    report_path = (
        OUTPUT_DIR / "document_split_report.json"
    )

    # CSV manifest includes all original training documents.
    # Excluded papers are explicitly marked.
    temp_csv = manifest_path.with_suffix(".csv.tmp")

    with temp_csv.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "doc_name",
                "split",
                "categories",
                "question_count",
            ],
        )

        writer.writeheader()

        for row in assignments:

            writer.writerow({
                "doc_name": row["doc_name"],
                "split": row["split"],
                "categories": ";".join(row["categories"]),
                "question_count": row["question_count"],
            })

    temp_csv.replace(manifest_path)

    # Detailed audit report.
    report = {

        "dataset": "SciEGQA",

        "split_method": "document_level_greedy_multilabel",

        "validation_ratio": VALIDATION_RATIO,

        "random_seed": RANDOM_SEED,

        "original_training_documents": len(train_documents),

        "original_training_questions": train_questions,

        "overlap_documents": len(overlap_docs),

        "excluded_document_ids": sorted(overlap_docs),

        "excluded_training_questions": overlap_train_questions,

        "excluded_benchmark_questions": overlap_benchmark_questions,

        "development_documents": len(development_documents),

        "development_questions": development_questions,

        "training_documents": split_stats["train"]["documents"],

        "validation_documents": split_stats["validation"]["documents"],

        "training_questions": split_stats["train"]["questions"],

        "validation_questions": split_stats["validation"]["questions"],

        "benchmark_documents": len(benchmark_documents),

        "benchmark_questions": benchmark_questions,

        "benchmark_overlap_with_development": 0,

        "training_validation_document_overlap": 0,

        "category_targets": category_targets,

        "category_distribution": {
            split: dict(
                sorted(stats["categories"].items())
            )
            for split, stats in split_stats.items()
        },

        "source_sha256": sha256_file(TRAIN_FILE),

        "benchmark_sha256": sha256_file(BENCHMARK_FILE),

        "manifest_document_count": len(assignments),

        "question_count_reconciled": True,

        "original_datasets_modified": False,
    }

    temp_report = report_path.with_suffix(".json.tmp")

    temp_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    temp_report.replace(report_path)

    # --------------------------------------------------------
    # J. Print final results
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("DOCUMENT SPLIT CREATED SUCCESSFULLY")
    print("=" * 65)

    print("\nDOCUMENT COUNTS")

    print("Original training documents:", len(train_documents))
    print("Excluded overlapping documents:", len(overlap_docs))
    print("Development documents:", len(development_documents))
    print("Training documents:", split_stats["train"]["documents"])
    print("Validation documents:", split_stats["validation"]["documents"])
    print("Benchmark documents:", len(benchmark_documents))

    print("\nQUESTION COUNTS")

    print("Original training questions:", train_questions)
    print("Excluded training questions:", overlap_train_questions)
    print("Development questions:", development_questions)
    print("Training questions:", split_stats["train"]["questions"])
    print("Validation questions:", split_stats["validation"]["questions"])
    print("Benchmark questions:", benchmark_questions)

    print("\nCATEGORY DISTRIBUTION")

    for split in ("train", "validation"):

        print(f"\n{split.upper()}")

        for category, count in sorted(
            split_stats[split]["categories"].items()
        ):
            print(f"  {category}: {count}")

    print("\nVALIDATION CHECKS")

    print("Training-validation overlap: 0")
    print("Development-benchmark overlap: 0")
    print("Excluded documents in development: 0")
    print("Question counts reconciled: YES")
    print("Original datasets modified: NO")

    print("\nOUTPUT FILES")

    print("Manifest:", manifest_path)
    print("Report:", report_path)

    print("\n" + "=" * 65)


if __name__ == "__main__":
    main()
