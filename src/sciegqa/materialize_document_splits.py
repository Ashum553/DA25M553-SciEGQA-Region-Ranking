
"""
Materialize SciEGQA training, validation and excluded JSONL files.

Uses the verified document_split_manifest.csv.
Preserves original records and does not modify raw datasets.
"""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


# ---------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

SOURCE_FILE = ROOT / "data/raw/SciEGQA-Train.jsonl"

MANIFEST_FILE = (
    ROOT / "metadata/splits/document_split_manifest.csv"
)

OUTPUT_DIR = ROOT / "data/processed/splits"

EXPECTED_COUNTS = {
    "train": {
        "documents": 2793,
        "questions": 23719,
    },
    "validation": {
        "documents": 698,
        "questions": 7051,
    },
    "excluded_benchmark_overlap": {
        "documents": 3,
        "questions": 10,
    },
}


# ---------------------------------------------------------
# 2. HASH FUNCTION
# ---------------------------------------------------------

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ---------------------------------------------------------
# 3. LOAD MANIFEST
# ---------------------------------------------------------

def load_manifest():

    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(MANIFEST_FILE)

    assignments = {}

    with MANIFEST_FILE.open(
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "doc_name",
            "split",
            "categories",
            "question_count",
        }

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                "Manifest is missing required columns."
            )

        for row in reader:

            doc_name = row["doc_name"]
            split = row["split"]

            if not doc_name:
                raise ValueError(
                    "Manifest contains an empty document ID."
                )

            if doc_name in assignments:
                raise ValueError(
                    f"Duplicate document assignment: {doc_name}"
                )

            if split not in EXPECTED_COUNTS:
                raise ValueError(
                    f"Unexpected split name: {split}"
                )

            assignments[doc_name] = split

    if len(assignments) != 3494:
        raise ValueError(
            f"Expected 3494 manifest documents, "
            f"found {len(assignments)}."
        )

    return assignments


# ---------------------------------------------------------
# 4. MATERIALIZE DATASETS
# ---------------------------------------------------------

def main():

    print("=" * 60)
    print("SciEGQA JSONL SPLIT MATERIALIZATION")
    print("=" * 60)

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(SOURCE_FILE)

    assignments = load_manifest()

    print("\nManifest documents:", len(assignments))

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_names = {
        "train": "train.jsonl",
        "validation": "validation.jsonl",
        "excluded_benchmark_overlap": (
            "excluded_benchmark_overlap.jsonl"
        ),
    }

    output_paths = {
        split: OUTPUT_DIR / filename
        for split, filename in output_names.items()
    }

    temporary_paths = {
        split: path.with_suffix(path.suffix + ".tmp")
        for split, path in output_paths.items()
    }

    question_counts = Counter()
    document_questions = {
        split: Counter()
        for split in EXPECTED_COUNTS
    }

    seen_documents = set()
    total_records = 0

    try:

        # Open all temporary files.
        with (
            temporary_paths["train"].open(
                "w", encoding="utf-8"
            ) as train_file,
            temporary_paths["validation"].open(
                "w", encoding="utf-8"
            ) as validation_file,
            temporary_paths["excluded_benchmark_overlap"].open(
                "w", encoding="utf-8"
            ) as excluded_file,
        ):

            output_handles = {
                "train": train_file,
                "validation": validation_file,
                "excluded_benchmark_overlap": excluded_file,
            }

            # Read the original dataset once.
            with SOURCE_FILE.open(
                "r", encoding="utf-8"
            ) as source:

                for line_number, line in enumerate(
                    source, start=1
                ):

                    if not line.strip():
                        continue

                    try:
                        record = json.loads(line)

                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"Invalid JSON at source line "
                            f"{line_number}: {error}"
                        )

                    doc_name = record.get("doc_name")

                    if not doc_name:
                        raise ValueError(
                            f"Missing doc_name at line {line_number}"
                        )

                    if doc_name not in assignments:
                        raise ValueError(
                            f"Document missing from manifest: "
                            f"{doc_name}"
                        )

                    split = assignments[doc_name]

                    output_handles[split].write(
                        json.dumps(
                            record,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    question_counts[split] += 1
                    document_questions[split][doc_name] += 1

                    seen_documents.add(doc_name)
                    total_records += 1

        # -------------------------------------------------
        # 5. VALIDATE OUTPUT COUNTS
        # -------------------------------------------------

        print("\nValidating generated datasets...")

        if seen_documents != set(assignments):
            missing = set(assignments) - seen_documents

            raise ValueError(
                f"Documents missing from source processing: "
                f"{sorted(missing)[:10]}"
            )

        if total_records != 30780:
            raise ValueError(
                f"Expected 30780 source records, "
                f"processed {total_records}."
            )

        for split, expected in EXPECTED_COUNTS.items():

            actual_documents = len(document_questions[split])
            actual_questions = question_counts[split]

            if actual_documents != expected["documents"]:
                raise ValueError(
                    f"{split}: expected "
                    f"{expected['documents']} documents, "
                    f"found {actual_documents}."
                )

            if actual_questions != expected["questions"]:
                raise ValueError(
                    f"{split}: expected "
                    f"{expected['questions']} questions, "
                    f"found {actual_questions}."
                )

        # Check document separation.
        train_docs = set(document_questions["train"])
        validation_docs = set(document_questions["validation"])
        excluded_docs = set(
            document_questions["excluded_benchmark_overlap"]
        )

        if train_docs & validation_docs:
            raise ValueError("Training-validation overlap.")

        if train_docs & excluded_docs:
            raise ValueError("Training-excluded overlap.")

        if validation_docs & excluded_docs:
            raise ValueError("Validation-excluded overlap.")

        # -------------------------------------------------
        # 6. FINALIZE OUTPUT FILES
        # -------------------------------------------------

        for split in output_paths:
            temporary_paths[split].replace(output_paths[split])

        # -------------------------------------------------
        # 7. PRINT REPORT
        # -------------------------------------------------

        print("\n" + "=" * 60)
        print("JSONL DATASETS CREATED SUCCESSFULLY")
        print("=" * 60)

        print("\nDATASET SUMMARY")

        for split, expected in EXPECTED_COUNTS.items():

            print(f"\n{split.upper()}")

            print(
                "Documents:",
                len(document_questions[split])
            )

            print(
                "Questions:",
                question_counts[split]
            )

            print(
                "File:",
                output_paths[split]
            )

        print("\nVALIDATION CHECKS")

        print("Source records processed:", total_records)
        print("Manifest documents accounted for:", len(seen_documents))
        print("Training-validation overlap: 0")
        print("Training-excluded overlap: 0")
        print("Validation-excluded overlap: 0")
        print("Question counts reconciled: YES")
        print("Original raw dataset modified: NO")

        print("\nSOURCE SHA256:")
        print(sha256_file(SOURCE_FILE))

        print("\n" + "=" * 60)

    except Exception:

        # Remove incomplete temporary files.
        for path in temporary_paths.values():
            if path.exists():
                path.unlink()

        raise


if __name__ == "__main__":
    main()
