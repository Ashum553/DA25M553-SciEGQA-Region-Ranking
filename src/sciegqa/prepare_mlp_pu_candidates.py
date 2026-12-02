
#!/usr/bin/env python3
"""
Prepare Positive-Unlabelled (PU) candidate files for MLP training.

Input:
    data/processed/stage1_10pct_shortlists/{train,validation}/
        topk_candidates.jsonl

Output:
    data/processed/mlp_pu_candidates_10pct/{train,validation}/
        candidates.jsonl
        summary.json

Policy:
    positive  -> pu_target=1, pu_status=positive, is_supervised=True
    unlabelled -> pu_target=None, pu_status=unlabelled, is_supervised=False
    uncertain -> pu_target=None, pu_status=unlabelled, is_supervised=False
    missing    -> pu_target=None, pu_status=unlabelled, is_supervised=False
"""

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_ROOT = ROOT / "data/processed/stage1_10pct_shortlists"
OUTPUT_ROOT = ROOT / "data/processed/mlp_pu_candidates_10pct"

SPLITS = ("train", "validation")

ALLOWED_STATUSES = {
    "positive",
    "unlabelled",
    "uncertain",
    "missing",
}


def read_jsonl(path):
    records = []

    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}, line {line_number}"
                ) from exc

    return records


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(path.suffix + ".tmp")

    with temp_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False))
            f.write("\n")

    temp_path.replace(path)


def prepare_record(record):
    record = dict(record)

    status = str(record.get("label_status", "missing")).lower()
    label = record.get("label")

    if status not in ALLOWED_STATUSES:
        raise ValueError(
            f"Unexpected label status: {status}, "
            f"candidate={record.get('candidate_id')}"
        )

    if status == "positive":
        if label != 1:
            raise ValueError(
                f"Positive candidate without label=1: "
                f"{record.get('candidate_id')}"
            )

        record["pu_target"] = 1
        record["pu_status"] = "positive"
        record["is_supervised"] = True

    else:
        if label is not None:
            raise ValueError(
                f"Non-positive candidate has a label: "
                f"{record.get('candidate_id')}"
            )

        record["pu_target"] = None
        record["pu_status"] = "unlabelled"
        record["is_supervised"] = False

    return record


def prepare_split(split, overwrite=False):
    input_path = (
        INPUT_ROOT / split / "topk_candidates.jsonl"
    )

    output_dir = OUTPUT_ROOT / split
    output_path = output_dir / "candidates.jsonl"
    summary_path = output_dir / "summary.json"

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    if not overwrite and (output_path.exists() or summary_path.exists()):
        raise FileExistsError(
            f"Output already exists for {split}: {output_dir}\n"
            "Use --overwrite only after backing up existing outputs."
        )

    print(f"\nPreparing {split}...")

    original_records = read_jsonl(input_path)

    records = []
    label_counts = Counter()
    seen = set()

    for original in original_records:
        key = (
            original["doc_name"],
            str(original["question_id"]),
            original["candidate_id"],
        )

        if key in seen:
            raise ValueError(f"Duplicate candidate: {key}")

        seen.add(key)

        record = prepare_record(original)
        records.append(record)

        label_counts[
            str(original.get("label_status", "missing")).lower()
        ] += 1

    total_candidates = len(records)

    questions = {
        (r["doc_name"], str(r["question_id"]))
        for r in records
    }

    positive_questions = {
        (r["doc_name"], str(r["question_id"]))
        for r in records
        if r["pu_target"] == 1
    }

    positive_candidates = sum(
        r["pu_target"] == 1 for r in records
    )

    summary = {
        "split": split,
        "total_candidates": total_candidates,
        "total_questions": len(questions),
        "positive_candidates": positive_candidates,
        "positive_questions": len(positive_questions),
        "questions_without_positive": (
            len(questions) - len(positive_questions)
        ),
        "original_label_status_counts": dict(label_counts),
        "label_policy": {
            "positive": 1,
            "unlabelled": None,
            "uncertain": None,
            "missing": None,
        },
        "unlabelled_pool_candidates": (
            total_candidates - positive_candidates
        ),
    }

    write_jsonl(output_path, records)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print(f"Output: {output_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output files.",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("PREPARING MLP PU CANDIDATES")
    print("=" * 65)

    for split in SPLITS:
        prepare_split(split, overwrite=args.overwrite)

    print("\nSUCCESS: PU candidate preparation completed.")


if __name__ == "__main__":
    main()
