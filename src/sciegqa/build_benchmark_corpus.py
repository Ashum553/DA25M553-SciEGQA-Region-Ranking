import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_full_corpus as builder

BENCHMARK_FILE = ROOT / "data/raw/SciEGQA_Bench.jsonl"
BENCHMARK_ROOT = ROOT / "data/processed/benchmark_corpus"

EXPECTED_COUNT = 1623
EXPECTED_DOCS = 80
EXPECTED_SHA256 = (
    "338b701830495b984acca753e5b5065b35a7566c308f2d5c81f76b8401a3053f"
)


def load_benchmark():
    digest = hashlib.sha256(BENCHMARK_FILE.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError("Benchmark SHA256 mismatch. Stopping.")

    grouped = defaultdict(list)
    total = 0

    with BENCHMARK_FILE.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            doc = record["doc_name"]

            grouped[doc].append({
                "question_id": f"benchmark_{line_number}",
                "record": record,
            })
            total += 1

    if total != EXPECTED_COUNT or len(grouped) != EXPECTED_DOCS:
        raise ValueError(
            f"Unexpected benchmark size: {total} questions, "
            f"{len(grouped)} documents."
        )

    return grouped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least 1")

    # Isolate benchmark PDFs and extracted outputs.
    builder.OUTPUT_ROOT = BENCHMARK_ROOT
    builder.PDF_DIR = BENCHMARK_ROOT / "pdfs"

    grouped = load_benchmark()
    documents = sorted(grouped)

    if args.limit:
        documents = documents[:args.limit]

    print("Benchmark questions:", sum(len(v) for v in grouped.values()))
    print("Benchmark documents:", len(grouped))
    print("Documents selected:", len(documents))
    print("Output:", BENCHMARK_ROOT)

    completed = 0
    skipped = 0
    failed = []

    for index, doc in enumerate(documents, start=1):
        print(f"\n[{index}/{len(documents)}] {doc}", flush=True)

        paths = builder.get_document_output_paths("benchmark", doc)

        if builder.is_document_complete(paths):
            print("Already completed; skipping.")
            skipped += 1
            continue

        try:
            builder.process_document("benchmark", doc, grouped[doc])
            completed += 1
        except Exception as exc:
            print("FAILED:", doc, repr(exc))
            failed.append({"doc_name": doc, "error": repr(exc)})

    report = {
        "benchmark_sha256": EXPECTED_SHA256,
        "expected_documents": EXPECTED_DOCS,
        "expected_questions": EXPECTED_COUNT,
        "selected_documents": len(documents),
        "newly_completed": completed,
        "already_completed": skipped,
        "failed": failed,
    }

    builder.write_json_atomic(
        BENCHMARK_ROOT / "benchmark_build_report.json",
        report,
    )

    print("\n===== BENCHMARK BUILD SUMMARY =====")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
