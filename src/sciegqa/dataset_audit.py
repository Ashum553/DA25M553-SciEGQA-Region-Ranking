
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"

FILES = {
    "train": DATA_DIR / "SciEGQA-Train.jsonl",
    "benchmark": DATA_DIR / "SciEGQA_Bench.jsonl",
}


def audit_file(name, path):
    print("\n" + "=" * 65)
    print(f"DATASET: {name.upper()}")
    print("=" * 65)

    if not path.exists():
        print("ERROR: File not found:", path)
        return

    print("File size:", round(path.stat().st_size / (1024 * 1024), 2), "MB")

    total = 0
    categories = Counter()
    region_types = Counter()
    documents = set()
    page_counts = Counter()
    missing_fields = Counter()
    invalid_boxes = 0

    required = {
        "query", "answer", "doc_name",
        "evidence_page", "bbox", "rel_bbox",
        "category", "subimg_type"
    }

    first_record = None

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                print("JSON ERROR at line:", line_number, e)
                continue

            total += 1

            if first_record is None:
                first_record = record

            missing_fields.update(required - set(record.keys()))

            categories[record.get("category", "unknown")] += 1
            documents.add(record.get("doc_name", "unknown"))

            pages = record.get("evidence_page", [])
            page_counts[len(pages)] += 1

            for page_boxes in record.get("bbox", []):
                for box in page_boxes:
                    if not (
                        isinstance(box, list)
                        and len(box) == 4
                        and box[2] > box[0]
                        and box[3] > box[1]
                    ):
                        invalid_boxes += 1

            for page_types in record.get("subimg_type", []):
                for region_type in page_types:
                    region_types[str(region_type)] += 1

    print("\nTotal records:", total)
    print("Unique documents:", len(documents))
    print("Categories:", categories)
    print("Evidence pages per question:", page_counts)
    print("Region types:", region_types)
    print("Missing fields:", missing_fields)
    print("Invalid bounding boxes:", invalid_boxes)

    if first_record:
        print("\nFIRST RECORD - COMPLETE STRUCTURE")
        print(json.dumps(first_record, indent=2, ensure_ascii=False))

        print("\nFIELD TYPES")
        for key, value in first_record.items():
            print(f"{key}: {type(value).__name__}")


if __name__ == "__main__":
    for name, path in FILES.items():
        audit_file(name, path)
