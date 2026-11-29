
import json
import hashlib
from pathlib import Path
from collections import Counter

import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data/raw/SciEGQA-Train.jsonl"
OUTPUT_DIR = ROOT / "data/samples/regions"
CROP_DIR = OUTPUT_DIR / "crops"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CROP_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300
SCALE = DPI / 72
POSITIVE_IOU = 0.50
UNCERTAIN_IOU = 0.10


def calculate_iou(a, b):
    """Calculate Intersection over Union for two pixel-coordinate boxes."""

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def stable_id(doc, page, box, kind):
    value = f"{doc}_{page}_{kind}_{box}"
    return hashlib.md5(value.encode()).hexdigest()[:12]


def load_first_record():
    with open(TRAIN_FILE, "r", encoding="utf-8") as f:
        return json.loads(next(f))


def add_candidate(candidates, doc_name, page_number, kind, box, text=""):
    """Add a candidate, avoiding exact duplicates of the same type."""

    candidate_id = stable_id(doc_name, page_number, box, kind)

    if any(c["candidate_id"] == candidate_id for c in candidates):
        return

    candidates.append({
        "candidate_id": candidate_id,
        "doc_name": doc_name,
        "page_number": page_number,
        "candidate_type": kind,
        "bbox": box,
        "text": text,
    })


def extract_page_candidates(page, page_number, doc_name):
    candidates = []

    # 1. Extract text blocks.
    page_dict = page.get_text("dict")

    for block in page_dict["blocks"]:
        if block.get("type") != 0:
            continue

        lines = block.get("lines", [])
        text = " ".join(
            span.get("text", "")
            for line in lines
            for span in line.get("spans", [])
        ).strip()

        if not text:
            continue

        box = [round(value * SCALE) for value in block["bbox"]]

        add_candidate(
            candidates, doc_name, page_number, "text", box, text
        )

    # 2. Extract embedded PDF image locations.
    seen_images = set()

    for image_info in page.get_images(full=True):
        xref = image_info[0]

        for rect in page.get_image_rects(xref):
            box = [
                round(rect.x0 * SCALE),
                round(rect.y0 * SCALE),
                round(rect.x1 * SCALE),
                round(rect.y1 * SCALE),
            ]

            key = tuple(box)
            if key in seen_images:
                continue
            seen_images.add(key)

            add_candidate(
                candidates, doc_name, page_number, "image", box
            )

    # 3. Attempt table detection.
    try:
        table_finder = page.find_tables()

        for table in table_finder.tables:
            rect = table.bbox

            box = [
                round(rect[0] * SCALE),
                round(rect[1] * SCALE),
                round(rect[2] * SCALE),
                round(rect[3] * SCALE),
            ]

            rows = table.extract() or []
            table_text = " ".join(
                str(cell)
                for row in rows
                for cell in row
                if cell is not None
            )

            add_candidate(
                candidates, doc_name, page_number,
                "table", box, table_text
            )

    except Exception as error:
        print(
            f"Table extraction unavailable on page {page_number}: "
            f"{type(error).__name__}: {error}"
        )

    return candidates


def build_sample():
    record = load_first_record()

    doc_name = record["doc_name"]
    category = record["category"]

    pdf_path = (
        ROOT / "data/samples/alignment" / f"{doc_name}.pdf"
    )

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}. "
            "Run inspect_annotation_alignment.py first."
        )

    pdf = pymupdf.open(pdf_path)

    all_candidates = []
    annotation_records = []

    for page_idx, page_number in enumerate(record["evidence_page"]):
        page = pdf[page_number - 1]

        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(SCALE, SCALE),
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        # Extract candidates from the PDF only.
        candidates = extract_page_candidates(
            page, page_number, doc_name
        )

        # Keep ground-truth boxes separate from candidate generation.
        evidence_boxes = [
            [int(v) for v in box]
            for box in record["bbox"][page_idx]
        ]

        annotation_records.append({
            "doc_name": doc_name,
            "page_number": page_number,
            "question": record["query"],
            "answer": record["answer"],
            "evidence_boxes": evidence_boxes,
        })

        for candidate in candidates:
            box = candidate["bbox"]

            # Reject boxes outside the rendered page.
            if not (
                0 <= box[0] < box[2] <= image.width
                and 0 <= box[1] < box[3] <= image.height
            ):
                continue

            ious = [
                calculate_iou(box, evidence)
                for evidence in evidence_boxes
            ]
            max_iou = max(ious, default=0.0)

            if max_iou >= POSITIVE_IOU:
                label = 1
                status = "positive"
            elif max_iou < UNCERTAIN_IOU:
                label = None
                status = "unlabelled"
            else:
                label = None
                status = "uncertain"

            crop = image.crop(tuple(box))
            crop_name = candidate["candidate_id"] + ".png"
            crop_path = CROP_DIR / crop_name
            crop.save(crop_path)

            candidate.update({
                "question": record["query"],
                "answer": record["answer"],
                "category": category,
                "max_iou": round(max_iou, 4),
                "label": label,
                "label_status": status,
                "image_path": str(crop_path.relative_to(ROOT)),
            })

            all_candidates.append(candidate)

    pdf.close()

    candidates_file = OUTPUT_DIR / "sample_candidates.jsonl"
    with open(candidates_file, "w", encoding="utf-8") as f:
        for candidate in all_candidates:
            f.write(json.dumps(candidate) + "\n")

    annotations_file = OUTPUT_DIR / "sample_annotations.json"
    with open(annotations_file, "w", encoding="utf-8") as f:
        json.dump(annotation_records, f, indent=2)

    print("\nLeakage-free candidate extraction completed")
    print("Document:", doc_name)
    print("Total candidates:", len(all_candidates))
    print(
        "Candidate types:",
        Counter(c["candidate_type"] for c in all_candidates)
    )
    print(
        "Label status:",
        Counter(c["label_status"] for c in all_candidates)
    )
    print("Candidate file:", candidates_file)
    print("Annotation file:", annotations_file)


if __name__ == "__main__":
    build_sample()
