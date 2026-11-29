
import json
import hashlib
from pathlib import Path

import fitz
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
    """Calculate Intersection over Union of two boxes."""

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


def extract_page_candidates(page, page_number, doc_name):
    candidates = []

    # 1. Extract text blocks.
    blocks = page.get_text("dict")["blocks"]

    for block in blocks:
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

        box = [
            round(value * SCALE)
            for value in block["bbox"]
        ]

        candidates.append({
            "candidate_id": stable_id(
                doc_name, page_number, box, "text"
            ),
            "doc_name": doc_name,
            "page_number": page_number,
            "candidate_type": "text",
            "bbox": box,
            "text": text,
        })

    # 2. Extract embedded PDF image locations.
    for image_info in page.get_images(full=True):
        xref = image_info[0]

        for rect in page.get_image_rects(xref):
            box = [
                round(rect.x0 * SCALE),
                round(rect.y0 * SCALE),
                round(rect.x1 * SCALE),
                round(rect.y1 * SCALE),
            ]

            candidates.append({
                "candidate_id": stable_id(
                    doc_name, page_number, box, "image"
                ),
                "doc_name": doc_name,
                "page_number": page_number,
                "candidate_type": "image",
                "bbox": box,
                "text": "",
            })

    # 3. Attempt table detection if supported.
    try:
        tables = page.find_tables()

        for table in tables.tables:
            rect = table.bbox

            box = [
                round(rect[0] * SCALE),
                round(rect[1] * SCALE),
                round(rect[2] * SCALE),
                round(rect[3] * SCALE),
            ]

            table_text = table.extract()
            text = " ".join(
                str(cell)
                for row in table_text
                for cell in row
                if cell is not None
            )

            candidates.append({
                "candidate_id": stable_id(
                    doc_name, page_number, box, "table"
                ),
                "doc_name": doc_name,
                "page_number": page_number,
                "candidate_type": "table",
                "bbox": box,
                "text": text,
            })

    except (AttributeError, Exception) as error:
        print("Table extraction unavailable:", error)

    return candidates


def build_sample():
    record = load_first_record()

    doc_name = record["doc_name"]
    category = record["category"]

    pdf_path = (
        ROOT / "data/samples/alignment" /
        f"{doc_name}.pdf"
    )

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}. "
            "Run inspect_annotation_alignment.py first."
        )

    pdf = fitz.open(pdf_path)

    all_candidates = []

    for page_idx, page_number in enumerate(
        record["evidence_page"]
    ):
        page = pdf[page_number - 1]

        pix = page.get_pixmap(
            matrix=fitz.Matrix(SCALE, SCALE),
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        # Candidate extraction.
        candidates = extract_page_candidates(
            page, page_number, doc_name
        )

        # Read the actual ground-truth boxes.
        evidence_boxes = record["bbox"][page_idx]

        # Add annotated evidence boxes as explicit candidates.
        # This ensures that the known positive crop is represented.
        for box in evidence_boxes:
            box = [int(v) for v in box]

            candidates.append({
                "candidate_id": stable_id(
                    doc_name, page_number, box, "annotated"
                ),
                "doc_name": doc_name,
                "page_number": page_number,
                "candidate_type": "annotated_evidence",
                "bbox": box,
                "text": "",
            })

        for candidate in candidates:
            box = candidate["bbox"]

            # Discard boxes outside page dimensions.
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

            # Extract candidate crop.
            crop = image.crop(tuple(box))

            crop_name = candidate["candidate_id"] + ".png"
            crop_path = CROP_DIR / crop_name
            crop.save(crop_path)

            candidate.update({
                "question": record["query"],
                "answer": record["answer"],
                "category": category,
                "bbox": box,
                "max_iou": round(max_iou, 4),
                "label": label,
                "label_status": status,
                "image_path": str(
                    crop_path.relative_to(ROOT)
                ),
            })

            all_candidates.append(candidate)

    pdf.close()

    output_file = OUTPUT_DIR / "sample_candidates.jsonl"

    with open(output_file, "w", encoding="utf-8") as f:
        for candidate in all_candidates:
            f.write(json.dumps(candidate) + "\n")

    from collections import Counter

    print("\nCandidate extraction completed")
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
    print("Output:", output_file)


if __name__ == "__main__":
    build_sample()
