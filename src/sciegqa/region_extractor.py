
import json
import hashlib
from pathlib import Path
from collections import Counter

import pymupdf
from PIL import Image


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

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

# Layout-based table detection settings.
MAX_RULE_HEIGHT = 1.0
MIN_RULE_WIDTH = 20.0
RULE_Y_TOLERANCE = 1.0
MIN_RULE_GAP = 20.0
MAX_RULE_GAP = 100.0
MIN_X_OVERLAP_RATIO = 0.70

# Duplicate threshold between native and layout table candidates.
TABLE_DUPLICATE_IOU = 0.50


# ============================================================
# 2. BOUNDING BOX UTILITIES
# ============================================================

def calculate_iou(a, b):
    """
    Calculate Intersection over Union (IoU).

    Both boxes must use the same coordinate system.

    Box format:
    [x0, y0, x1, y1]
    """

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])

    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area_a = (
        max(0, a[2] - a[0]) *
        max(0, a[3] - a[1])
    )

    area_b = (
        max(0, b[2] - b[0]) *
        max(0, b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def stable_id(doc, page, box, kind):
    """Generate a deterministic candidate ID."""

    value = f"{doc}_{page}_{kind}_{box}"

    return hashlib.md5(
        value.encode("utf-8")
    ).hexdigest()[:12]


def is_valid_box(box, width, height):
    """Check whether a pixel-coordinate box is inside the page."""

    return (
        len(box) == 4
        and 0 <= box[0] < box[2] <= width
        and 0 <= box[1] < box[3] <= height
    )


# ============================================================
# 3. CANDIDATE MANAGEMENT
# ============================================================

def add_candidate(
    candidates,
    doc_name,
    page_number,
    kind,
    box,
    text=""
):
    """
    Add a candidate while avoiding exact duplicates
    of the same type and bounding box.
    """

    candidate_id = stable_id(
        doc_name,
        page_number,
        box,
        kind
    )

    if any(
        c["candidate_id"] == candidate_id
        for c in candidates
    ):
        return

    candidates.append({
        "candidate_id": candidate_id,
        "doc_name": doc_name,
        "page_number": page_number,
        "candidate_type": kind,
        "bbox": box,
        "text": text,
    })


# ============================================================
# 4. TEXT REGION EXTRACTION
# ============================================================

def extract_text_candidates(page, page_number, doc_name):
    """Extract text blocks from a PDF page."""

    candidates = []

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

        add_candidate(
            candidates,
            doc_name,
            page_number,
            "text",
            box,
            text
        )

    return candidates


# ============================================================
# 5. IMAGE REGION EXTRACTION
# ============================================================

def extract_image_candidates(page, page_number, doc_name):
    """Extract embedded PDF image placements."""

    candidates = []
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
                candidates,
                doc_name,
                page_number,
                "image",
                box,
                ""
            )

    return candidates


# ============================================================
# 6. NATIVE TABLE EXTRACTION
# ============================================================

def extract_native_tables(page, page_number, doc_name):
    """
    Extract tables using PyMuPDF's native table detector.

    Returns:
        candidates: table candidates in pixel coordinates
        native_boxes: table boxes in PDF-point coordinates
    """

    candidates = []
    native_boxes = []

    try:
        table_finder = page.find_tables()

        for table in table_finder.tables:

            rect = table.bbox

            native_box = list(rect)
            native_boxes.append(native_box)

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
                candidates,
                doc_name,
                page_number,
                "table",
                box,
                table_text
            )

    except Exception as error:

        print(
            f"Native table extraction unavailable "
            f"on page {page_number}: "
            f"{type(error).__name__}: {error}"
        )

    return candidates, native_boxes


# ============================================================
# 7. LAYOUT-BASED TABLE EXTRACTION
# ============================================================

def extract_horizontal_rectangles(page):
    """
    Identify thin rectangular PDF drawing elements
    that may represent horizontal table rules.
    """

    rules = []

    for drawing in page.get_drawings():

        for item in drawing["items"]:

            if item[0] != "re":
                continue

            rect = item[1]

            width = rect.width
            height = rect.height

            if (
                width >= MIN_RULE_WIDTH
                and 0 < height <= MAX_RULE_HEIGHT
            ):

                rules.append({
                    "x0": rect.x0,
                    "x1": rect.x1,
                    "y": (rect.y0 + rect.y1) / 2,
                })

    return rules


def merge_adjacent_rules(rules):
    """
    Merge adjacent thin rectangles located
    approximately on the same horizontal line.
    """

    rules = sorted(
        rules,
        key=lambda r: (r["y"], r["x0"])
    )

    merged = []

    for rule in rules:

        match = None

        for group in reversed(merged):

            if (
                abs(group["y"] - rule["y"])
                <= RULE_Y_TOLERANCE
            ):

                if (
                    rule["x0"] <= group["x1"] + 1.0
                    and rule["x1"] >= group["x0"] - 1.0
                ):

                    match = group
                    break

        if match is None:

            merged.append({
                "x0": rule["x0"],
                "x1": rule["x1"],
                "y": rule["y"],
                "parts": 1,
            })

        else:

            n = match["parts"]

            match["x0"] = min(
                match["x0"],
                rule["x0"]
            )

            match["x1"] = max(
                match["x1"],
                rule["x1"]
            )

            match["y"] = (
                match["y"] * n + rule["y"]
            ) / (n + 1)

            match["parts"] += 1

    return sorted(
        merged,
        key=lambda r: r["y"]
    )


def find_layout_table_candidates(page):
    """
    Detect table-like regions using:
    - thin rectangular drawing elements
    - horizontal rule positions
    - text block coordinates
    - vertical spacing
    """

    rules = merge_adjacent_rules(
        extract_horizontal_rectangles(page)
    )

    text_blocks = []

    for block in page.get_text("dict")["blocks"]:

        if block.get("type") != 0:
            continue

        text = " ".join(
            span["text"]
            for line in block.get("lines", [])
            for span in line.get("spans", [])
        ).strip()

        if text:

            text_blocks.append({
                "bbox": block["bbox"],
                "text": text,
            })

    candidates = []

    for i, top in enumerate(rules):

        for bottom in rules[i + 1:]:

            gap = bottom["y"] - top["y"]

            if not (
                MIN_RULE_GAP
                <= gap
                <= MAX_RULE_GAP
            ):
                continue

            overlap = max(
                0,
                min(top["x1"], bottom["x1"])
                - max(top["x0"], bottom["x0"])
            )

            shorter_width = min(
                top["x1"] - top["x0"],
                bottom["x1"] - bottom["x0"]
            )

            if shorter_width <= 0:
                continue

            overlap_ratio = overlap / shorter_width

            if overlap_ratio < MIN_X_OVERLAP_RATIO:
                continue

            x0 = max(top["x0"], bottom["x0"])
            x1 = min(top["x1"], bottom["x1"])

            # Collect text between the two rules.
            # Include the header immediately above the first rule.
            inside = [
                block
                for block in text_blocks
                if (
                    block["bbox"][1] >= top["y"] - 25
                    and block["bbox"][3] <= bottom["y"] + 2
                    and block["bbox"][0] >= x0 - 5
                    and block["bbox"][2] <= x1 + 5
                )
            ]

            inside.sort(
                key=lambda b: b["bbox"][1]
            )

            # Require at least three text blocks.
            if len(inside) < 3:
                continue

            candidate_box = [
                x0,
                min(
                    b["bbox"][1]
                    for b in inside
                ),
                x1,
                bottom["y"],
            ]

            candidates.append({
                "bbox": candidate_box,
                "text": " ".join(
                    b["text"]
                    for b in inside
                ),
            })

    return candidates


def extract_layout_tables(
    page,
    page_number,
    doc_name,
    native_boxes
):
    """
    Extract layout-based tables and remove candidates
    that substantially overlap native table detections.

    Both native and layout boxes are compared in PDF points.
    """

    candidates = []

    layout_tables = find_layout_table_candidates(page)

    for layout_table in layout_tables:

        layout_box = layout_table["bbox"]

        duplicate = any(
            calculate_iou(layout_box, native_box)
            >= TABLE_DUPLICATE_IOU
            for native_box in native_boxes
        )

        if duplicate:
            continue

        box = [
            round(value * SCALE)
            for value in layout_box
        ]

        add_candidate(
            candidates,
            doc_name,
            page_number,
            "table",
            box,
            layout_table["text"]
        )

    return candidates


# ============================================================
# 8. COMPLETE PAGE CANDIDATE EXTRACTION
# ============================================================

def extract_page_candidates(page, page_number, doc_name):
    """Extract text, image and table candidates from one page."""

    candidates = []

    # 1. Text candidates.
    candidates.extend(
        extract_text_candidates(
            page,
            page_number,
            doc_name
        )
    )

    # 2. Embedded image candidates.
    candidates.extend(
        extract_image_candidates(
            page,
            page_number,
            doc_name
        )
    )

    # 3. Native table candidates.
    native_candidates, native_boxes = extract_native_tables(
        page,
        page_number,
        doc_name
    )

    candidates.extend(native_candidates)

    # 4. Layout-based table fallback.
    layout_candidates = extract_layout_tables(
        page,
        page_number,
        doc_name,
        native_boxes
    )

    candidates.extend(layout_candidates)

    return candidates


# ============================================================
# 9. TRAINING SAMPLE LOADING
# ============================================================

def load_first_record():
    """Load the first training annotation."""

    with open(
        TRAIN_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        return json.loads(next(f))


# ============================================================
# 10. GROUND-TRUTH MATCHING AND CROP GENERATION
# ============================================================

def build_sample():

    record = load_first_record()

    doc_name = record["doc_name"]
    category = record["category"]

    pdf_path = (
        ROOT
        / "data/samples/alignment"
        / f"{doc_name}.pdf"
    )

    if not pdf_path.exists():

        raise FileNotFoundError(
            f"PDF not found: {pdf_path}. "
            "Run inspect_annotation_alignment.py first."
        )

    pdf = pymupdf.open(pdf_path)

    all_candidates = []
    annotation_records = []

    for page_idx, page_number in enumerate(
        record["evidence_page"]
    ):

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

        # Extract candidates independently of annotations.
        candidates = extract_page_candidates(
            page,
            page_number,
            doc_name
        )

        # Keep annotations separate from candidate generation.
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

            if not is_valid_box(
                box,
                image.width,
                image.height
            ):
                print(
                    "Skipping invalid candidate:",
                    candidate["candidate_id"],
                    box
                )
                continue

            # Calculate overlap against ground truth.
            ious = [
                calculate_iou(box, evidence)
                for evidence in evidence_boxes
            ]

            max_iou = max(
                ious,
                default=0.0
            )

            if max_iou >= POSITIVE_IOU:

                label = 1
                status = "positive"

            elif max_iou < UNCERTAIN_IOU:

                label = None
                status = "unlabelled"

            else:

                label = None
                status = "uncertain"

            # Save candidate crop.
            crop = image.crop(tuple(box))

            crop_name = (
                candidate["candidate_id"] + ".png"
            )

            crop_path = CROP_DIR / crop_name

            crop.save(crop_path)

            candidate.update({
                "question": record["query"],
                "answer": record["answer"],
                "category": category,
                "max_iou": round(max_iou, 4),
                "label": label,
                "label_status": status,
                "image_path": str(
                    crop_path.relative_to(ROOT)
                ),
            })

            all_candidates.append(candidate)

    pdf.close()

    # Save candidate metadata.
    candidates_file = (
        OUTPUT_DIR / "sample_candidates.jsonl"
    )

    with open(
        candidates_file,
        "w",
        encoding="utf-8"
    ) as f:

        for candidate in all_candidates:
            f.write(
                json.dumps(candidate) + "\n"
            )

    # Save ground-truth annotations separately.
    annotations_file = (
        OUTPUT_DIR / "sample_annotations.json"
    )

    with open(
        annotations_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            annotation_records,
            f,
            indent=2
        )

    # Print summary.
    print("\nCandidate extraction completed")
    print("Document:", doc_name)
    print("Category:", category)
    print("Total candidates:", len(all_candidates))

    print(
        "Candidate types:",
        Counter(
            c["candidate_type"]
            for c in all_candidates
        )
    )

    print(
        "Label status:",
        Counter(
            c["label_status"]
            for c in all_candidates
        )
    )

    print("Candidate file:", candidates_file)
    print("Annotation file:", annotations_file)


# ============================================================
# 11. MAIN
# ============================================================

if __name__ == "__main__":
    build_sample()
