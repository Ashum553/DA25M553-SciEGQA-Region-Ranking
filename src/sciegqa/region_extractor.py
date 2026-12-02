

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

# Paragraph grouping settings (PDF points).
MAX_PARAGRAPH_VERTICAL_GAP = 25.0
MAX_PARAGRAPH_LEFT_SHIFT = 100.0
MIN_PARAGRAPH_HORIZONTAL_OVERLAP = 0.70

# Fixed text-window candidates. These are generated on every page,
# independently of evidence annotations.
TEXT_WINDOW_SIZE = 8
TEXT_WINDOW_STRIDE = 2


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
        candidate["candidate_id"] == candidate_id
        for candidate in candidates
    ):
        return

    candidates.append({
        "candidate_id": candidate_id,
        "doc_name": doc_name,
        "page_number": page_number,
        "candidate_type": kind,
        "bbox": box,
        "text": text
    })


# ============================================================
# 4. TEXT REGION EXTRACTION
# ============================================================

def extract_text_candidates(page, page_number, doc_name):
    """Extract individual text blocks from a PDF page."""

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
# 4A. PARAGRAPH REGION EXTRACTION
# ============================================================

def _block_is_inside_excluded_region(block_box, excluded_regions):
    """
    Return True when a text block substantially belongs to an excluded
    region such as a detected table.

    Coordinates are PDF points. A block is excluded when at least half
    of its area overlaps a table region, or its centre lies inside one.
    """
    if not excluded_regions:
        return False

    x0, y0, x1, y1 = block_box
    block_area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if block_area <= 0:
        return False

    center_x = (x0 + x1) / 2
    center_y = (y0 + y1) / 2

    for region in excluded_regions:
        rx0, ry0, rx1, ry1 = region

        ix0 = max(x0, rx0)
        iy0 = max(y0, ry0)
        ix1 = min(x1, rx1)
        iy1 = min(y1, ry1)

        intersection = (
            max(0.0, ix1 - ix0) *
            max(0.0, iy1 - iy0)
        )

        center_inside = (
            rx0 <= center_x <= rx1
            and ry0 <= center_y <= ry1
        )

        if center_inside or intersection / block_area >= 0.50:
            return True

    return False


def _group_spatial_text_blocks(blocks):
    """
    Group nearby, horizontally aligned text blocks into coherent runs.

    This deliberately uses conservative geometric constraints. It is
    not a full document-layout or multi-column parser.
    """
    ordered = sorted(
        blocks,
        key=lambda item: (item["bbox"][1], item["bbox"][0])
    )

    groups = []
    current_group = []

    for block in ordered:
        if not current_group:
            current_group = [block]
            continue

        previous_box = current_group[-1]["bbox"]
        current_box = block["bbox"]

        vertical_gap = current_box[1] - previous_box[3]
        left_shift = abs(current_box[0] - previous_box[0])

        horizontal_overlap = max(
            0.0,
            min(previous_box[2], current_box[2])
            - max(previous_box[0], current_box[0])
        )

        shorter_width = min(
            previous_box[2] - previous_box[0],
            current_box[2] - current_box[0]
        )

        overlap_ratio = (
            horizontal_overlap / shorter_width
            if shorter_width > 0
            else 0.0
        )

        should_group = (
            -5.0 <= vertical_gap <= MAX_PARAGRAPH_VERTICAL_GAP
            and left_shift <= MAX_PARAGRAPH_LEFT_SHIFT
            and overlap_ratio >= MIN_PARAGRAPH_HORIZONTAL_OVERLAP
        )

        if should_group:
            current_group.append(block)
        else:
            groups.append(current_group)
            current_group = [block]

    if current_group:
        groups.append(current_group)

    return groups


def extract_paragraph_candidates(
    page,
    page_number,
    doc_name,
    excluded_regions=None
):
    """
    Group consecutive, geometrically aligned body-text blocks into
    paragraph-like candidates.

    Text blocks substantially inside detected table regions are
    excluded. Bold section headings remain boundaries.

    excluded_regions must contain PDF-point bounding boxes.
    Candidate bounding boxes are converted to pixels.
    """
    blocks = []

    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue

        block_box = list(block["bbox"])

        if _block_is_inside_excluded_region(
            block_box, excluded_regions
        ):
            continue

        spans = [
            span
            for line in block.get("lines", [])
            for span in line.get("spans", [])
        ]

        text = " ".join(
            span.get("text", "")
            for span in spans
        ).strip()

        if not text:
            continue

        total_characters = sum(
            len(span.get("text", "").strip())
            for span in spans
        )
        bold_characters = sum(
            len(span.get("text", "").strip())
            for span in spans
            if span.get("flags", 0) & 16
        )

        bold_ratio = (
            bold_characters / total_characters
            if total_characters > 0
            else 0.0
        )

        blocks.append({
            "bbox": block_box,
            "text": text,
            "is_heading": bold_ratio >= 0.80
        })

    # Headings terminate paragraph runs and are not grouped into them.
    body_blocks = []
    paragraph_groups = []

    for block in sorted(
        blocks,
        key=lambda item: (item["bbox"][1], item["bbox"][0])
    ):
        if block["is_heading"]:
            if body_blocks:
                paragraph_groups.extend(
                    _group_spatial_text_blocks(body_blocks)
                )
                body_blocks = []
        else:
            body_blocks.append(block)

    if body_blocks:
        paragraph_groups.extend(
            _group_spatial_text_blocks(body_blocks)
        )

    candidates = []

    for group in paragraph_groups:
        if len(group) < 2:
            continue

        x0 = min(item["bbox"][0] for item in group)
        y0 = min(item["bbox"][1] for item in group)
        x1 = max(item["bbox"][2] for item in group)
        y1 = max(item["bbox"][3] for item in group)

        box = [
            round(x0 * SCALE),
            round(y0 * SCALE),
            round(x1 * SCALE),
            round(y1 * SCALE)
        ]

        paragraph_text = " ".join(
            item["text"] for item in group
        )

        add_candidate(
            candidates,
            doc_name,
            page_number,
            "paragraph",
            box,
            paragraph_text
        )

    return candidates


# ============================================================
# 4B. FIXED-SIZE TEXT WINDOW EXTRACTION
# ============================================================

def extract_text_window_candidates(
    page,
    page_number,
    doc_name,
    window_size=TEXT_WINDOW_SIZE,
    stride=TEXT_WINDOW_STRIDE,
    excluded_regions=None
):
    """
    Create fixed-size windows within coherent spatial text runs.

    Text blocks substantially inside detected table regions are
    excluded. A window cannot cross a large spatial gap or a change
    in horizontal alignment.

    Windows are generated independently of evidence annotations.
    Coordinates and excluded_regions use PDF points; output boxes
    use 300-DPI pixel coordinates.
    """
    if window_size < 2:
        raise ValueError("window_size must be at least 2")
    if stride < 1:
        raise ValueError("stride must be at least 1")

    blocks = []

    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue

        block_box = list(block["bbox"])

        if _block_is_inside_excluded_region(
            block_box, excluded_regions
        ):
            continue

        text = " ".join(
            span.get("text", "")
            for line in block.get("lines", [])
            for span in line.get("spans", [])
        ).strip()

        if not text:
            continue

        blocks.append({
            "bbox": block_box,
            "text": text
        })

    # Form separate spatial runs before constructing windows.
    runs = _group_spatial_text_blocks(blocks)
    candidates = []

    for run in runs:
        if len(run) < window_size:
            continue

        last_start = len(run) - window_size
        starts = list(range(0, last_start + 1, stride))

        # Include the final complete window even when stride does not
        # land exactly on its start position.
        if starts[-1] != last_start:
            starts.append(last_start)

        for start in starts:
            window = run[start:start + window_size]

            x0 = min(item["bbox"][0] for item in window)
            y0 = min(item["bbox"][1] for item in window)
            x1 = max(item["bbox"][2] for item in window)
            y1 = max(item["bbox"][3] for item in window)

            box = [
                round(x0 * SCALE),
                round(y0 * SCALE),
                round(x1 * SCALE),
                round(y1 * SCALE)
            ]

            window_text = " ".join(
                item["text"] for item in window
            )

            add_candidate(
                candidates,
                doc_name,
                page_number,
                "text_window",
                box,
                window_text
            )

    return candidates


# ============================================================
# 5. IMAGE REGION EXTRACTION
# ============================================================

def extract_text_line_window_candidates(
    page,
    page_number,
    doc_name,
    window_sizes=(8, 16),
    stride=4,
    excluded_regions=None
):
    """
    Generate supplementary candidate regions from individual PDF lines.

    Windows are created independently within each original PyMuPDF text
    block. This prevents windows from crossing between separate blocks.

    Coordinates and excluded_regions use PDF points. Output candidate
    boxes use 300-DPI pixel coordinates.
    """
    if not window_sizes or any(size < 2 for size in window_sizes):
        raise ValueError("Every window size must be at least 2")

    if stride < 1:
        raise ValueError("stride must be at least 1")

    candidates = []

    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue

        block_box = list(block["bbox"])

        # Exclude text blocks substantially inside detected table regions.
        if _block_is_inside_excluded_region(
            block_box, excluded_regions
        ):
            continue

        lines = []

        for line in block.get("lines", []):
            line_text = " ".join(
                span.get("text", "")
                for span in line.get("spans", [])
            ).strip()

            if not line_text:
                continue

            line_box = list(line["bbox"])
            if (
                len(line_box) != 4
                or line_box[0] >= line_box[2]
                or line_box[1] >= line_box[3]
            ):
                continue

            lines.append({
                "bbox": line_box,
                "text": line_text
            })

        # Generate windows independently within this text block.
        for window_size in window_sizes:
            if len(lines) < window_size:
                continue

            last_start = len(lines) - window_size
            starts = list(range(0, last_start + 1, stride))

            # Include the final complete window when stride misses it.
            if starts[-1] != last_start:
                starts.append(last_start)

            for start in starts:
                window = lines[start:start + window_size]

                x0 = min(item["bbox"][0] for item in window)
                y0 = min(item["bbox"][1] for item in window)
                x1 = max(item["bbox"][2] for item in window)
                y1 = max(item["bbox"][3] for item in window)

                box = [
                    round(x0 * SCALE),
                    round(y0 * SCALE),
                    round(x1 * SCALE),
                    round(y1 * SCALE)
                ]

                window_text = " ".join(
                    item["text"] for item in window
                )

                add_candidate(
                    candidates,
                    doc_name,
                    page_number,
                    "text_line_window",
                    box,
                    window_text
                )

    return candidates


def extract_image_candidates(page, page_number, doc_name):
    """
    Extract displayed image placements without decoding image pixels.

    PyMuPDF's get_image_rects() may fail on unusually large embedded
    images (for example, with FzErrorLimit: Overly large image). The
    metadata-first path avoids that decoding step. If metadata extraction
    is unavailable, fall back to per-image placement lookup and skip only
    the problematic image rather than aborting the page/document.

    Coordinates returned by PyMuPDF are in PDF points; candidate boxes
    are converted to the project's 300-DPI pixel coordinate system.
    """
    candidates = []
    seen_images = set()

    def add_image_box(bbox):
        """Convert one PDF-point bbox to pixels and add it once."""
        if bbox is None or len(bbox) != 4:
            return

        try:
            box = [
                round(float(bbox[0]) * SCALE),
                round(float(bbox[1]) * SCALE),
                round(float(bbox[2]) * SCALE),
                round(float(bbox[3]) * SCALE),
            ]
        except (TypeError, ValueError, OverflowError):
            return

        # Reject empty, inverted, or non-finite boxes.
        if not all(value == value and abs(value) != float("inf") for value in box):
            return
        if box[0] >= box[2] or box[1] >= box[3]:
            return

        key = tuple(box)
        if key in seen_images:
            return

        seen_images.add(key)
        add_candidate(
            candidates,
            doc_name,
            page_number,
            "image",
            box,
            "",
        )

    # Preferred path: retrieve placement metadata without decoding image
    # pixels. This also includes displayed inline images.
    try:
        image_info = page.get_image_info(xrefs=False)
        for info in image_info:
            add_image_box(info.get("bbox"))
        return candidates
    except Exception as error:
        print(
            f"WARNING: Image metadata extraction failed "
            f"for {doc_name}, page {page_number}: "
            f"{type(error).__name__}: {error}"
        )

    # Compatibility fallback for PyMuPDF versions/files where
    # get_image_info() is unavailable or fails. Catch errors per xref so
    # one oversized/corrupt image cannot stop extraction of other images.
    try:
        image_list = page.get_images(full=True)
    except Exception as error:
        print(
            f"WARNING: Could not list images "
            f"for {doc_name}, page {page_number}: "
            f"{type(error).__name__}: {error}"
        )
        return candidates

    for image_info in image_list:
        if not image_info:
            continue

        xref = image_info[0]
        try:
            rectangles = page.get_image_rects(xref)
            for rect in rectangles:
                add_image_box((rect.x0, rect.y0, rect.x1, rect.y1))
        except Exception as error:
            print(
                f"WARNING: Skipping problematic image xref={xref} "
                f"in {doc_name}, page {page_number}: "
                f"{type(error).__name__}: {error}"
            )
            continue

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
                round(rect[3] * SCALE)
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
                    "y": (rect.y0 + rect.y1) / 2
                })

    return rules


def merge_adjacent_rules(rules):
    """
    Merge adjacent thin rectangles located
    approximately on the same horizontal line.
    """

    rules = sorted(
        rules,
        key=lambda rule: (rule["y"], rule["x0"])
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
                "parts": 1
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
        key=lambda rule: rule["y"]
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
                "text": text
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
                key=lambda block: block["bbox"][1]
            )

            # Require at least three text blocks.
            if len(inside) < 3:
                continue

            candidate_box = [
                x0,
                min(
                    block["bbox"][1]
                    for block in inside
                ),
                x1,
                bottom["y"]
            ]

            candidates.append({
                "bbox": candidate_box,
                "text": " ".join(
                    block["text"]
                    for block in inside
                )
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
    """
    Extract all candidate types from one PDF page.

    Table regions are detected first and supplied to paragraph and
    text-window extraction so table-cell text is not mixed into
    ordinary prose candidates.

    Candidate types:
        text
        paragraph
        text_window
        text_line_window
        image
        table
    """
    candidates = []

    # 1. Individual text-block candidates are always retained.
    candidates.extend(
        extract_text_candidates(
            page,
            page_number,
            doc_name
        )
    )

    # 2. Detect native tables before generating paragraphs/windows.
    native_candidates, native_boxes = extract_native_tables(
        page,
        page_number,
        doc_name
    )
    candidates.extend(native_candidates)

    # 3. Detect layout-based tables, suppressing duplicates of native
    #    detections. These candidates are also retained.
    layout_candidates = extract_layout_tables(
        page,
        page_number,
        doc_name,
        native_boxes
    )
    candidates.extend(layout_candidates)

    # Build a common list of excluded table regions in PDF points.
    # Native boxes are already in PDF points. Layout candidate boxes
    # are stored in pixels, so convert them back to PDF points.
    table_regions = [list(box) for box in native_boxes]

    for candidate in layout_candidates:
        table_regions.append([
            value / SCALE
            for value in candidate["bbox"]
        ])

    # 4. Paragraph candidates exclude text blocks belonging to tables.
    candidates.extend(
        extract_paragraph_candidates(
            page,
            page_number,
            doc_name,
            excluded_regions=table_regions
        )
    )

    # 5. Text windows are generated only within coherent non-table
    #    spatial runs.
    candidates.extend(
        extract_text_window_candidates(
            page,
            page_number,
            doc_name,
            excluded_regions=table_regions
        )
    )

    # 6. Supplementary line-level windows capture evidence inside large
    #    PyMuPDF text blocks. They use the same table exclusions.
    candidates.extend(
        extract_text_line_window_candidates(
            page,
            page_number,
            doc_name,
            window_sizes=(8, 16),
            stride=4,
            excluded_regions=table_regions
        )
    )

    # 7. Embedded image candidates remain unchanged.
    candidates.extend(
        extract_image_candidates(
            page,
            page_number,
            doc_name
        )
    )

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
    ) as file:

        return json.loads(next(file))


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

        # Candidate extraction is independent of annotations.
        candidates = extract_page_candidates(
            page,
            page_number,
            doc_name
        )

        # Keep annotations separate from candidate generation.
        evidence_boxes = [
            [int(value) for value in box]
            for box in record["bbox"][page_idx]
        ]

        annotation_records.append({
            "doc_name": doc_name,
            "page_number": page_number,
            "question": record["query"],
            "answer": record["answer"],
            "evidence_boxes": evidence_boxes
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
                )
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
    ) as file:

        for candidate in all_candidates:
            file.write(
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
    ) as file:

        json.dump(
            annotation_records,
            file,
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
            candidate["candidate_type"]
            for candidate in all_candidates
        )
    )

    print(
        "Label status:",
        Counter(
            candidate["label_status"]
            for candidate in all_candidates
        )
    )

    print("Candidate file:", candidates_file)
    print("Annotation file:", annotations_file)


# ============================================================
# 11. MAIN
# ============================================================

if __name__ == "__main__":
    build_sample()
