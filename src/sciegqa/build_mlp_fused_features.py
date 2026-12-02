import json
import math
import statistics
from collections import Counter
from pathlib import Path

import pymupdf


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

PDF_DIR = ROOT / "data/processed/full_corpus/pdfs"

INPUTS = {
    "train": {
        "stage1": ROOT / "data/processed/mlp_pu_candidates_10pct/train/candidates.jsonl",
        "stage2": ROOT / "data/processed/stage2_visual_retrieval_10pct/train/topk_visual_candidates.jsonl",
    },
    "validation": {
        "stage1": ROOT / "data/processed/mlp_pu_candidates_10pct/validation/candidates.jsonl",
        "stage2": ROOT / "data/processed/stage2_visual_retrieval_10pct/validation/topk_visual_candidates.jsonl",
    },
}

OUTPUT_ROOT = ROOT / "data/processed/mlp_fused_features_10pct"

DPI = 300
SCALE = DPI / 72

TYPE_ORDER = [
    "text",
    "paragraph",
    "text_line_window",
    "text_window",
    "table",
    "image",
]

FEATURE_NAMES = [
    "bm25_norm",
    "bge_norm",
    "clip_z",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "type_text",
    "type_paragraph",
    "type_text_line_window",
    "type_text_window",
    "type_table",
    "type_image",
    "log1p_text_char_length_z",
    "has_bm25",
    "has_bge",
    "has_clip",
    "has_text",
]


# ============================================================
# JSONL UTILITIES
# ============================================================

def read_jsonl(path):
    records = []

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}"
                ) from exc

    return records


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, allow_nan=False) + "\n")


def association_key(record):
    return (
        record["doc_name"],
        str(record["question_id"]),
        record["candidate_id"],
    )


# ============================================================
# PDF PAGE DIMENSIONS
# ============================================================

page_dimensions_cache = {}


def get_page_dimensions(doc_name, page_number):
    """
    Return page dimensions in the same rounded 300-DPI pixel
    coordinate system used during original extraction.

    Stored page_number is 1-based.
    """

    key = (doc_name, int(page_number))

    if key in page_dimensions_cache:
        return page_dimensions_cache[key]

    pdf_path = PDF_DIR / f"{doc_name}.pdf"

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Missing PDF for document {doc_name}: {pdf_path}"
        )

    with pymupdf.open(pdf_path) as pdf:
        page_index = int(page_number) - 1

        if page_index < 0 or page_index >= pdf.page_count:
            raise ValueError(
                f"Invalid page number {page_number} in {doc_name}"
            )

        page = pdf[page_index]

        width = round(page.rect.width * SCALE)
        height = round(page.rect.height * SCALE)

    if width <= 0 or height <= 0:
        raise ValueError(
            f"Invalid page dimensions for {doc_name}, page {page_number}"
        )

    page_dimensions_cache[key] = (width, height)

    return width, height


def normalize_bbox(record):
    bbox = record.get("bbox")

    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(
            f"Invalid bbox: {record.get('candidate_id')}"
        )

    x0, y0, x1, y1 = map(float, bbox)

    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        raise ValueError("Non-finite bbox value")

    width, height = get_page_dimensions(
        record["doc_name"],
        record["page_number"],
    )

    if not (
        0 <= x0 < x1 <= width
        and 0 <= y0 < y1 <= height
    ):
        raise ValueError(
            f"Out-of-page bbox: {record['doc_name']} "
            f"page={record['page_number']} bbox={bbox} "
            f"page_size={(width, height)}"
        )

    return [
        x0 / width,
        y0 / height,
        (x1 - x0) / width,
        (y1 - y0) / height,
    ]


# ============================================================
# PU LABEL VALIDATION
# ============================================================

def validate_pu_status(record, source):
    status = record.get("label_status", "missing")
    label = record.get("label")

    if status == "positive":
        if label != 1:
            raise ValueError(
                f"{source}: positive without label=1: "
                f"{record.get('candidate_id')}"
            )
        return 1, "positive", True

    if status in ("unlabelled", "uncertain", "missing"):
        if label is not None:
            raise ValueError(
                f"{source}: non-positive has a label: "
                f"{record.get('candidate_id')}"
            )
        return None, "unlabelled", False

    raise ValueError(
        f"{source}: unexpected label status {status!r}"
    )


# ============================================================
# CANDIDATE UNION
# ============================================================

def validate_shared_candidate(s1, s2):
    fields = [
        "candidate_type",
        "page_number",
        "bbox",
        "query",
        "label",
        "label_status",
    ]

    for field in fields:
        if s1.get(field) != s2.get(field):
            raise ValueError(
                f"Shared candidate mismatch in {field}: "
                f"{association_key(s1)}"
            )


def build_union(split):
    paths = INPUTS[split]

    stage1_records = read_jsonl(paths["stage1"])
    stage2_records = read_jsonl(paths["stage2"])

    stage1 = {}
    stage2 = {}

    for record in stage1_records:
        key = association_key(record)

        if key in stage1:
            raise ValueError(f"Duplicate Stage 1 key: {key}")

        stage1[key] = record

    for record in stage2_records:
        key = association_key(record)

        if key in stage2:
            raise ValueError(f"Duplicate Stage 2 key: {key}")

        stage2[key] = record

    shared_keys = set(stage1) & set(stage2)

    for key in shared_keys:
        validate_shared_candidate(stage1[key], stage2[key])

    union_keys = set(stage1) | set(stage2)

    rows = []

    for key in sorted(union_keys):
        s1 = stage1.get(key)
        s2 = stage2.get(key)

        primary = s1 if s1 is not None else s2

        if s1 is not None and s2 is not None:
            source = "both"
        elif s1 is not None:
            source = "stage1_only"
        else:
            source = "stage2_only"

        # Stage 1 provides text and text retrieval scores.
        text = (s1 or {}).get("text") or ""

        bm25 = (s1 or {}).get("bm25_norm")
        bge = (s1 or {}).get("bge_norm")

        # Stage 2 provides visual similarity.
        clip = (s2 or {}).get("clip_similarity")

        for name, value in [
            ("bm25_norm", bm25),
            ("bge_norm", bge),
            ("clip_similarity", clip),
        ]:
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(
                    f"Non-finite {name}: {association_key(primary)}"
                )

        pu_target, pu_status, is_supervised = validate_pu_status(
            primary, source
        )

        # Shared candidates use Stage 1's already-audited PU mapping.
        if s1 is not None:
            if s1.get("pu_target") != pu_target:
                raise ValueError(
                    f"Stage 1 PU target mismatch: {association_key(primary)}"
                )

        candidate_type = primary["candidate_type"]

        if candidate_type not in TYPE_ORDER:
            raise ValueError(
                f"Unknown candidate type: {candidate_type}"
            )

        query = primary.get("query") or ""

        if not query.strip():
            raise ValueError(
                f"Empty query found: {association_key(primary)}"
            )

        bbox_norm = normalize_bbox(primary)

        rows.append({
            "split": split,
            "doc_name": primary["doc_name"],
            "question_id": str(primary["question_id"]),
            "candidate_id": primary["candidate_id"],
            "query": query,
            "page_number": int(primary["page_number"]),
            "candidate_type": candidate_type,
            "source": source,

            "bbox_normalized": bbox_norm,

            "bm25_norm": (
                float(bm25) if bm25 is not None else None
            ),
            "bge_norm": (
                float(bge) if bge is not None else None
            ),
            "clip_similarity": (
                float(clip) if clip is not None else None
            ),

            "text": text,
            "text_char_length": len(text.strip()),

            "label": primary.get("label"),
            "label_status": primary.get("label_status", "missing"),
            "max_iou": primary.get("max_iou"),

            "pu_target": pu_target,
            "pu_status": pu_status,
            "is_supervised": is_supervised,
        })

    print(f"\n{split.upper()} UNION")
    print("Stage 1:", len(stage1))
    print("Stage 2:", len(stage2))
    print("Shared:", len(shared_keys))
    print("Union:", len(rows))

    return rows


# ============================================================
# TRAINING-ONLY NORMALIZATION STATISTICS
# ============================================================

def calculate_training_statistics(train_rows):
    clip_values = [
        row["clip_similarity"]
        for row in train_rows
        if row["clip_similarity"] is not None
    ]

    text_values = [
        math.log1p(row["text_char_length"])
        for row in train_rows
        if row["text_char_length"] > 0
    ]

    if len(clip_values) < 2 or len(text_values) < 2:
        raise ValueError("Insufficient values for normalization")

    stats = {
        "dpi": DPI,
        "scale": SCALE,
        "bbox_method": "PDF page dimensions at 300 DPI",
        "page_number_convention": "1-based",

        "clip": {
            "mean": statistics.mean(clip_values),
            "std": statistics.stdev(clip_values),
            "count": len(clip_values),
            "method": "global training-only z-score",
        },

        "text_length": {
            "mean": statistics.mean(text_values),
            "std": statistics.stdev(text_values),
            "count": len(text_values),
            "transformation": "log1p character length",
            "method": "training-only z-score on text-present candidates",
        },

        "candidate_types": TYPE_ORDER,
        "feature_names": FEATURE_NAMES,

        "pu_policy": {
            "positive": "target=1, supervised",
            "unlabelled": "target=null, unsupervised",
            "uncertain": "target=null, unsupervised",
            "missing": "target=null, unsupervised",
        },

        "validation_uses_training_statistics": True,
    }

    return stats


# ============================================================
# FEATURE GENERATION
# ============================================================

def generate_features(row, stats):
    clip_mean = stats["clip"]["mean"]
    clip_std = stats["clip"]["std"]

    text_mean = stats["text_length"]["mean"]
    text_std = stats["text_length"]["std"]

    has_bm25 = row["bm25_norm"] is not None
    has_bge = row["bge_norm"] is not None
    has_clip = row["clip_similarity"] is not None
    has_text = row["text_char_length"] > 0

    bm25 = row["bm25_norm"] if has_bm25 else 0.0
    bge = row["bge_norm"] if has_bge else 0.0

    clip_z = (
        (row["clip_similarity"] - clip_mean) / clip_std
        if has_clip else 0.0
    )

    x, y, w, h = row["bbox_normalized"]

    type_features = [
        1.0 if row["candidate_type"] == kind else 0.0
        for kind in TYPE_ORDER
    ]

    if has_text:
        text_value = math.log1p(row["text_char_length"])
        text_z = (text_value - text_mean) / text_std
    else:
        text_z = 0.0

    feature_vector = [
        bm25,
        bge,
        clip_z,
        x, y, w, h,
        *type_features,
        text_z,
        float(has_bm25),
        float(has_bge),
        float(has_clip),
        float(has_text),
    ]

    if len(feature_vector) != len(FEATURE_NAMES):
        raise ValueError("Feature vector dimension mismatch")

    if not all(math.isfinite(v) for v in feature_vector):
        raise ValueError(
            f"Non-finite feature: {row['candidate_id']}"
        )

    row["features"] = {
        name: value
        for name, value in zip(FEATURE_NAMES, feature_vector)
    }

    row["feature_vector"] = feature_vector

    return row


# ============================================================
# SUMMARY AND OUTPUT
# ============================================================

def summarize(rows):
    status_counts = Counter(row["label_status"] for row in rows)
    type_counts = Counter(row["candidate_type"] for row in rows)
    source_counts = Counter(row["source"] for row in rows)

    questions = {
        (row["doc_name"], row["question_id"])
        for row in rows
    }

    positive_questions = {
        (row["doc_name"], row["question_id"])
        for row in rows
        if row["pu_target"] == 1
    }

    return {
        "candidate_count": len(rows),
        "question_count": len(questions),
        "positive_candidate_count": sum(
            row["pu_target"] == 1 for row in rows
        ),
        "unlabelled_candidate_count": sum(
            row["pu_target"] is None for row in rows
        ),
        "supervised_candidate_count": sum(
            row["is_supervised"] for row in rows
        ),
        "questions_with_positive": len(positive_questions),
        "label_status_counts": dict(status_counts),
        "candidate_type_counts": dict(type_counts),
        "candidate_source_counts": dict(source_counts),
    }


def main():
    print("=" * 65)
    print("BUILDING FUSED MLP FEATURES")
    print("=" * 65)

    train_rows = build_union("train")
    validation_rows = build_union("validation")

    print("\nCalculating training-only normalization statistics...")
    stats = calculate_training_statistics(train_rows)

    print("\nCLIP training statistics:")
    print(json.dumps(stats["clip"], indent=2))

    print("\nText-length training statistics:")
    print(json.dumps(stats["text_length"], indent=2))

    print("\nGenerating training features...")
    train_rows = [
        generate_features(row, stats)
        for row in train_rows
    ]

    print("Generating validation features...")
    validation_rows = [
        generate_features(row, stats)
        for row in validation_rows
    ]

    train_dir = OUTPUT_ROOT / "train"
    validation_dir = OUTPUT_ROOT / "validation"

    write_jsonl(train_dir / "features.jsonl", train_rows)
    write_jsonl(validation_dir / "features.jsonl", validation_rows)

    train_summary = summarize(train_rows)
    validation_summary = summarize(validation_rows)

    write_json(train_dir / "summary.json", train_summary)
    write_json(validation_dir / "summary.json", validation_summary)

    write_json(
        OUTPUT_ROOT / "normalization_stats.json",
        stats,
    )

    print("\n" + "=" * 65)
    print("FEATURE BUILD COMPLETED")
    print("=" * 65)

    print("\nFeature count:", len(FEATURE_NAMES))
    print("Feature names:", FEATURE_NAMES)

    print("\nTRAIN SUMMARY")
    print(json.dumps(train_summary, indent=2))

    print("\nVALIDATION SUMMARY")
    print(json.dumps(validation_summary, indent=2))

    print("\nOutput directory:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
