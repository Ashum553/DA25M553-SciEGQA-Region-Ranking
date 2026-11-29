
import json
import urllib.request
from pathlib import Path

import fitz
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data/raw/SciEGQA-Train.jsonl"
OUTPUT_DIR = ROOT / "data/samples/alignment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Read the first actual training record
with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    record = json.loads(next(f))

doc_id = record["doc_name"]
category = record["category"]

print("Document:", doc_id)
print("Category:", category)
print("Question:", record["query"])

# Download the original arXiv PDF
pdf_path = OUTPUT_DIR / f"{doc_id}.pdf"

if not pdf_path.exists():
    url = f"https://arxiv.org/pdf/{doc_id}"
    print("Downloading:", url)
    urllib.request.urlretrieve(url, pdf_path)

print("PDF downloaded:", pdf_path.stat().st_size, "bytes")

# Open PDF
pdf = fitz.open(pdf_path)

# Render each annotated evidence page
for page_idx, page_number in enumerate(record["evidence_page"]):

    page = pdf[page_number - 1]

    # Render at 300 DPI
    scale = 300 / 72
    pix = page.get_pixmap(
        matrix=fitz.Matrix(scale, scale),
        alpha=False
    )

    page_image_path = (
        OUTPUT_DIR / f"{doc_id}_page_{page_number}.png"
    )

    pix.save(page_image_path)

    image = Image.open(page_image_path).convert("RGB")

    print("\nPage:", page_number)
    print("Rendered dimensions:", image.size)

    boxes = record["bbox"][page_idx]

    for box_idx, box in enumerate(boxes):

        x0, y0, x1, y1 = map(int, box)

        # Check annotation coordinates
        if not (
            0 <= x0 < x1 <= image.width
            and 0 <= y0 < y1 <= image.height
        ):
            print("WARNING: Annotation outside image:", box)
            continue

        # Draw evidence bounding box
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)

        draw.rectangle(
            (x0, y0, x1, y1),
            outline="red",
            width=8
        )

        annotated_path = (
            OUTPUT_DIR /
            f"{doc_id}_page_{page_number}_annotated.png"
        )

        annotated.save(annotated_path)

        # Extract the annotated positive crop
        crop = image.crop((x0, y0, x1, y1))

        crop_path = (
            OUTPUT_DIR /
            f"{doc_id}_positive_{box_idx}.png"
        )

        crop.save(crop_path)

        print("Bounding box:", box)
        print("Crop dimensions:", crop.size)
        print("Annotated page:", annotated_path)
        print("Positive crop:", crop_path)

pdf.close()

print("\nAlignment inspection completed.")
