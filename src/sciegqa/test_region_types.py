
import json
from pathlib import Path
from collections import Counter

import pymupdf
from PIL import Image

from region_extractor import extract_page_candidates, SCALE

ROOT = Path(__file__).resolve().parents[2]

PDF_PATH = ROOT / "data/samples/alignment/2311.07631.pdf"
OUTPUT_DIR = ROOT / "data/samples/region_type_test"
CROP_DIR = OUTPUT_DIR / "candidate_crops"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CROP_DIR.mkdir(parents=True, exist_ok=True)

TEST_PAGES = [4, 15, 26]


def main():
    pdf = pymupdf.open(PDF_PATH)
    all_records = []

    for page_number in TEST_PAGES:
        page = pdf[page_number - 1]

        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(SCALE, SCALE),
            alpha=False
        )

        page_image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        candidates = extract_page_candidates(
            page,
            page_number,
            "2311.07631"
        )

        valid_candidates = []

        for candidate in candidates:
            box = candidate["bbox"]

            if not (
                0 <= box[0] < box[2] <= page_image.width
                and 0 <= box[1] < box[3] <= page_image.height
            ):
                print(
                    "Invalid box:",
                    page_number,
                    candidate["candidate_id"],
                    box
                )
                continue

            crop = page_image.crop(tuple(box))

            crop_name = (
                f"page_{page_number}_"
                f"{candidate['candidate_type']}_"
                f"{candidate['candidate_id']}.png"
            )

            crop_path = CROP_DIR / crop_name
            crop.save(crop_path)

            candidate["image_path"] = str(
                crop_path.relative_to(ROOT)
            )

            valid_candidates.append(candidate)
            all_records.append(candidate)

        counts = Counter(
            c["candidate_type"] for c in valid_candidates
        )

        print("\n" + "=" * 55)
        print("PAGE:", page_number)
        print("Total valid candidates:", len(valid_candidates))
        print("Candidate types:", counts)

    output_file = OUTPUT_DIR / "diagnostic_candidates.jsonl"

    with open(output_file, "w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record) + "\n")

    pdf.close()

    print("\nDiagnostic extraction completed")
    print("Total candidates:", len(all_records))
    print(
        "Overall candidate types:",
        Counter(c["candidate_type"] for c in all_records)
    )
    print("Crop directory:", CROP_DIR)
    print("Metadata file:", output_file)


if __name__ == "__main__":
    main()
