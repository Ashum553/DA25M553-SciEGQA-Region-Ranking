
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]

FILE = (
    ROOT / "data/samples/regions/"
    "sample_candidates.jsonl"
)

candidates = []

with open(FILE, "r", encoding="utf-8") as f:
    for line in f:
        candidates.append(json.loads(line))

print("Total candidates:", len(candidates))

print("\nCandidate types:")
print(Counter(c["candidate_type"] for c in candidates))

print("\nLabel status:")
print(Counter(c["label_status"] for c in candidates))

print("\nCandidate details:\n")

for c in candidates:
    print("-" * 50)
    print("ID:", c["candidate_id"])
    print("Type:", c["candidate_type"])
    print("Bounding box:", c["bbox"])
    print("IoU:", c["max_iou"])
    print("Label:", c["label"])
    print("Status:", c["label_status"])
    print("Text:", c["text"][:200])
    print("Image:", c["image_path"])
