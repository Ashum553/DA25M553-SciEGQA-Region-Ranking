
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


BASE = Path("data/processed/pilot")
IMAGE_DIR = BASE / "clip_review"
MODEL_NAME = "openai/clip-vit-base-patch32"

OUTPUT_JSON = BASE / "clip_image_rankings.json"
OUTPUT_CSV = BASE / "clip_image_rankings.csv"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    print("Device:", DEVICE)

    candidates = load_jsonl(BASE / "candidates.jsonl")
    questions = load_jsonl(BASE / "questions.jsonl")

    image_candidates = [
        c for c in candidates
        if c["candidate_type"] == "image"
    ]

    images_by_doc = defaultdict(list)

    for candidate in image_candidates:
        image_path = IMAGE_DIR / f"{candidate['candidate_id']}.png"

        if not image_path.exists():
            raise FileNotFoundError(
                f"Missing image crop: {image_path}"
            )

        images_by_doc[candidate["doc_name"]].append(
            (candidate, image_path)
        )

    print("Image candidates:", len(image_candidates))
    print("Documents with images:", len(images_by_doc))

    print("\nLoading CLIP processor...")
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    print("Loading CLIP model...")
    dtype = (
        torch.float16
        if DEVICE == "mps"
        else torch.float32
    )

    model = CLIPModel.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype
    ).to(DEVICE)

    model.eval()

    results = []

    eligible_questions = [
        q for q in questions
        if q["doc_name"] in images_by_doc
    ]

    print("\nQuestions with image candidates:", len(eligible_questions))

    for index, question in enumerate(eligible_questions, 1):
        question_id = question["question_id"]
        doc_name = question["doc_name"]
        query = question["query"]

        doc_images = images_by_doc[doc_name]

        pil_images = [
            Image.open(path).convert("RGB")
            for _, path in doc_images
        ]

        inputs = processor(
            text=[query],
            images=pil_images,
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            outputs = model(**inputs)

        image_embeddings = F.normalize(
            outputs.image_embeds.float(),
            dim=-1
        )

        text_embedding = F.normalize(
            outputs.text_embeds.float(),
            dim=-1
        )

        scores = (
            image_embeddings @ text_embedding.T
        ).squeeze(1).cpu().tolist()

        ranked = []

        for (candidate, image_path), score in zip(
            doc_images, scores
        ):
            ranked.append({
                "candidate_id": candidate["candidate_id"],
                "page_number": candidate["page_number"],
                "candidate_type": candidate["candidate_type"],
                "similarity": float(score),
                "image_path": str(image_path)
            })

        ranked.sort(
            key=lambda x: (
                -x["similarity"],
                x["candidate_id"]
            )
        )

        for rank, item in enumerate(ranked, 1):
            item["rank"] = rank

        results.append({
            "question_id": question_id,
            "doc_name": doc_name,
            "query": query,
            "image_candidate_count": len(ranked),
            "ranked_images": ranked
        })

        print(f"\n[{index}/{len(eligible_questions)}] {question_id}")
        print("Query:", query)

        for item in ranked:
            print(
                f"  Rank {item['rank']}: "
                f"{item['candidate_id']} | "
                f"Page {item['page_number']} | "
                f"Score {item['similarity']:.4f}"
            )

        del inputs, outputs, image_embeddings, text_embedding
        del pil_images, scores

    report = {
        "model": MODEL_NAME,
        "device": DEVICE,
        "description": (
            "CLIP image-only ranking baseline. "
            "Ranks image candidates within each document."
        ),
        "question_count": len(results),
        "image_candidate_count": len(image_candidates),
        "question_results": results
    }

    OUTPUT_JSON.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "question_id",
            "doc_name",
            "query",
            "rank",
            "candidate_id",
            "page_number",
            "similarity"
        ])

        for question in results:
            for item in question["ranked_images"]:
                writer.writerow([
                    question["question_id"],
                    question["doc_name"],
                    question["query"],
                    item["rank"],
                    item["candidate_id"],
                    item["page_number"],
                    item["similarity"]
                ])

    print("\n===== CLIP IMAGE BASELINE COMPLETE =====")
    print("Questions evaluated:", len(results))
    print("Image candidates:", len(image_candidates))
    print("Saved:", OUTPUT_JSON)
    print("Saved:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
