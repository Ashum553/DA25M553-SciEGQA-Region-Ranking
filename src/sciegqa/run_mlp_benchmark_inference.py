import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "data/processed/mlp_fused_features_benchmark/"
    "benchmark/features.jsonl"
)

CHECKPOINT_PATH = ROOT / "models/mlp_pu_ranker_10pct/best_model.pt"

OUTPUT_DIR = (
    ROOT / "data/processed/mlp_benchmark_predictions/benchmark"
)

BATCH_SIZE = 4096

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


class MLPRelevanceRanker(nn.Module):
    def __init__(self, input_dim=18, dropout=0.20):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


def read_jsonl(path):
    rows = []

    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at line {line_number}"
                    ) from exc

    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")


def main():
    print("=" * 65)
    print("HELD-OUT BENCHMARK MLP INFERENCE")
    print("=" * 65)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    rows = read_jsonl(INPUT_PATH)

    if not rows:
        raise ValueError("Benchmark feature file is empty.")

    X = np.asarray(
        [row["feature_vector"] for row in rows],
        dtype=np.float32,
    )

    if X.ndim != 2 or X.shape[1] != 18:
        raise ValueError(f"Expected 18 features, got {X.shape}")

    if not np.isfinite(X).all():
        raise ValueError("Non-finite values found in feature matrix.")

    print("Candidates:", len(rows))
    print("Feature matrix:", X.shape)
    print("Device:", DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    input_dim = checkpoint.get("input_dim")
    hidden_dimensions = checkpoint.get("hidden_dimensions")
    dropout = checkpoint.get("dropout")

    if input_dim != 18 or hidden_dimensions != [64, 32]:
        raise ValueError(
            f"Unexpected checkpoint architecture: "
            f"{input_dim}, {hidden_dimensions}"
        )

    if dropout is None:
        raise ValueError("Checkpoint does not contain dropout setting.")

    model = MLPRelevanceRanker(
        input_dim=input_dim,
        dropout=float(dropout),
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint:", CHECKPOINT_PATH)
    print("Architecture:", [input_dim, *hidden_dimensions, 1])
    print("Dropout:", dropout)
    print("Best gamma:", checkpoint.get("gamma"))
    print("Best epoch:", checkpoint.get("best_epoch"))

    scores = []

    with torch.inference_mode():
        for start in range(0, len(X), BATCH_SIZE):
            batch = torch.as_tensor(
                X[start:start + BATCH_SIZE],
                dtype=torch.float32,
                device=DEVICE,
            )

            batch_scores = model(batch)
            scores.extend(batch_scores.cpu().numpy().tolist())

    if len(scores) != len(rows):
        raise RuntimeError("Prediction count does not match candidate count.")

    if not np.isfinite(np.asarray(scores)).all():
        raise ValueError("Non-finite MLP prediction scores.")

    # Add scores without using benchmark labels.
    groups = defaultdict(list)

    for row, score in zip(rows, scores):
        row["mlp_score"] = float(score)
        key = (row["doc_name"], str(row["question_id"]))
        groups[key].append(row)

    ranked_rows = []

    for key, candidates in groups.items():
        candidates.sort(
            key=lambda row: (
                -row["mlp_score"],
                row["candidate_id"],
            )
        )

        for rank, row in enumerate(candidates, start=1):
            row["mlp_rank"] = rank
            ranked_rows.append(row)

    ranked_rows.sort(
        key=lambda row: (
            row["doc_name"],
            str(row["question_id"]),
            row["mlp_rank"],
        )
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    write_jsonl(
        OUTPUT_DIR / "ranked_candidates.jsonl",
        ranked_rows,
    )

    summary = {
        "sample": "Held-out SciEGQA benchmark",
        "benchmark_used_for_training": False,
        "checkpoint": str(CHECKPOINT_PATH.relative_to(ROOT)),
        "input_candidates": len(rows),
        "prediction_count": len(scores),
        "question_count": len(groups),
        "feature_dimensions": 18,
        "architecture": [18, 64, 32, 1],
        "dropout": float(dropout),
        "device": str(DEVICE),
        "score_type": "Raw MLP relevance score; not a probability",
        "ranking": "Descending score within each document-question group",
        "candidate_type_counts": dict(
            Counter(row["candidate_type"] for row in ranked_rows)
        ),
        "candidate_source_counts": dict(
            Counter(row["source"] for row in ranked_rows)
        ),
        "label_status_counts": dict(
            Counter(row["label_status"] for row in ranked_rows)
        ),
        "output": str(
            (OUTPUT_DIR / "ranked_candidates.jsonl").relative_to(ROOT)
        ),
    }

    with (OUTPUT_DIR / "inference_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print("\nINFERENCE SUMMARY")
    print(json.dumps(summary, indent=2))
    print("\nPASS: benchmark MLP inference completed.")


if __name__ == "__main__":
    main()
