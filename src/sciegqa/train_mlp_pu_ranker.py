import json
import random
import copy
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data/processed/mlp_fused_features_10pct"
OUTPUT_ROOT = ROOT / "models/mlp_pu_ranker_10pct"

SEED = 553
MAX_EPOCHS = 30
PATIENCE = 5
BATCH_SIZE = 1024
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
DROPOUT = 0.20

MAX_TRAIN_NEGATIVES_PER_POSITIVE = 8
MAX_VALIDATION_NEGATIVES_PER_POSITIVE = 20

GAMMA_VALUES = [0.5, 1.0, 2.0]

IOU_THRESHOLD = 0.10

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    torch.mps.manual_seed(SEED)

print("Device:", DEVICE)
print("PyTorch:", torch.__version__)


# ============================================================
# MODEL
# ============================================================

class MLPRelevanceRanker(nn.Module):

    def __init__(self, input_dim=18):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


# ============================================================
# DATA LOADING
# ============================================================

def load_jsonl(path):
    rows = []

    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    return rows


def load_split(split):
    path = DATA_ROOT / split / "features.jsonl"
    rows = load_jsonl(path)

    X = np.asarray(
        [r["feature_vector"] for r in rows],
        dtype=np.float32
    )

    if X.ndim != 2 or X.shape[1] != 18:
        raise ValueError(
            f"Expected feature matrix with 18 columns, got {X.shape}"
        )

    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite features in {split}")

    groups = defaultdict(lambda: {
        "positive": [],
        "unlabelled": []
    })

    missing_iou = 0
    invalid_iou = 0

    for idx, row in enumerate(rows):

        key = (row["doc_name"], str(row["question_id"]))

        if row["label_status"] == "positive":
            groups[key]["positive"].append(idx)

        elif row["label_status"] == "unlabelled":
            iou = row.get("max_iou")

            if iou is None:
                missing_iou += 1
                continue

            iou = float(iou)

            if not 0 <= iou < IOU_THRESHOLD:
                invalid_iou += 1
                continue

            groups[key]["unlabelled"].append((idx, iou))

    print(f"\n{split.upper()} DATA")
    print("Candidates:", len(rows))
    print("Feature matrix:", X.shape)
    print("Questions:", len(groups))
    print("Explicit unlabelled candidates without IoU:", missing_iou)
    print("Unlabelled candidates with invalid IoU:", invalid_iou)

    return rows, X, groups


train_rows, X_train, train_groups = load_split("train")
val_rows, X_val, val_groups = load_split("validation")


# ============================================================
# PAIR GENERATION
# ============================================================

def build_pairs(
    groups,
    max_negatives,
    seed,
    gamma=None
):
    """
    Create positive-versus-explicit-unlabelled comparisons.

    Missing and uncertain candidates are never used as negatives.
    """

    rng = np.random.default_rng(seed)

    positive_indices = []
    negative_indices = []
    weights = []

    eligible_questions = 0

    for group in groups.values():

        positives = group["positive"]
        negatives = group["unlabelled"]

        if not positives or not negatives:
            continue

        eligible_questions += 1

        negative_ids = np.asarray(
            [item[0] for item in negatives],
            dtype=np.int64
        )

        negative_ious = np.asarray(
            [item[1] for item in negatives],
            dtype=np.float32
        )

        for pos_idx in positives:

            count = min(max_negatives, len(negative_ids))

            selected = rng.choice(
                len(negative_ids),
                size=count,
                replace=False
            )

            for j in selected:

                neg_idx = int(negative_ids[j])
                iou = float(negative_ious[j])

                positive_indices.append(pos_idx)
                negative_indices.append(neg_idx)

                if gamma is None:
                    weight = 1.0
                else:
                    confidence = max(
                        0.0,
                        1.0 - iou / IOU_THRESHOLD
                    )
                    weight = max(
                        confidence ** gamma,
                        0.05
                    )

                weights.append(weight)

    if not positive_indices:
        raise ValueError("No positive-unlabelled ranking pairs generated")

    return (
        np.asarray(positive_indices, dtype=np.int64),
        np.asarray(negative_indices, dtype=np.int64),
        np.asarray(weights, dtype=np.float32),
        eligible_questions
    )


# Fixed validation pairs: identical across all experiments.
val_pos, val_neg, val_weights, val_question_count = build_pairs(
    val_groups,
    MAX_VALIDATION_NEGATIVES_PER_POSITIVE,
    SEED + 1000,
    gamma=None
)

print("\nVALIDATION PAIRS")
print("Pairs:", len(val_pos))
print("Eligible questions:", val_question_count)


# ============================================================
# PAIRWISE LOSS AND EVALUATION
# ============================================================

def evaluate(model, X, pos_indices, neg_indices):
    model.eval()

    losses = []
    correct = 0
    total = 0

    with torch.no_grad():

        for start in range(0, len(pos_indices), BATCH_SIZE):

            end = start + BATCH_SIZE

            p = torch.as_tensor(
                X[pos_indices[start:end]],
                dtype=torch.float32,
                device=DEVICE
            )

            n = torch.as_tensor(
                X[neg_indices[start:end]],
                dtype=torch.float32,
                device=DEVICE
            )

            pos_scores = model(p)
            neg_scores = model(n)

            differences = pos_scores - neg_scores

            loss = torch.nn.functional.softplus(
                -differences
            ).mean()

            losses.append(float(loss.cpu()))

            correct += int(
                (differences > 0).sum().cpu()
            )

            total += len(differences)

    return {
        "pairwise_loss": float(np.mean(losses)),
        "pairwise_accuracy": correct / total if total else 0.0,
        "pair_count": total
    }


# ============================================================
# TRAINING
# ============================================================

def train_one_experiment(gamma):

    print("\n" + "=" * 60)
    print(f"TRAINING EXPERIMENT: GAMMA={gamma}")
    print("=" * 60)

    model = MLPRelevanceRanker().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    history = []

    for epoch in range(1, MAX_EPOCHS + 1):

        train_pos, train_neg, train_weights, train_question_count = (
            build_pairs(
                train_groups,
                MAX_TRAIN_NEGATIVES_PER_POSITIVE,
                SEED + epoch,
                gamma=gamma
            )
        )

        permutation = np.random.default_rng(
            SEED + epoch
        ).permutation(len(train_pos))

        model.train()

        epoch_losses = []

        for start in range(0, len(permutation), BATCH_SIZE):

            batch_ids = permutation[start:start + BATCH_SIZE]

            p = torch.as_tensor(
                X_train[train_pos[batch_ids]],
                dtype=torch.float32,
                device=DEVICE
            )

            n = torch.as_tensor(
                X_train[train_neg[batch_ids]],
                dtype=torch.float32,
                device=DEVICE
            )

            w = torch.as_tensor(
                train_weights[batch_ids],
                dtype=torch.float32,
                device=DEVICE
            )

            optimizer.zero_grad(set_to_none=True)

            pos_scores = model(p)
            neg_scores = model(n)

            pair_losses = torch.nn.functional.softplus(
                -(pos_scores - neg_scores)
            )

            loss = (pair_losses * w).sum() / w.sum().clamp_min(1e-8)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            epoch_losses.append(float(loss.detach().cpu()))

        validation = evaluate(
            model,
            X_val,
            val_pos,
            val_neg
        )

        train_loss = float(np.mean(epoch_losses))

        record = {
            "epoch": epoch,
            "train_weighted_pair_loss": train_loss,
            "validation_unweighted_pair_loss": validation["pairwise_loss"],
            "validation_pairwise_accuracy": validation["pairwise_accuracy"],
            "train_pair_count": len(train_pos),
            "train_eligible_questions": train_question_count,
        }

        history.append(record)

        print(
            f"Epoch {epoch:02d} | "
            f"Train loss: {train_loss:.5f} | "
            f"Val loss: {validation['pairwise_loss']:.5f} | "
            f"Val pair accuracy: {validation['pairwise_accuracy']:.4f}"
        )

        if validation["pairwise_loss"] < best_val_loss - 1e-5:

            best_val_loss = validation["pairwise_loss"]
            best_epoch = epoch

            best_state = copy.deepcopy({
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            })

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping.")
            break

    if best_state is None:
        raise RuntimeError("No valid model checkpoint generated")

    model.load_state_dict(best_state)

    final_metrics = evaluate(
        model,
        X_val,
        val_pos,
        val_neg
    )

    experiment_dir = OUTPUT_ROOT / f"gamma_{gamma}"
    experiment_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": best_state,
            "input_dim": 18,
            "hidden_dimensions": [64, 32],
            "dropout": DROPOUT,
            "gamma": gamma,
            "best_epoch": best_epoch,
            "seed": SEED,
        },
        experiment_dir / "model.pt"
    )

    with (experiment_dir / "history.json").open("w") as f:
        json.dump(history, f, indent=2)

    metrics = {
        "gamma": gamma,
        "best_epoch": best_epoch,
        "best_validation_pairwise_loss": final_metrics["pairwise_loss"],
        "validation_pairwise_accuracy": final_metrics["pairwise_accuracy"],
        "validation_pair_count": final_metrics["pair_count"],
        "validation_eligible_questions": val_question_count,
        "training_objective": "confidence-weighted pairwise PU ranking",
        "validation_objective": "unweighted pairwise weak-label diagnostic",
    }

    with (experiment_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    print("Best epoch:", best_epoch)
    print("Best validation loss:", final_metrics["pairwise_loss"])
    print("Validation pairwise accuracy:", final_metrics["pairwise_accuracy"])

    return metrics, best_state


# ============================================================
# RUN SENSITIVITY EXPERIMENTS
# ============================================================

def main():

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    results = []

    for gamma in GAMMA_VALUES:
        metrics, state = train_one_experiment(gamma)
        results.append(metrics)

    results.sort(
        key=lambda item: item["best_validation_pairwise_loss"]
    )

    best = results[0]

    best_checkpoint = torch.load(
        OUTPUT_ROOT / f"gamma_{best['gamma']}" / "model.pt",
        map_location="cpu",
        weights_only=True
    )

    torch.save(
        best_checkpoint,
        OUTPUT_ROOT / "best_model.pt"
    )

    summary = {
        "device": str(DEVICE),
        "seed": SEED,
        "feature_dimensions": 18,
        "architecture": [18, 64, 32, 1],
        "dropout": DROPOUT,
        "gamma_experiments": results,
        "selected_gamma": best["gamma"],
        "selection_metric": "validation unweighted pairwise loss",
        "validation_caveat": (
            "Weak-label diagnostic only; unlabelled candidates are "
            "not confirmed negatives."
        ),
        "benchmark_used": False,
    }

    with (OUTPUT_ROOT / "experiment_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("SENSITIVITY EXPERIMENT RESULTS")
    print("=" * 60)

    for item in results:
        print(
            f"Gamma={item['gamma']} | "
            f"Val loss={item['best_validation_pairwise_loss']:.5f} | "
            f"Val pair accuracy={item['validation_pairwise_accuracy']:.4f}"
        )

    print("\nSelected gamma:", best["gamma"])
    print("Best model:", OUTPUT_ROOT / "best_model.pt")
    print("Summary:", OUTPUT_ROOT / "experiment_summary.json")


if __name__ == "__main__":
    main()
