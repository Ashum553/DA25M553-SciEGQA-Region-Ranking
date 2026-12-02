#!/usr/bin/env python3
"""Create reproducible, category-balanced 10% SciEGQA document samples.

Read-only with respect to source data and caches. Writes only sampling outputs.
Existing valid training BGE caches are prioritized and retained.
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "metadata" / "splits" / "document_split_manifest.csv"
AUDIT = ROOT / "metadata" / "sampling_audit" / "document_quality_audit.csv"
CORPUS = ROOT / "data" / "processed" / "full_corpus_line_windows"
CACHE = ROOT / "data" / "processed" / "embeddings" / "bge_m3"
OUT_DIR = ROOT / "metadata" / "sampling_10pct"
SEED = 553
FRACTION = 0.10
INTENTIONAL_SKIP = {"2412.20605"}


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def category_set(value):
    return {x.strip() for x in (value or "").split(";") if x.strip()}


def select_balanced(rows, target_n, forced_ids, seed):
    """Greedy multi-label proportional sampling with deterministic random tie breaks."""
    rng = random.Random(seed)
    eligible = list(rows)
    by_id = {r["doc_name"]: r for r in eligible}
    selected = set(x for x in forced_ids if x in by_id)

    cats = sorted({c for r in eligible for c in category_set(r["categories"])})
    full_counts = Counter(c for r in eligible for c in category_set(r["categories"]))
    targets = {c: target_n * full_counts[c] / len(eligible) for c in cats}
    selected_counts = Counter(c for doc in selected for c in category_set(by_id[doc]["categories"]))

    remaining = [r for r in eligible if r["doc_name"] not in selected]
    rng.shuffle(remaining)

    while len(selected) < target_n and remaining:
        # Select the document that best fills currently under-represented categories.
        best_idx = None
        best_score = None
        for idx, row in enumerate(remaining):
            row_cats = category_set(row["categories"])
            score = 0.0
            for cat in row_cats:
                deficit = max(0.0, targets[cat] - selected_counts[cat])
                score += deficit / max(1, full_counts[cat])
            # Small preference for multi-category coverage, not a hard requirement.
            score += 0.000001 * len(row_cats)
            if best_score is None or score > best_score:
                best_score, best_idx = score, idx
        chosen = remaining.pop(best_idx)
        doc = chosen["doc_name"]
        selected.add(doc)
        selected_counts.update(category_set(chosen["categories"]))

    if len(selected) != target_n:
        raise RuntimeError(f"Could select only {len(selected)} of {target_n} documents")
    return selected, selected_counts, targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fraction", type=float, default=FRACTION)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if not (0 < args.fraction <= 1):
        parser.error("--fraction must be in (0, 1]")

    if not MANIFEST.exists() or not AUDIT.exists():
        raise SystemExit(f"Required file missing:\n{MANIFEST}\n{AUDIT}")

    manifest = read_csv(MANIFEST)
    audit = read_csv(AUDIT)
    audit_by_key = {(r["split"], r["doc_name"]): r for r in audit}

    all_output = []
    summaries = {}

    for split in ("train", "validation"):
        manifest_rows = [r for r in manifest if r["split"] == split]
        target_n = round(len(manifest_rows) * args.fraction)
        eligible, excluded = [], []

        for m in manifest_rows:
            doc = m["doc_name"]
            a = audit_by_key.get((split, doc))
            reason = []
            if doc in INTENTIONAL_SKIP:
                reason.append("intentional_extraction_skip")
            if a is None:
                reason.append("missing_audit_record")
            else:
                if a.get("report_status") != "success":
                    reason.append("extraction_not_successful")
                if a.get("issue", "").strip():
                    reason.append("audit_issue:" + a["issue"].strip())
                if not a.get("actual_questions") or int(a["actual_questions"]) <= 0:
                    reason.append("no_question_records")
                if not a.get("actual_candidates") or int(a["actual_candidates"]) <= 0:
                    reason.append("no_candidate_records")
                if a.get("cache_status", "").startswith("invalid"):
                    reason.append("invalid_embedding_cache")
            if reason:
                excluded.append((m, a, ";".join(reason)))
            else:
                eligible.append(m)

        if len(eligible) < target_n:
            raise RuntimeError(f"{split}: only {len(eligible)} eligible docs for target {target_n}")

        forced = set()
        if split == "train":
            forced = {
                r["doc_name"] for r in eligible
                if audit_by_key[(split, r["doc_name"])].get("cache_status") == "valid"
            }
            if len(forced) > target_n:
                raise RuntimeError(
                    f"{len(forced)} valid existing caches exceed {split} target {target_n}"
                )

        selected, selected_counts, targets = select_balanced(
            eligible, target_n, forced, args.seed + (0 if split == "train" else 1)
        )

        for m in manifest_rows:
            doc = m["doc_name"]
            a = audit_by_key.get((split, doc))
            if doc in selected:
                status = "selected"
                reason = "valid_existing_cache_retained" if a and a.get("cache_status") == "valid" else "category_balanced_sample"
            else:
                ex = next((x for x in excluded if x[0]["doc_name"] == doc), None)
                status = "excluded"
                reason = ex[2] if ex else "not_selected_in_10pct_sample"
            all_output.append({
                "doc_name": doc,
                "split": split,
                "categories": m.get("categories", ""),
                "question_count_manifest": m.get("question_count", ""),
                "sampling_status": status,
                "sampling_reason": reason,
                "cache_status": a.get("cache_status", "no_audit_record") if a else "no_audit_record",
                "candidate_count": a.get("actual_candidates", "") if a else "",
                "actual_question_count": a.get("actual_questions", "") if a else "",
                "positive_question_count": a.get("positive_question_count", "") if a else "",
                "coverage_iou_050": a.get("coverage_iou_050", "") if a else "",
                "empty_query_count": a.get("empty_query_count", "") if a else "",
            })

        summaries[split] = {
            "manifest_documents": len(manifest_rows),
            "eligible_documents": len(eligible),
            "selected_documents": len(selected),
            "target_documents": target_n,
            "forced_existing_cache_documents": len(forced),
            "excluded_quality_documents": len(excluded),
            "selected_category_document_frequency": dict(sorted(selected_counts.items())),
            "eligible_category_document_frequency": dict(sorted(Counter(
                c for r in eligible for c in category_set(r["categories"])
            ).items())),
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "document_selection_manifest.csv"
    fields = list(all_output[0].keys())
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_output)

    summary_path = OUT_DIR / "sampling_summary.json"
    summary_path.write_text(json.dumps({
        "method": "document-level, multi-label category-balanced greedy sampling",
        "fraction": args.fraction,
        "seed": args.seed,
        "intentional_exclusions": sorted(INTENTIONAL_SKIP),
        "splits": summaries,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== 10% DOCUMENT SAMPLE ===")
    for split, s in summaries.items():
        print(f"\n{split.upper()}")
        for k, v in s.items():
            print(f"{k}: {v}")
    print("\nSelection manifest:", out_csv)
    print("Summary:", summary_path)
    print("Source data and caches were not modified.")


if __name__ == "__main__":
    main()
