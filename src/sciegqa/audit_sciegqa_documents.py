import csv, json, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data/processed/full_corpus_line_windows"
CACHES = ROOT / "data/processed/embeddings/bge_m3"
MANIFEST = ROOT / "metadata/splits/document_split_manifest.csv"
OUT = ROOT / "metadata/sampling_audit/document_quality_audit.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try: rows.append(json.loads(line))
                except Exception as e: raise ValueError(f"{path} line {n}: {e}")
    return rows

def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def cache_status(path, docdir):
    if not path.exists(): return "missing"
    try:
        cs = [x for x in read_jsonl(docdir/"candidates.jsonl") if (x.get("text") or "").strip()]
        qs = [x for x in read_jsonl(docdir/"questions.jsonl") if (x.get("query") or "").strip()]
        with np.load(path, allow_pickle=False) as z:
            required = ["doc_name","candidate_ids","candidate_text_sha256","candidate_embeddings",
                        "question_ids","question_text_sha256","question_embeddings"]
            if any(k not in z.files for k in required): return "invalid_fields"
            if str(z["doc_name"][0]) != docdir.name: return "invalid_doc_name"
            if z["candidate_ids"].tolist() != [x["candidate_id"] for x in cs]: return "invalid_candidate_ids"
            if z["candidate_text_sha256"].tolist() != [sha(x["text"]) for x in cs]: return "invalid_candidate_hashes"
            if z["question_ids"].tolist() != [x["question_id"] for x in qs]: return "invalid_question_ids"
            if z["question_text_sha256"].tolist() != [sha(x["query"]) for x in qs]: return "invalid_question_hashes"
            ce, qe = z["candidate_embeddings"], z["question_embeddings"]
            if ce.shape != (len(cs),1024) or qe.shape != (len(qs),1024): return "invalid_shapes"
            if ce.dtype != np.float16 or qe.dtype != np.float16: return "invalid_dtype"
            if not np.isfinite(ce).all() or not np.isfinite(qe).all(): return "invalid_nonfinite"
        return "valid"
    except Exception as e: return "invalid_" + type(e).__name__

with MANIFEST.open(encoding="utf-8", newline="") as f:
    manifest = {r["doc_name"]:r for r in csv.DictReader(f)}

rows = []
for split in ("train","validation"):
    base = CORPUS/split/"documents"
    for rp in sorted(base.glob("*/document_report.json")):
        d = rp.parent
        try:
            rep = json.loads(rp.read_text(encoding="utf-8"))
            qs = read_jsonl(d/"questions.jsonl")
            cs = read_jsonl(d/"candidates.jsonl")
            ls = read_jsonl(d/"question_labels.jsonl")
            qids = {x.get("question_id") for x in qs}
            cids = {x.get("candidate_id") for x in cs}
            badq = sum(x.get("question_id") not in qids for x in ls)
            badc = sum(x.get("candidate_id") not in cids for x in ls)
            issue = ""
            if badq or badc: issue = f"bad_label_refs_q{badq}_c{badc}"
            if len(qs) != rep.get("question_count"): issue += "_question_count_mismatch"
            if len(cs) != rep.get("candidate_count"): issue += "_candidate_count_mismatch"
            m = manifest.get(d.name,{})
            row = {
                "split":split,"doc_name":d.name,"category":m.get("categories",""),
                "manifest_question_count":m.get("question_count",""),
                "report_status":rep.get("status"),"page_count":rep.get("page_count"),
                "question_count":rep.get("question_count"),"candidate_count":rep.get("candidate_count"),
                "label_record_count":rep.get("label_record_count"),
                "positive_question_count":rep.get("positive_question_count"),
                "evidence_annotation_count":rep.get("evidence_annotation_count"),
                "coverage_iou_050":rep.get("annotation_coverage_iou_0_50"),
                "coverage_iou_010":rep.get("annotation_coverage_iou_0_10"),
                "empty_query_count":sum(not (x.get("query") or "").strip() for x in qs),
                "bad_label_question_refs":badq,"bad_label_candidate_refs":badc,
                "cache_status":cache_status(CACHES/split/f"{d.name}.npz",d),
                "actual_questions":len(qs),"actual_candidates":len(cs),"actual_labels":len(ls),
                "text_candidates":(rep.get("candidate_types") or {}).get("text",0),
                "paragraph_candidates":(rep.get("candidate_types") or {}).get("paragraph",0),
                "line_window_candidates":(rep.get("candidate_types") or {}).get("text_line_window",0),
                "table_candidates":(rep.get("candidate_types") or {}).get("table",0),
                "image_candidates":(rep.get("candidate_types") or {}).get("image",0),
                "text_window_candidates":(rep.get("candidate_types") or {}).get("text_window",0),
                "issue":issue
            }
        except Exception as e:
            row={"split":split,"doc_name":d.name,"report_status":"audit_error","issue":repr(e)}
        rows.append(row)

fields=sorted({k for r in rows for k in r})
with OUT.open("w",encoding="utf-8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

for split in ("train","validation"):
    sub=[r for r in rows if r["split"]==split]
    print(f"\n=== {split.upper()} ===")
    print("Documents audited:",len(sub))
    for key in ("success","failed","audit_error"):
        print(f"Report {key}:",sum(r.get("report_status")==key for r in sub))
    from collections import Counter
    print("Cache statuses:",dict(Counter(r.get("cache_status","not_checked") for r in sub)))
    print("Questions:",sum(r.get("actual_questions",0) or 0 for r in sub))
    print("Candidates:",sum(r.get("actual_candidates",0) or 0 for r in sub))
    print("Empty-query records:",sum(r.get("empty_query_count",0) or 0 for r in sub))
    print("Label reference issues:",sum((r.get("bad_label_question_refs",0) or 0)+(r.get("bad_label_candidate_refs",0) or 0) for r in sub))
    print("Categories:",dict(Counter(r.get("category","") for r in sub)))
    print("Documents with issue field:",sum(bool(r.get("issue")) for r in sub))
print("\nFull per-document audit CSV:",OUT)
print("No documents were excluded or modified.")
