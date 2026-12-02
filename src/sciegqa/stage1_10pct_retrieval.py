#!/usr/bin/env python3
"""Sample-aware BM25/BGE-M3 evaluation and validation alpha sweep."""
import argparse, csv, hashlib, json, math, re
from collections import Counter
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data/processed/full_corpus_line_windows"
CACHES = ROOT / "data/processed/embeddings/bge_m3"
MANIFEST = ROOT / "metadata/sampling_10pct/document_selection_manifest.csv"
OUT = ROOT / "data/processed/stage1_10pct_retrieval"
MODEL = "BAAI/bge-m3"
DIM = 1024
KS = (1, 5, 10, 20, 50)
ALPHAS = [round(float(x), 2) for x in np.linspace(0, 1, 11)]
TOKEN = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")

def read_jsonl(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]

def sha(s): return hashlib.sha256(s.encode("utf-8")).hexdigest()
def toks(s): return TOKEN.findall(str(s).lower())
def pos(r): return bool(r) and (r.get("label") == 1 or str(r.get("label_status","")).lower() == "positive")
def unc(r):
    if not r: return False
    if str(r.get("label_status","")).lower() == "uncertain": return True
    v = r.get("max_iou")
    return r.get("label") is None and v is not None and .10 <= float(v) < .50

def norm(a):
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all(): raise ValueError("Non-finite score")
    lo, hi = float(a.min()), float(a.max())
    return np.zeros_like(a) if hi-lo <= 1e-12 else (a-lo)/(hi-lo)

def metric(ranked, positives):
    positives = set(positives)
    if not positives: return None
    rel = [int(x in positives) for x in ranked]
    first = next((i+1 for i,x in enumerate(rel) if x), None)
    out = {"mrr": 1/first if first else 0.0}
    for k in KS:
        dcg = sum(x/math.log2(i+2) for i,x in enumerate(rel[:k]))
        n = min(k, len(positives))
        idcg = sum(1/math.log2(i+2) for i in range(n))
        out[f"recall@{k}"] = sum(rel[:k])/len(positives)
        out[f"ndcg@{k}"] = dcg/idcg if idcg else 0.0
    return out

def avg(rows):
    if not rows: return {}
    keys = ["mrr"] + [f"{m}@{k}" for k in KS for m in ("recall","ndcg")]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}

def selected():
    with MANIFEST.open(encoding="utf-8") as f: rows = list(csv.DictReader(f))
    return {s: sorted(r["doc_name"] for r in rows if r["split"] == s and r["sampling_status"] == "selected") for s in ("train","validation")}

def load_doc(split, doc):
    folder = CORPUS / split / "documents" / doc
    candidates_all = read_jsonl(folder/"candidates.jsonl")
    questions = read_jsonl(folder/"questions.jsonl")
    label_rows = read_jsonl(folder/"question_labels.jsonl")
    candidates = [c for c in candidates_all if isinstance(c.get("text"),str) and c["text"].strip()]
    cache_path = CACHES / split / f"{doc}.npz"
    with np.load(cache_path, allow_pickle=False) as z:
        if int(z["schema_version"][0]) not in (1,2): raise ValueError(f"Schema mismatch {doc}")
        if str(z["doc_name"][0]) != doc or str(z["model_name"][0]) != MODEL or int(z["embedding_dimension"][0]) != DIM:
            raise ValueError(f"Cache metadata mismatch {doc}")
        ci, ch, ce = z["candidate_ids"].astype(str), z["candidate_text_sha256"].astype(str), z["candidate_embeddings"].astype(np.float32)
        qi, qh, qe = z["question_ids"].astype(str), z["question_text_sha256"].astype(str), z["question_embeddings"].astype(np.float32)
    if ce.shape != (len(ci),DIM) or len(ci)!=len(ch) or qe.shape!=(len(qi),DIM) or len(qi)!=len(qh):
        raise ValueError(f"Cache array shape mismatch {doc}")
    if not np.isfinite(ce).all() or not np.isfinite(qe).all(): raise ValueError(f"Non-finite cache {doc}")
    cm = {str(cid):(str(ch[i]),ce[i]) for i,cid in enumerate(ci)}
    qm = {str(qid):(str(qh[i]),qe[i]) for i,qid in enumerate(qi)}
    cvec=[]
    for c in candidates:
        cid=c["candidate_id"]
        if cid not in cm or cm[cid][0]!=sha(c["text"]): raise ValueError(f"Candidate ID/hash mismatch {doc}/{cid}")
        cvec.append(cm[cid][1])
    qvec={}
    for q in questions:
        qid=q["question_id"]; query=str(q.get("query",""))
        if not query.strip(): continue
        if qid not in qm or qm[qid][0]!=sha(query): raise ValueError(f"Question ID/hash mismatch {doc}/{qid}")
        qvec[qid]=qm[qid][1]
    labels={}
    for r in label_rows: labels.setdefault(r["question_id"],{})[r["candidate_id"]]=r
    return candidates, questions, labels, np.stack(cvec).astype(np.float32), qvec, len(candidates_all)

def evaluate(split, docs):
    questions_eval=[]; totals=Counter()
    print(f"\\n=== {split.upper()}: {len(docs)} selected documents ===", flush=True)
    for n,doc in enumerate(docs,1):
        cs,qs,labs,mat,qvec,alln=load_doc(split,doc)
        ids=[c["candidate_id"] for c in cs]
        bm=BM25Okapi([toks(c["text"]) for c in cs],k1=1.5,b=.75)
        totals["documents"]+=1; totals["questions"]+=len(qs); totals["all_candidate_rows"]+=alln; totals["text_candidates"]+=len(cs)
        totals["empty_query_questions"]+=sum(not str(q.get("query","")).strip() for q in qs)
        evaluable_doc=0
        for q in qs:
            qid=q["question_id"]; query=str(q.get("query",""))
            if not query.strip() or qid not in qvec: continue
            qlabels=labs.get(qid,{})
            positives={cid for cid in ids if pos(qlabels.get(cid))}
            if not positives:
                totals["questions_without_text_positive"]+=1
                continue
            braw=bm.get_scores(toks(query)); vraw=mat @ qvec[qid]
            bn=norm(braw); vn=norm(vraw)
            bo=sorted(range(len(ids)),key=lambda i:(-float(braw[i]),ids[i]))
            vo=sorted(range(len(ids)),key=lambda i:(-float(vraw[i]),ids[i]))
            questions_eval.append({"qid":qid,"doc":doc,"ids":ids,"positives":positives,"bm25":metric([ids[i] for i in bo],positives),"bge":metric([ids[i] for i in vo],positives),"bn":bn,"vn":vn})
            totals["evaluable_questions"]+=1; evaluable_doc+=1
            for cid in ids:
                r=qlabels.get(cid)
                if pos(r): totals["positive_text_judgments"]+=1
                elif unc(r): totals["uncertain_text_judgments"]+=1
                else: totals["unlabelled_or_other_text_judgments"]+=1
        print(f"[{n}/{len(docs)}] {doc}: {len(cs)} text candidates; {len(qs)} questions; {evaluable_doc} evaluable",flush=True)
    sweep=[]
    for alpha in ALPHAS:
        rows=[]
        for q in questions_eval:
            fused=alpha*q["bn"]+(1-alpha)*q["vn"]
            order=sorted(range(len(q["ids"])),key=lambda i:(-float(fused[i]),q["ids"][i]))
            rows.append(metric([q["ids"][i] for i in order],q["positives"]))
        sweep.append({"alpha":alpha,**avg(rows)})
    summary={"split":split,"sample":"10% document-level sample, seed 553","documents":totals["documents"],"questions_total":totals["questions"],"evaluable_questions":totals["evaluable_questions"],"empty_query_questions":totals["empty_query_questions"],"questions_without_text_positive":totals["questions_without_text_positive"],"all_candidate_rows":totals["all_candidate_rows"],"text_candidates_ranked":totals["text_candidates"],"positive_text_judgments":totals["positive_text_judgments"],"uncertain_text_judgments_retained_not_positive":totals["uncertain_text_judgments"],"unlabelled_or_other_text_judgments_retained_not_positive":totals["unlabelled_or_other_text_judgments"],"bm25_parameters":{"k1":1.5,"b":.75},"normalization":"per-question min-max to [0,1]","fusion":"alpha*BM25_minmax + (1-alpha)*BGE_M3_cosine_minmax","alpha_values":ALPHAS,"bm25":avg([q["bm25"] for q in questions_eval]),"bge_m3":avg([q["bge"] for q in questions_eval]),"hybrid_alpha_sweep":sweep,"evaluation_note":"Macro-averaged over questions with at least one confirmed positive text candidate. Empty-query and no-positive-text questions excluded from text metrics. Uncertain/unlabelled candidates remain ranked but are not positives. Sampled development results, not hidden-test performance."}
    out=OUT/split; out.mkdir(parents=True,exist_ok=True)
    (out/"retrieval_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    with (out/"per_question_metrics.jsonl").open("w",encoding="utf-8") as f:
        for q in questions_eval: f.write(json.dumps({"question_id":q["qid"],"doc_name":q["doc"],"bm25":q["bm25"],"bge_m3":q["bge"]})+"\\n")
    print("\\nSUMMARY",json.dumps({k:summary[k] for k in ("documents","questions_total","evaluable_questions","text_candidates_ranked","bm25","bge_m3","hybrid_alpha_sweep")},indent=2),flush=True)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("train","validation","both"),default="both")
    a=p.parse_args(); docs=selected(); summaries={}
    for s in (("train","validation") if a.split=="both" else (a.split,)):
        summaries[s]=evaluate(s,docs[s])
    if "validation" in summaries:
        sweep=summaries["validation"]["hybrid_alpha_sweep"]
        best=max(sweep,key=lambda x:(x["ndcg@10"],x["mrr"],x["recall@10"]))
        result={"selection_split":"validation","rule":"maximum macro nDCG@10; ties broken by MRR then Recall@10","selected_alpha":best["alpha"],"selected_metrics":best,"warning":"Validation-selected hyperparameter; not an unbiased test result."}
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/"selected_alpha.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        print("\\nVALIDATION SELECTED ALPHA",json.dumps(result,indent=2),flush=True)

if __name__=="__main__": main()
