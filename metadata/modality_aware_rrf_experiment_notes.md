
# Modality-Aware RRF Experiment

## Objective
Investigate whether separating text and image retrieval pools before rank fusion improves fine-grained evidence region ranking.

## Method
- Text candidates: BM25 and BGE-M3.
- Image candidates: CLIP.
- Text fusion: mean of BM25 and BGE-M3 reciprocal-rank scores.
- Image fusion: CLIP reciprocal-rank score.
- Final ranking: merge modality-specific candidate scores.

## Pilot Dataset
- Questions: 13
- Unique candidate regions: 1,054
- Unique text candidates: 1,049
- Unique image candidates: 5
- Manually corrected judgments: 25

## Original-Label Evaluation

| Metric | Multimodal RRF | Modality-Aware RRF |
|---|---:|---:|
| Recall@1 | 0.0769 | 0.1026 |
| Recall@5 | 0.1821 | 0.2115 |
| Recall@10 | 0.3410 | 0.2910 |
| Recall@20 | 0.4167 | 0.4436 |
| Recall@50 | 0.5769 | 0.5769 |
| MRR | 0.2021 | 0.3049 |
| nDCG@5 | 0.1473 | 0.1923 |
| nDCG@10 | 0.2125 | 0.2301 |

## Corrected Judged-Pool Evaluation

| Metric | Multimodal RRF | Modality-Aware RRF |
|---|---:|---:|
| Recall@1 | 0.80 | 0.60 |
| Recall@5 | 1.00 | 1.00 |
| MRR | 0.90 | 0.80 |
| nDCG@10 | 0.9262 | 0.8524 |

These metrics use five manually reviewed questions and a small judged pool per question. They must not be presented as full-benchmark performance.

## Relevant Candidate Rank Comparison

| Question | Evidence | Old rank | New rank |
|---|---|---:|---:|
| train_7671 | 2008 growth graph | 47 | 9 |
| train_7672 | Ship-length paragraph | 11 | 17 |
| train_12265 | 2010 growth graph | 41 | 2 |
| train_12266 | 2019 growth graph | 41 | 1 |
| train_12267 | Wind database text | 1 | 2 |

## Interpretation
Modality-aware fusion substantially improves the full-document ranks of three manually verified graph candidates. The relevant ship-length paragraph and Wind database text move slightly lower.

The judged-pool ordering is unchanged for four of five questions. The Wind database candidate moves from first to second for train_12267.

## Limitations
- Only 13 pilot questions.
- Only five questions have corrected manual judgments.
- The manually judged pool is incomplete.
- Modality-specific reciprocal-rank scores are not learned or statistically calibrated.
- These results do not establish generalization to the complete benchmark.

## Conclusion
Retain modality-aware RRF as an experimental fusion variant for subsequent comparison. Do not replace the original multimodal RRF baseline or claim benchmark-level superiority until broader evaluation is completed.

## Output Artifacts
- data/processed/pilot/modality_aware_rrf_results.json
- data/processed/pilot/modality_aware_rrf_question_results.csv
- data/processed/pilot/modality_aware_rrf_candidate_ranks.csv
