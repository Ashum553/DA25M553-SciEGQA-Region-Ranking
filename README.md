# SciEGQA: Document Region Ranking for Question-Grounded Evidence Retrieval

**Student:** Ashutosh Kumar Mishra  
**Enrollment Number:** DA25M553  
**Programme:** Department of Data Science and Artificial Intelligence, IIT Madras

## 1. Project Overview

This project investigates fine-grained evidence retrieval from scientific documents. Given a natural-language question, the system retrieves and ranks relevant document regions rather than treating an entire PDF page as the retrieval unit.

Candidate regions include:
- Text blocks and paragraphs
- Text-line windows and text windows
- Tables
- Figures and images

The project uses the [SciEGQA benchmark](https://huggingface.co/datasets/Yuwh07/SciEGQA-Bench) and its associated [training dataset](https://huggingface.co/datasets/Yuwh07/SciEGQA-Train).

## 2. Methodology

The implemented system combines lexical, semantic and visual retrieval with feature-based reranking.

### Stage 1: Text retrieval
- BM25 lexical retrieval.
- BGE-M3 semantic retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Top-50 candidate shortlist.

### Stage 2: Visual retrieval
- CLIP-based image and question similarity.
- Visual candidate retrieval.
- Top-20 visual candidates.

### Candidate fusion and reranking

Candidates from the retrieval stages are combined and represented using 18 features, including:
- Normalised BM25 and BGE-M3 scores.
- CLIP similarity features.
- Bounding-box coordinates and dimensions.
- Candidate-type indicators.
- Text-length features.
- Modality availability indicators.

The final ranker is a Multi-Layer Perceptron (MLP):

`18 → 64 → 32 → 1`

The model uses ReLU activations, dropout of 0.20 and a pairwise positive-unlabelled (PU) ranking objective.

Training uses development data, with validation-based model selection. The held-out benchmark is used for inference and evaluation, not model training.

## 3. Experimental Setup

### Dataset and benchmark

The benchmark evaluation uses:
- 80 scientific documents.
- 1,623 questions.
- 2,513 explicitly positive annotation records.
- 1,095 questions with at least one explicit positive annotation.

Unlabelled and uncertain annotations are not treated as confirmed negatives.

### Models

| Component | Model |
|---|---|
| Semantic retrieval | `BAAI/bge-m3` |
| Visual retrieval | `openai/clip-vit-base-patch32` |
| Lexical retrieval | BM25 |
| Final reranker | PyTorch MLP |

Model revision information is recorded in `MODEL_REVISIONS.txt`.

### MLP training configuration

| Parameter | Value |
|---|---:|
| Input features | 18 |
| Architecture | 18–64–32–1 |
| Dropout | 0.20 |
| Maximum epochs | 30 |
| Early stopping patience | 5 |
| Batch size | 1,024 |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Random seed | 553 |
| Gamma candidates | 0.5, 1.0, 2.0 |

## 4. Benchmark Results

The following are end-to-end macro-averaged benchmark results. Positives not retrieved into the candidate pool count as unretrieved.

| Method | R@1 | R@5 | R@10 | R@20 | MRR |
|---|---:|---:|---:|---:|---:|
| BM25 | 14.29 | 38.30 | 47.71 | 55.65 | 0.3697 |
| BGE-M3 | 11.97 | 33.89 | 42.72 | 50.66 | 0.3259 |
| Hybrid RRF | 13.70 | 43.10 | 57.61 | 71.18 | 0.3986 |
| Hybrid RRF + CLIP | 14.76 | 45.49 | 59.31 | 71.23 | 0.4098 |
| MLP reranker | **16.06** | 38.80 | 52.77 | 64.43 | **0.4294** |

*Recall and MRR are expressed as proportions multiplied by 100 for recall; MRR is shown as a decimal.*

The MLP achieves the strongest Recall@1 and MRR among these listed systems. Hybrid RRF + CLIP achieves stronger recall at larger cut-offs, illustrating the importance of candidate generation and ranking as separate components.

Additional ablation and error-analysis scripts are available under `src/sciegqa/`.

## 5. Evaluation Protocol

The evaluation reports:
- Recall@K: proportion of relevant candidates retrieved within the first K ranks.
- nDCG@K: ranking quality with position-sensitive gain.
- MRR: reciprocal rank of the first relevant candidate.

Two evaluation perspectives are distinguished:

**End-to-end evaluation:** Uses all explicitly positive benchmark annotations as the denominator. Relevant candidates missing from the retrieval pool count as unretrieved.

**Conditional candidate-pool evaluation:** Evaluates ranking among explicitly positive candidates that entered the retrieved candidate union.

Only explicit positive annotations count as relevant. Unlabelled, uncertain and missing annotations are not assumed to be negatives.

## 6. Repository Structure

```text
.
├── metadata/
│   ├── sampling_10pct/
│   ├── sampling_audit/
│   └── splits/
├── src/
│   └── sciegqa/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── requirements.txt
├── MODEL_REVISIONS.txt
├── create_sciegqa_10pct_sample.py
└── README.md
```

Dataset files, generated caches, model checkpoints and benchmark outputs are not committed to the repository. The metadata directory contains sampling, split and annotation documentation needed for reproducibility.

## 7. Installation

Use Python 3.11 and create a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The project uses PyTorch, Hugging Face Transformers, Sentence Transformers, PyMuPDF, NumPy, Pandas and Scikit-learn, among other dependencies.


## 8. Execution Workflow

Run all commands from the repository root. The workflow consists of development data preparation and MLP training, followed by held-out benchmark evaluation.

### 8.1 Development Corpus Preparation

Create the document split manifest:

```bash
python src/sciegqa/create_document_split.py
```

Build the full corpus for both splits:

```bash
python src/sciegqa/build_full_corpus.py --split train
python src/sciegqa/build_full_corpus.py --split validation
```

Generate BGE-M3 embedding caches:

```bash
python src/sciegqa/build_bge_m3_cache_10pct.py --split train
python src/sciegqa/build_bge_m3_cache_10pct.py --split validation
```

Generate the document quality audit and sample:

```bash
python src/sciegqa/audit_sciegqa_documents.py
python create_sciegqa_10pct_sample.py
```

### 8.2 Development Retrieval and MLP Training

Run Stage 1 retrieval and select the fusion parameter:

```bash
python src/sciegqa/stage1_10pct_retrieval.py
```

Export Stage 1 top-50 shortlists:

```bash
python src/sciegqa/export_stage1_shortlist_10pct.py --split train
python src/sciegqa/export_stage1_shortlist_10pct.py --split validation
```

Prepare positive-unlabelled candidates:

```bash
python src/sciegqa/prepare_mlp_pu_candidates.py
```

Generate visual crops and Stage 2 text crops:

```bash
python src/sciegqa/build_visual_crops_10pct.py --split train
python src/sciegqa/build_visual_crops_10pct.py --split validation

python src/sciegqa/build_stage2_text_crops_10pct.py --split train
python src/sciegqa/build_stage2_text_crops_10pct.py --split validation
```

Build CLIP caches:

```bash
python src/sciegqa/build_stage2_clip_cache_10pct.py --split train
python src/sciegqa/build_stage2_clip_cache_10pct.py --split validation
```

Run Stage 2 visual retrieval:

```bash
python src/sciegqa/stage2_visual_retrieval_10pct.py --split train
python src/sciegqa/stage2_visual_retrieval_10pct.py --split validation
```

Build fused features and train the MLP:

```bash
python src/sciegqa/build_mlp_fused_features.py
python src/sciegqa/train_mlp_pu_ranker.py
```

### 8.3 Held-out Benchmark Evaluation

After development training, prepare and run the held-out benchmark pipeline:

1. Build the benchmark corpus and BGE-M3 cache.
2. Run Stage 1 benchmark retrieval.
3. Generate benchmark text and visual crops.
4. Build the benchmark CLIP cache.
5. Run Stage 2 benchmark visual retrieval.
6. Build benchmark fused features using development normalization statistics.

Run MLP inference using the trained development checkpoint and evaluate the ranked candidates:

```bash
python src/sciegqa/build_mlp_fused_features_benchmark.py
python src/sciegqa/run_mlp_benchmark_inference.py
python src/sciegqa/evaluate_mlp_benchmark.py
```

The MLP is trained on development data only. The held-out benchmark is used for inference and evaluation, not for retraining.

The scripts use predefined input and output paths. Ensure that the required preceding outputs exist before running each stage.


## 9. Reproducibility and Data Availability

The repository includes:
- Python source code for retrieval, fusion, training and evaluation.
- Dependency versions in `requirements.txt`.
- Model revision information in `MODEL_REVISIONS.txt`.
- Sampling and document-split manifests in `metadata/`.
- Annotation correction and review metadata.

The original dataset and generated intermediate artefacts are not included in the Git repository. They must be obtained or regenerated before executing the complete pipeline.

For exact reproduction, use the same dataset versions, model revisions, preprocessing configuration, split manifests and generated intermediate artefacts.

## 10. Limitations

- Retrieval performance depends on candidate-pool coverage.
- Unlabelled annotations cannot safely be interpreted as negative examples.
- The benchmark contains a limited number of documents.
- Visual retrieval and text retrieval have different candidate coverage characteristics.
- The reported results should be interpreted in the context of the benchmark's explicit-positive annotation policy.

## 11. Project Status

Core retrieval, multimodal fusion, MLP reranking, benchmark evaluation, ablation and error-analysis implementations have been developed.

The repository provides the implementation and supporting metadata for the SciEGQA document-region ranking experiments.