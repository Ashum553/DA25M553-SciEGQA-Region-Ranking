# SciEGQA: Document Region Ranking for Question-Grounded Evidence Retrieval

**Student:** Ashutosh Kumar Mishra  
**Enrollment Number:** DA25M553  
**Programme:** Department of Data Science and Artificial Intelligence, IIT Madras

## 1. Project Overview

This project focuses on ranking fine-grained regions of scientific documents according to their relevance to a natural-language question.

The candidate regions include:
- Text blocks
- Figures
- Tables

The project uses the SciEGQA dataset.

## 2. Proposed Methodology

The proposed system uses a two-stage hybrid retrieval and reranking approach.

1. BM25 for lexical retrieval.
2. BGE-M3 for semantic retrieval.
3. CLIP for visual similarity.
4. Layout and candidate-type features.
5. A lightweight MLP for final reranking.

## 3. Evaluation

The system will be evaluated using:

- Recall@k
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@k)

Baselines, ablation studies, error analysis and qualitative analysis will also be conducted.

## 4. Technology Stack

- Python
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- BM25
- CLIP
- PyMuPDF
- NumPy
- Pandas
- Scikit-learn
- Docker

## 5. Dataset

SciEGQA:
https://huggingface.co/datasets/Yuwh07/SciEGQA-Bench

Training dataset:
https://huggingface.co/datasets/Yuwh07/SciEGQA-Train

## 6. Project Status

Currently under development.

Experimental results will be added after implementation and evaluation.

## 7. Repository Structure

- data/: Dataset files and processed data
- src/: Main implementation
- scripts/: Execution scripts
- configs/: Configuration files
- notebooks/: Exploratory analysis
- tests/: Unit tests
- results/: Experimental results
- reports/: Project reports
- figures/: Visualizations
- docker/: Container configuration

## 8. Reproducibility

Installation instructions, execution commands and experimental configurations will be documented as the project develops.
