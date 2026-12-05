# LLM-Enhanced E-commerce Recommender System

A hybrid recommendation system combining **Alternating Least Squares (ALS)** with local Large Language Models for semantic reranking and personalized product explanations.

Developed as an academic project for the TWEB course.

## Overview

The system generates 20 candidate products using collaborative filtering, evaluates their semantic relevance using a local LLM, and returns 10 final recommendations with personalized explanations. A Streamlit application allows users to compare recommendations before and after reranking.

## Architecture

```mermaid
flowchart TD
    A[Amazon Reviews 2023] --> B[Data preprocessing]
    B --> C[ALS candidate generation]
    B --> D[User history and product catalog]
    C --> E[20 candidates]
    E --> F[Baseline Top 10]
    E --> G[Qwen2.5 3B semantic scoring]
    D --> G
    G --> H[Hybrid ranking]
    E --> H
    H --> I[Hybrid Top 10]
    I --> J[Qwen2.5 7B explanation generation]
    D --> J
    F --> K[Streamlit application]
    I --> K
    J --> K
```

The hybrid ranking combines min-max normalized ALS scores with LLM scores scaled from 0–10 to 0–1:

**Hybrid score = (1 − λ) × ALS score + λ × LLM score**

The weight λ = 0.5 was selected on the validation dataset. Explanations use evidence selected from user history and product metadata. Structural validation, retries and fallbacks improve reliability but do not guarantee factual correctness.

## Dataset

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) — Musical Instruments category.

| Characteristic | Value |
| --- | ---: |
| Cleaned interactions | 2,983,572 |
| Unique users after cleaning | 1,762,592 |
| Unique interacted products after cleaning | 213,555 |
| ALS training users | 37,203 |
| ALS training products | 15,870 |
| Positive ALS training interactions | 275,666 |
| Eligible test users | 5,813 |

Preprocessing includes data cleaning, metadata integration, a chronological 70/10/20 train/validation/test split, iterative 5-core filtering on training interactions, and construction of user histories. Ratings of at least 4 are considered positive. Test interactions are held out from training and user profiles.

## Technology Stack

| Component | Technology |
| --- | --- |
| Language | Python 3.12 |
| Data processing | Pandas, NumPy, DuckDB, PyArrow |
| Collaborative filtering | implicit ALS, SciPy |
| Semantic scoring | Qwen2.5:3b |
| Explanation generation | Qwen2.5:7b |
| Explanation evaluation | Qwen3:4b |
| Local inference | Ollama |
| Web application | Streamlit |
| Validation and testing | JSON Schema, Pytest |

## Project Structure

```text
ecommerce-llm-recommender/
├── app/               # Streamlit interface
├── data/              # Raw and processed datasets (local)
├── models/            # ALS models and mappings
├── prompts/           # LLM instructions
├── results/           # Experimental results
├── src/               # Recommendation and evaluation pipeline
├── tests/             # Unit tests
├── config.yaml        # Experiment configuration
├── requirements.txt   # Python dependencies
└── README.md
```

Raw and processed datasets, model binaries, local databases, virtual environments and archived experiments are excluded from version control.

## Installation

Install Python 3.12 and [Ollama](https://ollama.com/). From the repository root, create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download the local models:

```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
ollama pull qwen3:4b
```

Ensure Ollama is running at `http://localhost:11434`. Qwen3:4b is only required for offline explanation evaluation.

## Reproducing the Pipeline

Download `Musical_Instruments.jsonl` and `meta_Musical_Instruments.jsonl` from the [dataset repository](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) and place the uncompressed files in `data/raw/`. Create the directory if needed.

Run the following commands from the project root:

```bash
python src/preprocessing.py
python src/train_als.py
python src/als_tuning.py
python src/baseline_evaluation.py
python src/llm_weight_tuning.py
python src/llm_evaluation.py --mode pilot
python src/llm_evaluation.py --mode full
```

The final ALS configuration uses 64 latent factors, 30 iterations, regularization of 0.05 and alpha of 10. The hybrid weight is 0.5.

To evaluate explanation quality:

```bash
python src/explanation_evaluation.py --mode prepare
python src/explanation_judge.py --mode full
python src/explanation_evaluation.py --mode evaluate
```

Evaluation scripts may reuse existing cached results. Back up existing outputs before attempting a fresh experiment. The preparation step requires that its annotation output does not already exist.

## Running the Application

After preparing the datasets, trained model, mappings and saved recommendation artifacts, run:

```bash
streamlit run app/app.py
```

Open [http://localhost:8501](http://localhost:8501).

The interface supports saved recommendations and live generation for users known to ALS. It displays the baseline Top 10, hybrid Top 10 with explanations, and a comparison of ranking positions and scores. Saved and live modes use different temporal exclusion policies. Scores are relative ranking values, not purchase probabilities.

## Experimental Results

The final experiment compares both approaches on the same 100 test users sampled with seed 42, using identical candidate sets and held-out positive interactions.

| Metric | ALS | ALS + LLM |
| --- | ---: | ---: |
| Precision@5 | 0.006000 | 0.008000 |
| Recall@5 | 0.008929 | 0.012262 |
| NDCG@5 | 0.008409 | 0.010430 |
| Precision@10 | 0.006000 | 0.006000 |
| Recall@10 | 0.027262 | 0.027262 |
| NDCG@10 | 0.014598 | 0.014893 |
| Median latency | 5.012 ms | 29.003 s |
| Mean latency | 5.357 ms | 43.685 s |

The hybrid approach improved ranking metrics at K=5, but absolute improvements were small. Statistical superiority was not established. Mean Candidate Recall@20 was 4.20%, limiting the potential benefit of reranking.

### Explanation Quality

Of the 1,000 generated explanations, 100 were sampled for automated evaluation using Qwen3:4b as an LLM judge.

| Metric | Result |
| --- | ---: |
| Structural validity (all 1,000) | 100% |
| Mean relevance | 2.65/5 |
| Supported claims | 142/230 |
| Claim-level faithfulness | 61.74% |
| Claim-level hallucination rate | 38.26% |
| Explanations with unsupported claims | 67% |

These semantic quality estimates have not been independently validated by human annotators.

## Limitations

- Sparse interactions and low candidate recall limit reranking effectiveness.
- The system does not support completely new users without interaction history.
- Local LLM inference introduces substantial latency.
- Generated explanations may contain unsupported assumptions despite evidence grounding.
- Evaluation is limited to one product category and a small test sample.
- Catalog and rating snapshots may contain temporal inconsistencies.

## Testing

```bash
python -m pytest tests -v
```

## References

- [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)
- Hu, Koren and Volinsky (2008), *Collaborative Filtering for Implicit Feedback Datasets*.
- [implicit](https://github.com/benfred/implicit)
- [Qwen](https://huggingface.co/Qwen)
- [Ollama](https://ollama.com/)
- [Streamlit](https://docs.streamlit.io/)
