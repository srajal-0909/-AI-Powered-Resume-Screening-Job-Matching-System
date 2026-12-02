# Resume Screening and Job Matching System

An NLP and semantic search system for parsing PDF resumes, extracting job requirements, scoring candidate-job fit with Hugging Face sentence embeddings and Scikit-learn TF-IDF, ranking applicants, and generating skill-gap recommendations via a FastAPI service and CLI.

## Project Structure

```text
.
├── main.py                        # CLI entrypoint (init-data, evaluate, match, serve)
├── notebooks/
│   └── resume_job_matching.ipynb  # Executed walkthrough with rankings, API & plots
├── requirements.txt
├── data/
│   ├── resumes/                   # 6 sample PDF candidate resumes
│   ├── jobs/                      # 3 sample job descriptions
│   └── eval_benchmark.json        # Ground-truth candidate relevance grades
├── src/
│   ├── config.py                  # Weights, skill taxonomy, transferable skill map
│   ├── sample_data.py             # Generates selectable-text PDF resumes & job specs
│   ├── pdf_parser.py              # PDF text extraction (pypdf) & section segmentation
│   ├── extractor.py               # spaCy + regex extraction for contact, skills, years
│   ├── matcher.py                 # Hybrid semantic/skill/experience/TF-IDF ranker
│   ├── api.py                     # FastAPI endpoints (/health, /parse-resume, /match, /rank-candidates)
│   └── evaluate.py                # NDCG@K, MRR, Precision@2, Spearman evaluation & plots
├── tests/
│   └── test_screening.py          # Unit tests + FastAPI TestClient integration tests
└── reports/                       # Ranking CSVs, JSON summary, and figures
```

## How Matching Works

1. **PDF & NLP Extraction (`src/pdf_parser.py`, `src/extractor.py`)**:
   - Extracts normalized text from `.pdf` files using `pypdf` and segments resumes into `summary`, `experience`, `skills`, and `education`.
   - Identifies candidate names (via spaCy `en_core_web_sm` NER with top-line fallback), email, phone, profile links, canonicalized skills (resolving aliases such as `k8s` -> `Kubernetes`, `postgres` -> `PostgreSQL`, `sklearn` -> `Scikit-learn`), and years of experience from explicit mentions and merged employment date spans.
   - Splits job descriptions into required vs. preferred qualifications and extracts minimum experience targets.
2. **Hybrid Semantic Scoring (`src/matcher.py`)**:
   - **Semantic Similarity (`0.45`)**: Cosine similarity using `sentence-transformers/all-MiniLM-L6-v2` weighted across full resume (`0.40`) and experience/summary sections (`0.60`).
   - **Weighted Skill Coverage (`0.35`)**: Matches candidate skills against JD requirements (`2x` weight for required skills, `1x` for preferred skills).
   - **Experience Fit (`0.10`)**: Ratio of extracted years to requested minimum years (capped at `1.0`).
   - **TF-IDF Lexical Similarity (`0.10`)**: Scikit-learn `TfidfVectorizer` (1–2 ngrams) cosine similarity.
3. **Skill Gap & Recommendations**:
   - Lists matched skills, missing required/preferred skills, transferable adjacent skills (e.g., `FAISS` <-> `Chroma`, `PyTorch` <-> `TensorFlow`, `Docker` <-> `Kubernetes`), and targeted resume improvement recommendations.

## Evaluation Results

Evaluated across 3 job descriptions and 6 PDF resumes against graded relevance labels (`0` to `3`):

| Ranking Method | NDCG@3 | NDCG@6 | MRR | Precision@2 | Spearman rho |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF Only | 1.0000 | 0.9972 | 1.0000 | 1.0000 | 0.9318 |
| Semantic Embeddings (MiniLM) | 0.9817 | 0.9804 | 1.0000 | 0.6667 | 0.8729 |
| Hybrid Matcher | 1.0000 | 0.9972 | 1.0000 | 1.0000 | 0.9318 |

Embedding-only similarity dropped `Precision@2` to `0.6667` when a junior candidate had high keyword overlap in ML/NLP prose without meeting required years or database skills; combining semantic embeddings with skill coverage and experience fit restored `Precision@2 = 1.0000` and `NDCG@3 = 1.0000`.

Sample top matches per role (`reports/candidate_rankings.csv`):
- **Senior NLP & RAG Engineer**: #1 Ananya Sharma (`74.50`), #2 Carlos Mendez (`57.38`)
- **Machine Learning Data Scientist - Risk & Fraud**: #1 Rohan Patel (`79.83`), #2 Ananya Sharma (`63.91`)
- **Senior Backend & MLOps Platform Engineer**: #1 Maya Lin (`78.17`), #2 Ananya Sharma (`57.10`)

Diagnostic plots in `reports/figures/`:
- `ranking_evaluation.png`
- `candidate_score_breakdown.png`

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate sample PDFs, evaluate ranking, or match a job description from CLI:

```bash
python main.py init-data
python main.py evaluate
python main.py match --job data/jobs/senior_nlp_rag_engineer.txt
```

Start the FastAPI service:

```bash
python main.py serve --port 8000
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs` with endpoints:
- `GET /health`
- `POST /parse-resume`
- `POST /match`
- `POST /rank-candidates`
- `POST /rank-sample-pool`

Run tests:

```bash
python -m pytest -v
```
