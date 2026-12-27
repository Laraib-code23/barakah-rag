# Barakah Bakers Policy Q&A — RAG Evaluation (Assignment 6)

A grounded Question-Answering system built from scratch over Barakah Bakers' Markdown policy documents (`docs/`). It compares dense vector retrieval (`v0`) against hybrid retrieval combining BM25 and Reciprocal Rank Fusion (`v1`), evaluated on a 20-question golden test set (`golden.json`).

---

## Retrieval Evaluation Results (`k = 5`, 20 Golden Questions)

Evaluated using `eval.py` against `golden.json` (17 answerable questions across `direct`, `paraphrase`, `exact_term`, and `multi_part` categories, plus 3 `must_refuse` questions).

| Run | Retriever | Recall@5 | Missed Question | Refusal Top Score Range (Q18–Q20) |
|-----|-----------|----------|-----------------|-----------------------------------|
| **v0** | Vector cosine (`all-MiniLM-L6-v2` + NumPy) | **16/17 = 0.94** | Q8 (`paraphrase`: melted cake report window) | `0.513 – 0.544` |
| **v1** | Hybrid (Vector + BM25 + RRF) | **16/17 = 0.94** | Q11 (`paraphrase`: phone number sharing) | `0.031 – 0.033` |

### Key Observations
- **Semantic vs. lexical trade-off:** Adding BM25 via Reciprocal Rank Fusion (RRF) fixed **Q8** (lifting the melted-cake reporting window chunk into the top 5). However, **Q11** slipped outside the top 5 because it is a pure paraphrase with low exact keyword overlap against the privacy policy chunk.
- **Score scale difference:** `v0` produces cosine similarity scores (`0–1`), whereas `v1` produces RRF scores (`1 / (k + rank)`), so refusal checks rely on groundedness verification in the generator rather than a single raw score threshold.
- **Corpus:** 31 chunks created from the Markdown documents in `docs/` (`chunk_size = 800`, `overlap = 150`).

---

## Architecture

- **Chunking & Caching (`rag.py`):** Splits `.md` files in `docs/` into overlapping chunks (`800` chars, `150` overlap), embeds them with `sentence-transformers/all-MiniLM-L6-v2`, and caches them to `cache/vectors.npz` and `cache/chunks.json`.
- **v0 Retriever (`rag.py`):** Pure NumPy cosine similarity over normalized embeddings.
- **v1 Retriever (`hybrid.py`):** From-scratch `BM25Index` combined with vector cosine rankings using Reciprocal Rank Fusion (RRF).
- **Generation (`rag.py`):** Uses Gemini 3.1 Flash-Lite with Pydantic structured outputs (`RagAnswer`) for exact citations (`source_file`, `chunk_id`) and `"I don't know"` refusals.
- **Evaluation (`eval.py`):** Computes Recall@5 for answerable questions (Q1–Q17) and reports top retrieval scores for out-of-scope refusal questions (Q18–Q20).

---

## Setup & How to Run

### 1. Create environment & install dependencies
```bash
uv venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

uv pip install -r requirements.txt
