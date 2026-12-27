# Barakah Bakers Policy Q&A — RAG from Scratch

A grounded, citation-backed Question-Answering system built completely from scratch (no LangChain, LlamaIndex, or heavy RAG frameworks) over Barakah Bakers' policy documents and a real-world PDF allergen guide. It retrieves the most relevant chunks, answers strictly from those sources with exact citations, and refuses with `"I don't know"` when the documents do not cover the question.

## Demo Video
- **2-minute walkthrough (cited answers + refusal):** [Watch Demo Video](<PASTE_YOUR_UNLISTED_YOUTUBE_OR_GOOGLE_DRIVE_LINK>)

---

## Results Summary (`k = 5`, 20 Golden Questions)

Evaluated using `eval.py` against `golden.json` (17 answerable questions across `direct`, `paraphrase`, `exact_term`, and `multi_part` types, plus 3 `must_refuse` questions).

| Run | Retriever | Recall@5 | Missed Question | Refusal Top Score Range (Q18–Q20) |
|-----|-----------|----------|-----------------|-----------------------------------|
| **v0** | Vector cosine (`all-MiniLM-L6-v2` + NumPy) | **16/17 = 0.94** | Q8 (`paraphrase`: melted cake report window) | `0.513 – 0.544` |
| **v1** | Hybrid (Vector + BM25 + RRF) | **16/17 = 0.94** | Q11 (`paraphrase`: phone number sharing) | `0.031 – 0.033` |

### Key Takeaways from Evaluation
- **Trade-off between semantic and lexical matching:** Adding BM25 via Reciprocal Rank Fusion (RRF) fixed **Q8** (lifting the melted-cake reporting window chunk into the top 5), while **Q11** slipped outside the top 5 because it is a pure paraphrase with low exact keyword overlap against the privacy policy chunk.
- **Score scale difference:** `v0` uses cosine similarity (`0–1`), whereas `v1` uses RRF scores (`1 / (k + rank)`), so refusal decisions rely on strict groundedness enforcement inside the generator rather than a single raw score threshold.
- **Safe refusal:** All 3 out-of-scope questions (Q18–Q20) return `"I don't know"` with empty citations (`[]`).

---

## Cost per Answer

Measured over the first 10 questions in `golden.json` using `cost.py` with `gemini-3.1-flash-lite`.

| Metric | Value |
|--------|-------|
| Average input tokens / answer | `<AVG_INPUT_TOKENS>` |
| Average output tokens / answer | `<AVG_OUTPUT_TOKENS>` |
| Estimated cost / answer (USD) | `$<AVG_COST_USD>` |

*(Pricing rates are configured directly in `cost.py` and can be updated if model pricing changes.)*

---

## The Problem
Standard LLM chatbots hallucinate bakery policies (refund windows, deposit rules, allergen safety) when they guess instead of reading official documents. This project solves that by building a transparent, measurable RAG pipeline that:
1. Chunks and cleans both Markdown (`.md`) and messy real-world PDF (`.pdf`) documents.
2. Grounds every answer in retrieved chunks with exact `source_file` and `chunk_id` citations.
3. Explicitly says `"I don't know"` when the answer is not supported by the corpus.
4. Measures retrieval quality reproducibly with a committed `golden.json` test set.

---

## Architecture

```text
docs/ (.md + .pdf)
        │
        ▼
[1. Ingestion & Cleanup]  ── rag.py (pypdf + regex hyphen/header/footer cleanup)
        │
        ▼
[2. Custom Chunker]       ── size=800 chars, overlap=150 chars
        │
        ▼
[3. Embeddings & Cache]   ── all-MiniLM-L6-v2 -> cache/vectors.npz + chunks.json
        │
        ▼
[4. Retrieval (k = 5)]    ── v0: NumPy cosine similarity
        │                    v1: hybrid.py (BM25 + Vector via RRF)
        ▼
[5. Grounded Generation]  ── Gemini 3.1 Flash-Lite + Pydantic RagAnswer schema
        │                    (strict citations or "I don't know" refusal)
        ▼
CLI (rag.py) / Web UI (app.py)
