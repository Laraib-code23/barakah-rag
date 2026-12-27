# RAG v0 — Barakah Bakers Customer Support

A minimal retrieval-augmented generation (RAG) CLI over 10 Markdown support documents for **Barakah Bakers** (no RAG framework). It chunks documents, embeds them once with `sentence-transformers/all-MiniLM-L6-v2`, caches the vectors locally, ranks the top-5 chunks via NumPy cosine similarity, and asks Gemini for a structured JSON answer with citations (or `"I don't know"` when unsupported).

## Project Structure

- `ask.py` — CLI entry point (`uv run ask.py "..."`)
- `docs/` — 10 sanitized Markdown customer support documents
- `examples.md` — 5 sample Q&A runs (including 1 refusal) with verified citations
- `pyproject.toml` — Dependencies for `uv`
- `.gitignore` — Excludes `.env`, virtualenvs, and generated `cache/` vectors

## Setup & Run

1. Add your API key to a local `.env` file (never commit this file):
   ```bash
   echo "GEMINI_API_KEY=your_key_here" > .env