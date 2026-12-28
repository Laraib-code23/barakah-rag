# Barakah Bakers Policy Q&A — RAG Assignment 6

A grounded, citation-backed Question-Answering system built from scratch (no LangChain, LlamaIndex, or external RAG frameworks) over Barakah Bakers' Markdown policy documents (31 chunks). It retrieves the most relevant chunks, answers strictly from those sources with exact citations, and refuses with `"I don't know"` when the documents do not support an answer.

## Credits & Program
- **Author:** Laraib Huma (`Laraib-code23`)
- **Program:** Agentic AI (Cohort 37), Institute of Emerging Careers (IEC)
- **Trainer:** Sir Talha Khan
- **Facilitator / Collaborator:** Tanzeel Ahmad

## Evaluation Results (`k = 5`, 31 Chunks, 20 Golden Questions)
Evaluated using `eval.py` against `golden.json` (17 answerable questions across `direct`, `paraphrase`, `exact_term`, and `multi_part` types, plus 3 `must_refuse` questions).

| Run | Retriever | Recall@5 | Missed Question(s) | Refusal Top Score Range (Q18–Q20) |
|-----|-----------|----------|--------------------|-----------------------------------|
| **v0** | Vector cosine (`all-MiniLM-L6-v2` + NumPy) | **16/17 = 0.94** | Q8 (`paraphrase`: melted cake report window) | `0.513 – 0.544` |
| **v1** | Hybrid (Vector + BM25 + RRF) | **16/17 = 0.94** | Q11 (`paraphrase`: phone number sharing) | `0.031 – 0.033` |

### Key Takeaways
- Both `v0` (dense vector cosine) and `v1` (hybrid BM25 + RRF) achieved **16/17 = 0.94 Recall@5** on the 31-chunk Markdown policy corpus, but missed different paraphrase questions:
  - `v0` missed **Q8** (*"My cake arrived melted. How long do I have to tell you about it?"*).
  - `v1` recovered Q8 via hybrid ranking, but missed **Q11** (*"Will my phone number be given to other companies?"*).
- **Score scale difference:** `v0` returns cosine similarity scores (`0.513–0.544` on refusal queries), while `v1` returns RRF rank-fusion scores (`0.031–0.033`). Because scales differ, refusal relies on strict groundedness enforcement in the generator rather than a single raw score cutoff.
- All three out-of-scope questions (Q18–Q20) safely returned `"I don't know"` with empty citations (`[]`).

## Sample Verified Outputs

### 1. Direct Query
Command: `python rag.py "What advance deposit is required for custom cakes?" --no-log`
```json
{
  "answer": "All custom orders require a 50% advance deposit to confirm the baking slot.",
  "citations": [
    {
      "source_file": "Custom_Orders_FAQ.md",
      "chunk_id": "Custom_Orders_FAQ.md#0"
    },
    {
      "source_file": "Custom_Orders_FAQ.md",
      "chunk_id": "Custom_Orders_FAQ.md#1"
    },
    {
      "source_file": "Payment & Invoices Policy.md",
      "chunk_id": "Payment & Invoices Policy.md#0"
    },
    {
      "source_file": "Payment & Invoices Policy.md",
      "chunk_id": "Payment & Invoices Policy.md#1"
    }
  ]
}
2. Paraphrase Query
Command: python rag.py "Can I get a cake made without eggs?" --no-log

JSON

Tree

Code

{

Copy path
answer
:
"Yes, eggless options are available for most sponge flavors upon request with no extra lead time."

Copy path

citations
:
[

Copy path

0
:
{

Copy path
source_file
:
"Custom_Orders_FAQ.md"

Copy path
chunk_id
:
"Custom_Orders_FAQ.md#2"

Copy path

1
:
{

Copy path
source_file
:
"Allergens & Ingredients Information.md"

Copy path
chunk_id
:
"Allergens & Ingredients Information.md#1"

Copy path
3. Multi-Part Query
Command: python rag.py "What deposit is needed for a bulk event order, and what happens to it if I cancel 3 business days before the event?" --no-log

JSON

Tree

Code

{

Copy path
answer
:
"Bulk and event orders require a 30% advance deposit to secure the booking. If you cancel within 5 business days of the event, this 30% deposit is non-refundable."

Copy path

citations
:
[

Copy path

0
:
{

Copy path
source_file
:
"Bulk & event policy.md"

Copy path
chunk_id
:
"Bulk & event policy.md#1"

Copy path

1
:
{

Copy path
source_file
:
"Payment & Invoices Policy.md"

Copy path
chunk_id
:
"Payment & Invoices Policy.md#1"

Copy path

2
:
{

Copy path
source_file
:
"order_cancelation.md"

Copy path
chunk_id
:
"order_cancelation.md#1"

Copy path
4. Out-of-Scope Refusal Tests (Q18–Q20)
All three returned the exact refusal JSON:

python rag.py "Who is the owner of Barakah Bakers?" --no-log

python rag.py "What is the price of a 2 lb Red Velvet cake?" --no-log

python rag.py "Does Barakah Bakers have a loyalty points or rewards program?" --no-log

JSON

Tree

Code
{
  "answer": "I don't know",
  "citations": []
}
Architecture
Plaintext
docs/ (Markdown policy files -> 31 chunks)
        |
        v
[1. Chunking & Embeddings]  -- all-MiniLM-L6-v2 -> cache/vectors.npz + cache/chunks.json
        |
        v
[2. Retrieval (k = 5)]      -- v0: NumPy cosine similarity
        |                      v1: Hybrid (BM25 + Vector via RRF)
        v
[3. Grounded Generation]    -- Gemini API + strict JSON citations or "I don't know" refusal
        |
        v
CLI (rag.py) / Evaluation (eval.py)
Setup & Reproduction
PowerShell
# Activate virtual environment
.venv\Scripts\activate

# Install dependencies
uv pip install -r requirements.txt

# Add GEMINI_API_KEY in .env (do not commit)
# Run evaluation
python eval.py --golden golden.json -k 5 --mode v0
python eval.py --golden golden.json -k 5 --mode v1

# Run sample queries
python rag.py "What advance deposit is required for custom cakes?" --no-log
python rag.py "Can I get a cake made without eggs?" --no-log
python rag.py "Who is the owner of Barakah Bakers?" --no-log
## Demo Video
- **2-minute walkthrough (cited answers, multi-part query & refusal):** [Watch Demo Video](<PASTE_YOUR_UNLISTED_YOUTUBE_OR_GOOGLE_DRIVE_LINK>)
