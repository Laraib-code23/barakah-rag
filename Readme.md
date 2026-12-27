cBarakah Bakers Policy Q&A: RAG from scratch

Demo video (2 min):

Customer support ko har baar 10 policy documents kholne padte hain. Yeh tool kisi bhi sawaal ka jawab sirf in documents se deta hai, aur har jawab ke saath exact chunk ka citation dikhata hai. Jawab documents mein na ho to wo guess nahi karta, "I don't know" kehta hai. Chunker aur retriever khud likhe hain, koi RAG framework nahi.

Results

Golden set: golden.json, 20 questions (6 direct, 5 paraphrase, 3 exact term, 3 multi-part, 3 must-refuse). Recall@5 = answerable questions ka share jinke expected chunks mein se koi top 5 mein aaya (17 answerable questions).

| Run | Chunk size / overlap | Retriever | k | Recall@5 |
| v0 | 800 / 150 | Vector (MiniLM, cosine) | 5 | 16/17 = 0.94 |
| v1 | 800 / 150 | Hybrid (vector + BM25, RRF) | 5 | <eval ka number> |
| ... | <baaki runs results.md se> |  |  |  |

Kya badla aur kyun: <2-3 line. Dekho ki kaunsa sawaal badla. v0 mein sawaal 8 ("my cake arrived melted...") miss hua, kyunki document "damaged" aur "report within 48 hours" kehta hai, "melted" nahi.>

Cost per answer: <cost.py ka number> (10 questions ka average, <model>, <date> ke prices).

How it works

flowchart LR
  D[docs/ .md + .pdf] --> C[Chunker]
  C --> I[Embeddings + BM25 index]
  Q[Question] --> R[Retriever top 5]
  I --> R
  R --> L[Gemini: JSON answer + citations]
  L --> A[Cited answer or I don't know]




Decisions

Chunk size 800 / overlap 150: <results se kyun>

Retriever: <vector ya hybrid, kyun>

k = 5: <kyun>

Refusal: Retrieval score se refusal alag nahi hoti (unrelated sawaalon ka bhi score 0.51–0.54 aaya), isliye refusal LLM prompt se hoti hai: chunks mein jawab na ho to "I don't know" aur khali citations.

PDF handling: <header/footer hataye, hyphenated words jode>

Setup

Clone the repository

git clone <repo-url>
cd <repo-folder>




Create a virtual environment & install dependencies

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt




Set environment variables Create a .env file in the root directory and add your Gemini API key:

GEMINI_API_KEY=your_api_key_here




Run evaluation & cost calculation

python eval.py
python cost.py




Run the app / ask a question

python main.py


