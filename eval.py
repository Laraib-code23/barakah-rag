import argparse, json
import numpy as np
from sentence_transformers import SentenceTransformer
import rag

p = argparse.ArgumentParser()
p.add_argument("-golden", default="golden.json")
p.add_argument("-k", type=int, default=5)
a = p.parse_args()

golden = json.load(open(a.golden, encoding="utf-8"))
emb = SentenceTransformer(rag.EMBED_MODEL)
doc_vecs, chunks = rag.build_or_load_index(emb)

hits = answerable = 0
for q in golden:
    qv = emb.encode([q["question"]], normalize_embeddings=True,
                    convert_to_numpy=True)[0].astype(np.float32)
    top = rag.top_k_cosine(qv, doc_vecs, k=a.k)
    ids = [chunks[i]["chunk_id"] for _, i in top]
    if not q["expected_chunks"]:
        print(f"{q['id']:>2} REFUSE  top score={top[0][0]:.3f}  {q['question']}")
        continue
    answerable += 1
    hit = any(c in ids for c in q["expected_chunks"])
    hits += hit
    print(f"{q['id']:>2} {'HIT ' if hit else 'MISS'}  [{q['type']}]  {q['question']}")

print(f"\nRecall@{a.k} = {hits}/{answerable} = {hits/answerable:.2f}")