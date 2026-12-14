"""
Multilingual semantic retrieval using E5 and MiniLM.

Workflow:
1. Load both embedding models and document chunks.
2. Generate and store document embeddings.
3. Embed incoming questions using both models.
4. Retrieve and rank chunks independently.
5. Combine rankings using Reciprocal Rank Fusion (RRF).
6. Return the top-k results.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from chunking import load_chunks

# 1. Load both models
e5 = SentenceTransformer("intfloat/multilingual-e5-small")
mini = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
mini.max_seq_length = 256  # default is 128, which cuts off chunks so increase as its possible

# 2. Generate and store document embeddings in memory
chunks = load_chunks()
passages = [c["passage"] for c in chunks]
e5_embeddings = e5.encode(["passage: " + p for p in passages], normalize_embeddings=True)
mini_embeddings = mini.encode(passages, normalize_embeddings=True)


def search(question: str, top_k: int = 5) -> list[dict]:
    """Return the top_k chunks using Reciprocal Rank Fusion of both models."""
    # 3. Score every chunk with each model
    e5_scores = e5_embeddings @ e5.encode("query: " + question, normalize_embeddings=True)
    mini_scores = mini_embeddings @ mini.encode(question, normalize_embeddings=True)

    # 4. Combine by rank, not raw score (the two scales differ)
    fused = np.zeros(len(chunks))
    for scores in (e5_scores, mini_scores):
        for rank, i in enumerate(np.argsort(scores)[::-1], start=1):
            fused[i] += 1 / (60 + rank)

    top_indices = np.argsort(fused)[::-1][:top_k]
    return [{**chunks[i], "score": float(fused[i])} for i in top_indices]


if __name__ == "__main__":
    print("Ready! Type a question (or 'quit' to exit).")
    while True:
        query = input("\nQuestion: ").strip()
        if not query or query.lower() in {"quit", "exit"}:
            break
        for rank, hit in enumerate(search(query, top_k=3), start=1):
            print(f"{rank}. [{hit['document']}]\n{hit['passage']}\n")

