"""Step 2A: play with embeddings to SEE how they capture meaning.

Run:  python -m scripts.embedding_playground
Change the sentences below and run again to build your intuition!
"""
import numpy as np

from app.embeddings import cosine_similarity, get_embedder

embedder = get_embedder()
print(f"Model: {embedder.model_name}  |  vector size: {embedder.dim} numbers\n")

# 1. What does an embedding look like?
vec = embedder.embed_one("Machine Learning Engineer")
print("Embedding of 'Machine Learning Engineer' (first 8 of", len(vec), "numbers):")
print(np.round(vec[:8], 3), "...\n")

# 2. Compare pairs: similar meaning -> high score, unrelated -> low score.
pairs = [
    ("ML Engineer", "Machine Learning Developer"),           # same meaning, different words
    ("ML Engineer", "AI Engineer"),                          # related
    ("ML Engineer", "HR Recruiter"),                         # unrelated
    ("I love Python programming", "I enjoy coding in Python"),
    ("Python the programming language", "Python the snake"), # same word, different meaning!
    ("router configuration", "network automation"),
]
print("Cosine similarity (1.0 = same meaning, near 0 = unrelated):")
for a, b in pairs:
    score = cosine_similarity(embedder.embed_one(a), embedder.embed_one(b))
    bar = "#" * int(max(score, 0) * 30)
    print(f"  {score:5.2f} {bar:<30} '{a}'  vs  '{b}'")

# 3. Mini search engine without any database: find the best match for a query.
docs = [
    "Build REST APIs with FastAPI and PostgreSQL",
    "Train deep learning models for image recognition",
    "Pitch advertising deals to clients",
    "Fine-tune transformer models for text classification",
]
query = "NLP job using BERT"
doc_vecs = embedder.embed(docs)
q_vec = embedder.embed_one(query)
scores = doc_vecs @ q_vec  # vectors are normalised, so dot product = cosine similarity
print(f"\nQuery: '{query}'")
for i in np.argsort(-scores):
    print(f"  {scores[i]:5.2f}  {docs[i]}")
print("\nNotice: the top result shares almost NO words with the query, but has the same meaning.")
