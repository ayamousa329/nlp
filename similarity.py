import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def manual_cosine(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a,b)/den) if den else 0.0

def jaccard_similarity(a, b):
    A, B = set(str(a).lower().split()), set(str(b).lower().split())
    return len(A & B) / len(A | B) if A | B else 0.0

def retrieve_similar(query, texts, matrix, vectorizer, top_k=5):
    q = vectorizer.transform([query])
    scores = cosine_similarity(q, matrix).ravel()
    ids = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i]), texts[i]) for i in ids]
