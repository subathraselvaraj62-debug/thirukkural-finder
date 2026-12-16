import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

vectors = np.load("vectors.npy")
df = pd.read_pickle("kurals.pkl")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

tanglish_map = {
    "kobam": "anger",
    "kadan": "debt loan",
    "poi": "lies falsehood",
    "kalvi": "education learning",
    "nanri": "gratitude",
}

def search(text, k=3):
    words = text.lower().split()
    question = " ".join(tanglish_map.get(w, w) for w in words)
    q = model.encode([question])[0]
    scores = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))
    top = np.argsort(scores)[::-1][:k]
    return [int(df.iloc[i]["Number"]) for i in top]

tests = [
    ("Importance of education", range(391, 401)),
    ("Truthfulness", range(291, 301)),
    ("Gratitude for help received", range(101, 111)),
    ("Anger is harmful", range(301, 311)),
    ("kobam vendaam", range(301, 311)),
]

correct = 0
for question, answers in tests:
    result = search(question)
    ok = any(r in answers for r in result)
    correct += ok
    print(question, "->", result, "OK" if ok else "MISS")

print(f"Score: {correct}/{len(tests)}")