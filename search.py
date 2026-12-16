import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Save pannadhai load pannu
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

tanglish = "kobam vendaam"

# Ovvoru word-um dictionary-la irundha English-ku maathu
words = tanglish.lower().split()
english = [tanglish_map.get(w, w) for w in words]
question = " ".join(english)
print("Question:", question)
# Kelvi-yaiyum vector-ah maathu
q_vector = model.encode([question])[0]

# Ovvoru kural-oda similarity
scores = vectors @ q_vector / (
    np.linalg.norm(vectors, axis=1) * np.linalg.norm(q_vector)
)

# Top 3
top = np.argsort(scores)[::-1][:3]

for i in top:
    row = df.iloc[i]
    print("Kural", row["Number"], "| score:", round(float(scores[i]), 3))
    print(row["Translation"])
    print()