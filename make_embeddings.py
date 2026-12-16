import json
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Data load
with open("thirukkural.json", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame(data["Thirukkural"])

# 2. Embedding-ku text undaakku
df["text"] = (
    df["Line1"] + " " + df["Line2"] + " "
    + df["mv"] + " "
    + df["Translation"]
)

# 3. Model load
print("Model load aagudhu...")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# 4. Vectors undaakku
print("Vectors undaakkudhu...")
vectors = model.encode(df["text"].tolist(), show_progress_bar=True)

# 5. Save pannu
np.save("vectors.npy", vectors)
df.to_pickle("kurals.pkl")

print("Mudinjuchu!")
print(vectors.shape)