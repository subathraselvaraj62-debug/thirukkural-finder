import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer


@st.cache_resource
def load_all():
    vectors = np.load("vectors.npy")
    df = pd.read_pickle("kurals.pkl")
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    return vectors, df, model


vectors, df, model = load_all()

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
    return [(df.iloc[i], float(scores[i])) for i in top]


st.title("Thirukkural Finder")
st.write("Tamil, English, Tanglish, edhula venaalum kelvi kelunga.")

text = st.text_input("Ungal kelvi:", "Anger is harmful")

if st.button("Thedu"):
    for row, score in search(text):
        st.subheader(f"Kural {row['Number']}")
        st.write(row["Line1"])
        st.write(row["Line2"])
        st.write("Meaning (Tamil):", row["mv"])
        st.write("Meaning (English):", row["Translation"])
        st.caption(f"Score: {score:.2f}")
        st.divider()