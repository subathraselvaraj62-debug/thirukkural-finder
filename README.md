# Thirukkural Finder v2

**Live demo:** https://thirukkural-finder.streamlit.app

Semantic search over all 1330 Thirukkural couplets. Ask in English, Tamil or Tanglish and get the most relevant kurals with Tamil and English meanings.

## v1 vs v2

- **v1** (`old version/`): TF-IDF keyword search over 10 kurals.
- **v2**: multilingual sentence embeddings over all 1330 kurals, with a Streamlit UI.

## How it works

1. `make_embeddings.py` converts each kural (Tamil text + Tamil meaning + English translation) into a 384-dimension vector using `paraphrase-multilingual-MiniLM-L12-v2`.
2. A query is embedded the same way, and the top 3 kurals by cosine similarity are returned.
3. Tanglish queries pass through a small word dictionary that maps common Tanglish words to English before searching.

This is the retrieval stage of a RAG pipeline. An LLM generation step is not added yet.

## Run locally

    pip install -r requirements.txt
    python make_embeddings.py
    streamlit run app.py

## Evaluation

5 test queries, expected answer = the chapter's kural range (written before looking at results). Top-3 hit rate: **4/5**.

| Query | Result |
|---|---|
| Importance of education | Hit |
| Truthfulness | Hit |
| Gratitude for help received | Miss (retrieved 97, 219, 659; expected 101-110) |
| Anger is harmful | Hit |
| kobam vendaam (Tanglish) | Hit |

Tanglish experiments for "kobam vendaam":
- Direct Tanglish: miss
- Tanglish to Tamil letters (transliteration): miss
- Tanglish to English (dictionary): hit

## Limitations

- Tiny test set (5 queries), so the score is only indicative.
- The Tanglish dictionary has only 5 words, so other Tanglish words are not handled.
- The small model is weak on abstract single-word queries such as "Gratitude".

## Dataset

Thirukkural JSON from [Katheesh/Thirukkural](https://github.com/Katheesh/Thirukkural).
