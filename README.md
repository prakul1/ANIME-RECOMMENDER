# Anime Recommender

A RAG app that recommends anime from a dataset of 269 titles. Describe what you
like ("dark psychological thriller", "funny sports anime") and it shows 3 picks
with posters, scores, genres and why each one fits.

**Stack:** Python, LangChain, ChromaDB, MiniLM embeddings, OpenAI (GPT-4o mini), Streamlit, Docker, Kubernetes.

## How it works

1. **Data:** `src/data_loader.py` reads `data/anime_with_synopsis.csv` and joins each title, synopsis and genres into one text. It keeps the MyAnimeList ID, name, score and genres alongside.
2. **Vector store:** `src/vector_store.py` stores one document per anime in ChromaDB, embedded with `all-MiniLM-L6-v2` (Chroma's built-in ONNX version, no PyTorch needed), with the ID, name, score and genres as metadata. Embeddings run locally, so they are free.
3. **Recommend:** `src/recommender.py` searches for the 6 closest anime, numbers them in the prompt, and asks GPT-4o mini for the best 3 **as structured output** (`number` + `reason`). The code keeps only numbers that are on the list, so the model can't recommend an anime that isn't in the dataset.
4. **Posters:** poster URLs are saved ahead of time in `data/posters.csv` by `scripts/fetch_posters.py`, which looks up each anime's official poster by its MyAnimeList ID on the free [Jikan API](https://jikan.moe) (no key). The live app reads the file, so it makes no API calls (Jikan often rate-limits shared cloud servers). Anime missing from the file are looked up on Jikan at runtime; a failed lookup is retried later, not cached.
5. **Page:** `app/app.py` (Streamlit) has example questions, result cards with poster, score, genres, the reason and a MyAnimeList link, the full list of search candidates, and a "Top rated" gallery. Each visitor can ask 5 questions. On first start it builds the vector store automatically, and it rebuilds a store left by an older version.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo 'OPENAI_API_KEY="sk-your-key"' > .env
streamlit run app/app.py
```

Save the poster URLs (once, about 2–3 minutes; then commit `data/posters.csv`):

```bash
python -m scripts.fetch_posters
```

Tests (no API key or internet needed: the LLM and the poster API are faked):

```bash
pytest -q
```

## Deploy on Streamlit Community Cloud

1. On [share.streamlit.io](https://share.streamlit.io), click **Create app**, choose this repo, branch `main`, main file `app/app.py`.
2. In **Advanced settings**, choose Python 3.12 and add the secret `OPENAI_API_KEY = "sk-your-key"`.
   Optional: `OPENAI_MODEL = "model-id"` to use a different model (default `gpt-4o-mini`).
3. Set a monthly usage limit in your OpenAI billing settings, since visitors use your credit.
4. Deploy. The first start takes a minute or two while it downloads the embedding model and builds the vector store.

## Docker / Kubernetes

`dockerfile` builds an image that serves the app on port 8501. `llmops-k8s.yaml`
runs it as a Kubernetes Deployment behind a LoadBalancer Service, reading
`OPENAI_API_KEY` from a secret named `llmops-secrets`.
