# Anime Recommender

A RAG app that recommends anime from a dataset of 269 titles. Describe what you
like ("dark psychological thriller", "funny sports anime") and it suggests 3
titles, with a short plot and why each one fits.

**Stack:** Python, LangChain, ChromaDB, MiniLM embeddings, Groq (Llama 3.1 8B), Streamlit, Docker, Kubernetes.

## How it works

1. `src/data_loader.py` reads `data/anime_with_synopsis.csv` and joins each title, synopsis and genres into one text.
2. `src/vector_store.py` embeds each anime with `all-MiniLM-L6-v2` (Chroma's built-in ONNX version, no PyTorch needed) and stores it in ChromaDB.
3. `src/recommender.py` is a LangChain chain: retrieve the closest anime, put them in the prompt, ask Llama 3.1 on Groq for 3 recommendations.
4. `app/app.py` is the Streamlit page. On first start it builds the vector store automatically.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo 'GROQ_API_KEY="your-key"' > .env      # free key from console.groq.com
streamlit run app/app.py
```

Tests (no API key needed, the LLM is faked):

```bash
pytest -q
```

## Deploy on Streamlit Community Cloud

1. On [share.streamlit.io](https://share.streamlit.io), click **Create app**, choose this repo, branch `main`, main file `app/app.py`.
2. In **Advanced settings**, choose Python 3.12 and add the secret `GROQ_API_KEY = "your-key"`.
   Optional: `GROQ_MODEL = "model-id"` to use a different Groq model. Groq retires models over
   time; if recommendations fail with a `NotFoundError`, set this to a current model ID from
   your Groq console.
3. Deploy. The first start takes a minute or two while it downloads the embedding model and builds the vector store.

## Docker / Kubernetes

`dockerfile` builds an image that serves the app on port 8501. `llmops-k8s.yaml`
runs it as a Kubernetes Deployment behind a LoadBalancer Service, reading
`GROQ_API_KEY` from a secret named `llmops-secrets`.
