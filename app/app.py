import os
import sys
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

# `streamlit run app/app.py` only puts app/ on the import path. Add the project folder
# so `pipeline`, `src`, `config` and `utils` can be imported, locally and on Streamlit Cloud.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config import groq_api_key, groq_model  # noqa: E402
from pipeline import build_pipeline  # noqa: E402
from pipeline.pipeline import AnimeRecommendationPipeline  # noqa: E402
from src.vector_store import VectorStoreBuilder  # noqa: E402

st.set_page_config(page_title="Anime Recommendation System", layout="wide")


def use_cloud_secret():
    """On Streamlit Cloud the key lives in the app's Secrets settings, not in .env."""
    for name in ["GROQ_API_KEY", "GROQ_MODEL"]:  # GROQ_MODEL is optional
        try:
            os.environ.setdefault(name, st.secrets[name])
        except (StreamlitSecretNotFoundError, KeyError):
            pass  # running locally (config.py already loaded .env), or not set


@st.cache_resource  # runs once per server, shared by all visitors
def init_pipeline():
    if not VectorStoreBuilder().is_built():  # a fresh server has no vector store yet
        with st.spinner("First start: building the anime vector store (about a minute)..."):
            build_pipeline.main()
    return AnimeRecommendationPipeline()


use_cloud_secret()
if not groq_api_key():
    st.error("GROQ_API_KEY is missing. Add it to .env locally, or to Secrets on Streamlit Cloud.")
    st.stop()

pipeline = init_pipeline()

st.title("Anime Recommender System")
st.caption(f"Model: {groq_model()} on Groq")

query = st.text_input("Enter your anime preferences")
if query:
    with st.spinner("Fetching Recommendation for you"):
        response = pipeline.recommend(query)
        st.markdown("### Recommendations")
        st.write(response)
