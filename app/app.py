import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

# `streamlit run app/app.py` only puts app/ on the import path. Add the project folder
# so `pipeline`, `src`, `config` and `utils` can be imported, locally and on Streamlit Cloud.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config import RAW_CSV, openai_api_key, openai_model  # noqa: E402
from pipeline import build_pipeline  # noqa: E402
from pipeline.pipeline import AnimeRecommendationPipeline  # noqa: E402
from src import posters  # noqa: E402
from src.vector_store import VectorStoreBuilder  # noqa: E402

st.set_page_config(page_title="Anime Recommender", page_icon="🎌", layout="wide")
MAX_QUESTIONS = 5  # per visitor session, because every question uses your OpenAI credit
EXAMPLES = ["Space adventure with bounty hunters", "Dark psychological thriller",
            "Funny sports anime", "Romance with a bittersweet ending"]


def use_cloud_secret():
    """On Streamlit Cloud the key lives in the app's Secrets settings, not in .env."""
    for name in ["OPENAI_API_KEY", "OPENAI_MODEL"]:  # OPENAI_MODEL is optional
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


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)  # look each poster up once a week at most
def poster(mal_id):
    url = posters.poster_url(mal_id)
    if url is None:
        # Streamlit doesn't cache a function that raised, so a failed lookup is
        # retried next time instead of being remembered as "no image" for a week.
        raise LookupError(f"no poster for {mal_id}")
    return url


@st.cache_data
def top_rated(n=6):
    df = pd.read_csv(RAW_CSV)
    return df.sort_values("Score", ascending=False).head(n)


def show_poster(mal_id):
    try:
        url = poster(mal_id)
    except LookupError:
        url = None
    if url:
        st.image(url, width="stretch")
    else:
        st.markdown("🎞️ *No image*")


def show_card(anime):
    with st.container(border=True):
        show_poster(anime["mal_id"])
        st.markdown(f"#### {anime['name']}")
        st.markdown(f"⭐ **{anime['score']:.2f}** · {anime['genres']}")
        st.write(anime["reason"])
        st.markdown(f"[View on MyAnimeList ↗]({posters.anime_page_url(anime['mal_id'])})")


def use_example(text):
    st.session_state.query_box = text  # button callback: fills the search box


use_cloud_secret()
if not openai_api_key():
    st.error("OPENAI_API_KEY is missing. Add it to .env locally, or to Secrets on Streamlit Cloud.")
    st.stop()

pipeline = init_pipeline()
session = st.session_state  # survives Streamlit's re-run on every click, one per browser tab
session.setdefault("asked", 0)
session.setdefault("results", {})  # query -> (recommendations, candidates)

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. **Search:** your request is embedded with MiniLM and compared with 269 anime in ChromaDB.\n"
        "2. **Choose:** the 6 closest anime go to the LLM, which picks the best 3 *from that list only*.\n"
        "3. **Explain:** each pick comes with a reason, its score, genres and poster."
    )
    st.metric("Questions left", MAX_QUESTIONS - session.asked)
    st.caption(f"Model: {openai_model()} (OpenAI) · Posters via Jikan / MyAnimeList")

st.title("🎌 Anime Recommender")
st.caption("Describe what you feel like watching. Picks come only from a 269-title anime dataset.")

st.markdown("**Try one:**")
for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    column.button(example, on_click=use_example, args=(example,), width="stretch")

query = st.text_input("What do you want to watch?", key="query_box",
                      placeholder="e.g. a slow, cozy slice-of-life with great music").strip()

if query and query not in session.results:  # only call the LLM for a new question
    if session.asked >= MAX_QUESTIONS:
        st.error(f"Demo limit reached ({MAX_QUESTIONS} questions). Refresh later or run it locally.")
        st.stop()
    session.asked += 1
    with st.spinner("Searching 269 anime and picking the best matches..."):
        session.results[query] = pipeline.recommend(query)
    st.rerun()  # redraw so the sidebar counter is up to date

if query:
    recommendations, candidates = session.results[query]
    st.subheader(f"Recommendations for “{query}”")
    if not recommendations:
        st.info("None of the closest anime really match that. Try describing it differently.")
    for column, anime in zip(st.columns(3), recommendations):
        with column:
            show_card(anime)
    with st.expander("What the search found (the LLM chose from these)"):
        for doc in candidates:
            meta = doc.metadata
            st.markdown(f"- **{meta['name']}** · ⭐ {meta['score']:.2f} · {meta['genres']}")
else:
    st.subheader("Top rated in the dataset")
    for column, (_, row) in zip(st.columns(6), top_rated().iterrows()):
        with column:
            show_poster(int(row["MAL_ID"]))
            st.caption(f"**{row['Name']}** · ⭐ {row['Score']:.2f}")
