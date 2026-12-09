"""Tests that run without an OpenAI key or internet: the vector store is real,
the LLM and the poster API are faked."""
import inspect

import pytest
from langchain_core.runnables import RunnableLambda

from config.config import CHROMA_DIR, DEFAULT_MODEL, PROCESSED_CSV, openai_model
from pipeline import build_pipeline
from pipeline.pipeline import AnimeRecommendationPipeline
from src import posters
from src.recommender import CANDIDATES, AnimeRecommender, Pick, Picks
from src.vector_store import VectorStoreBuilder

QUERY = "bounty hunters on a spaceship"


@pytest.fixture(scope="module")
def store_dir(tmp_path_factory):
    """Build the real vector store once, in a temporary folder."""
    folder = str(tmp_path_factory.mktemp("chroma"))
    build_pipeline.main(persist_dir=folder)
    return folder


def make_recommender(store_dir, picks, prompts=None):
    """An AnimeRecommender whose LLM is a fake that returns the given picks."""
    def fake_llm(prompt):
        if prompts is not None:
            prompts.append(prompt.to_string())
        return Picks(picks=picks)
    store = VectorStoreBuilder(persist_dir=store_dir).load_vector_store()
    retriever = store.as_retriever(search_kwargs={"k": CANDIDATES})
    return AnimeRecommender(retriever, "unused", "unused", llm=RunnableLambda(fake_llm))


def test_build_and_load_use_the_same_folder():
    # The original bug: build wrote to chroma_db_anime, the app read chroma_db (empty).
    default = inspect.signature(AnimeRecommendationPipeline.__init__).parameters["persist_dir"].default
    assert default == VectorStoreBuilder().persist_dir == CHROMA_DIR


def test_one_document_per_anime_with_metadata_and_no_duplicates(store_dir):
    builder = VectorStoreBuilder(str(PROCESSED_CSV), store_dir)
    stored = builder.load_vector_store().get()
    builder.build_save_vector_store()  # build a second time
    assert len(builder.load_vector_store().get()["ids"]) == len(stored["ids"]) == 269
    bebop = next(m for m in stored["metadatas"] if m["name"] == "Cowboy Bebop")
    assert bebop["mal_id"] == 1 and bebop["score"] == 8.78


def test_search_finds_a_matching_anime(store_dir):
    retriever = VectorStoreBuilder(persist_dir=store_dir).load_vector_store().as_retriever()
    assert "Cowboy Bebop" in [d.metadata["name"] for d in retriever.invoke(QUERY)]


def test_candidates_reach_the_prompt_and_picks_become_cards(store_dir):
    prompts = []
    rec = make_recommender(store_dir, [Pick(number=1, reason="Space bounty hunters.")], prompts)
    recommendations, candidates = rec.get_recommendations(QUERY)
    assert len(candidates) == CANDIDATES
    assert "Cowboy Bebop" in prompts[0]  # the search results really are in the prompt
    assert recommendations == [{**candidates[0].metadata, "reason": "Space bounty hunters."}]


def test_llm_cannot_pick_anime_outside_the_list(store_dir):
    picks = [Pick(number=0, reason="x"), Pick(number=99, reason="x"),  # not on the list
             Pick(number=2, reason="ok"), Pick(number=2, reason="duplicate"),
             Pick(number=3, reason="ok"), Pick(number=4, reason="ok"), Pick(number=5, reason="4th")]
    recommendations, candidates = make_recommender(store_dir, picks).get_recommendations(QUERY)
    assert [r["name"] for r in recommendations] == [candidates[i].metadata["name"] for i in (1, 2, 3)]


def test_model_can_be_changed_without_code(monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    assert openai_model() == DEFAULT_MODEL == "gpt-4o-mini"
    monkeypatch.setenv("OPENAI_MODEL", "some-newer-model")
    assert openai_model() == "some-newer-model"


class FakeResponse:
    def __init__(self, status, payload=None):
        self.status_code, self.payload = status, payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise posters.requests.HTTPError(str(self.status_code))

    def json(self):
        return self.payload


def test_poster_url_reads_the_jikan_image(monkeypatch):
    payload = {"data": {"images": {"jpg": {"large_image_url": "https://img/1.jpg"}}}}
    calls = []
    monkeypatch.setattr(posters.requests, "get", lambda url, timeout: calls.append(url) or FakeResponse(200, payload))
    assert posters.poster_url(1) == "https://img/1.jpg"
    assert calls == ["https://api.jikan.moe/v4/anime/1"]


def test_poster_url_retries_once_on_429_then_gives_up_quietly(monkeypatch):
    responses = iter([FakeResponse(429), FakeResponse(500)])
    monkeypatch.setattr(posters.time, "sleep", lambda s: None)
    monkeypatch.setattr(posters.requests, "get", lambda url, timeout: next(responses))
    assert posters.poster_url(1) is None


def test_store_from_an_older_version_counts_as_not_built(tmp_path):
    from langchain_chroma import Chroma
    from langchain_core.documents import Document
    old_dir = str(tmp_path / "old")
    Chroma.from_documents([Document(page_content="title :Cowboy Bebop")], persist_directory=old_dir)
    assert not VectorStoreBuilder(persist_dir=old_dir).is_built()  # no metadata -> rebuild
    assert not VectorStoreBuilder(persist_dir=str(tmp_path / "empty")).is_built()
