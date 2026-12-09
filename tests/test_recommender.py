"""Tests that run without an OpenAI key: the vector store is real, the LLM is faked."""
import inspect

import pytest
from langchain_core.runnables import RunnableLambda

from config.config import CHROMA_DIR, PROCESSED_CSV
from pipeline import build_pipeline
from pipeline.pipeline import AnimeRecommendationPipeline
from src.recommender import AnimeRecommender
from src.vector_store import VectorStoreBuilder


@pytest.fixture(scope="module")
def store_dir(tmp_path_factory):
    """Build the real vector store once, in a temporary folder."""
    folder = str(tmp_path_factory.mktemp("chroma"))
    build_pipeline.main(persist_dir=folder)
    return folder


def test_build_and_load_use_the_same_folder():
    # The original bug: build wrote to chroma_db_anime, the app read chroma_db (empty).
    default = inspect.signature(AnimeRecommendationPipeline.__init__).parameters["persist_dir"].default
    assert default == VectorStoreBuilder().persist_dir == CHROMA_DIR


def test_store_has_every_anime_and_rebuild_does_not_duplicate(store_dir):
    builder = VectorStoreBuilder(str(PROCESSED_CSV), store_dir)
    count = len(builder.load_vector_store().get()["ids"])
    builder.build_save_vector_store()  # build a second time
    assert len(builder.load_vector_store().get()["ids"]) == count
    assert count >= 260


def test_search_finds_a_matching_anime(store_dir):
    retriever = VectorStoreBuilder(persist_dir=store_dir).load_vector_store().as_retriever()
    found = " ".join(d.page_content for d in retriever.invoke("bounty hunters on a spaceship"))
    assert "Cowboy Bebop" in found


def test_retrieved_anime_reach_the_llm_prompt(store_dir):
    prompts = []
    fake_llm = RunnableLambda(lambda prompt: prompts.append(prompt.to_string()) or "fake answer")
    retriever = VectorStoreBuilder(persist_dir=store_dir).load_vector_store().as_retriever()
    rec = AnimeRecommender(retriever, api_key="unused", model_name="unused", llm=fake_llm)
    assert rec.get_recommendation("bounty hunters on a spaceship") == "fake answer"
    assert "Cowboy Bebop" in prompts[0]  # the context really is in the prompt


def test_model_can_be_changed_without_code(monkeypatch):
    from config.config import DEFAULT_MODEL, openai_model
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    assert openai_model() == DEFAULT_MODEL == "gpt-4o-mini"
    monkeypatch.setenv("OPENAI_MODEL", "some-newer-model")
    assert openai_model() == "some-newer-model"
