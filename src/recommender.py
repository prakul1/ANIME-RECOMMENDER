from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from src.prompt_template import get_anime_prompt

CANDIDATES = 6  # how many anime the search returns for the LLM to choose from
MAX_PICKS = 3


class Pick(BaseModel):
    number: int = Field(description="The candidate's number from the list")
    reason: str = Field(description="One or two sentences on why it matches the request")


class Picks(BaseModel):
    picks: list[Pick]


class AnimeRecommender:
    def __init__(self, retriever, api_key: str, model_name: str, llm=None):
        # with_structured_output makes the model return a Picks object instead of free text.
        # Tests pass their own `llm` that returns Picks, so they run without an OpenAI key.
        self.llm = llm or ChatOpenAI(
            api_key=api_key, model=model_name, temperature=0
        ).with_structured_output(Picks)
        self.prompt = get_anime_prompt()
        self.retriever = retriever

    def get_recommendations(self, query: str):
        """Return (recommendations, candidates). Each recommendation is the anime's
        metadata (mal_id, name, score, genres) plus the LLM's reason."""
        candidates = self.retriever.invoke(query)
        numbered = "\n\n".join(f"{i}. {doc.page_content}" for i, doc in enumerate(candidates, 1))
        picks = (self.prompt | self.llm).invoke({"candidates": numbered, "question": query}).picks

        recommendations, used = [], set()
        for pick in picks:
            # Guardrail: keep only numbers that are really on the list, once each.
            # So the LLM can never recommend an anime that isn't in our dataset.
            if 1 <= pick.number <= len(candidates) and pick.number not in used:
                used.add(pick.number)
                recommendations.append({**candidates[pick.number - 1].metadata, "reason": pick.reason})
        return recommendations[:MAX_PICKS], candidates
