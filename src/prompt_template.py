from langchain_core.prompts import PromptTemplate


def get_anime_prompt():
    template = """
You are an expert anime recommender. A search over our anime database found the
numbered candidates below. Choose the THREE candidates that best match what the
user asked for. Only choose from this list, using the candidate numbers. If fewer
than three really match, choose fewer; if none match, return an empty list.

For each choice, write one or two sentences explaining why it fits the user's request.

Candidates:
{candidates}

User's request:
{question}
"""

    return PromptTemplate(template=template, input_variables=["candidates", "question"])
