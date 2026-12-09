from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from src.prompt_template import get_anime_prompt


class AnimeRecommender:
    def __init__(self, retriever, api_key: str, model_name: str, llm=None):
        # llm can be passed in by tests, so they run without an OpenAI key
        self.llm = llm or ChatOpenAI(api_key=api_key, model=model_name, temperature=0)
        self.prompt = get_anime_prompt()  # call the function, get the PromptTemplate
        self.retriever = retriever

        self.qa_chain = (
            {
                "context": self.retriever | self._format_docs,
                "question": RunnablePassthrough()
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def _format_docs(self, docs):
        return "\n\n".join(doc.page_content for doc in docs)

    def get_recommendation(self, query: str):
        return self.qa_chain.invoke(query)