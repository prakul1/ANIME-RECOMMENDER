from src.vector_store import VectorStoreBuilder
from src.recommender import CANDIDATES, AnimeRecommender
from config.config import CHROMA_DIR, openai_api_key, openai_model
from utils.custom_exceptions import CustomException
from utils.logger import get_logger


logger = get_logger(__name__)  # was: logging = get_logger(...)

class AnimeRecommendationPipeline:
    def __init__(self, persist_dir=CHROMA_DIR):  # same folder the build step writes to
        try:
            logger.info("Initializing Recommendation Pipeline")
            vector_builder = VectorStoreBuilder(persist_dir=persist_dir)
            retriever = vector_builder.load_vector_store().as_retriever(search_kwargs={"k": CANDIDATES})
            self.recommender = AnimeRecommender(retriever, openai_api_key(), openai_model())
            logger.info("Pipeline Initialized Successfully")
        except Exception as e:
            logger.error(f"Failed to initialize pipeline: {str(e)}")
            raise CustomException("Error during pipeline", e)

    def recommend(self, query: str):
        """Return (recommendations, candidates); see AnimeRecommender.get_recommendations."""
        try:
            logger.info(f"Received a query: {query}")
            recommendations, candidates = self.recommender.get_recommendations(query)
            logger.info(f"Picked {len(recommendations)} of {len(candidates)} candidates")
            return recommendations, candidates
        except Exception as e:
            logger.error(f"Failed to get recommendation: {e}")
            raise CustomException("Error during recommendation", e)