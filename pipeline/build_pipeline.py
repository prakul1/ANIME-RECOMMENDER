from config.config import CHROMA_DIR, PROCESSED_CSV, RAW_CSV
from src.data_loader import AnimeDataLoader
from src.vector_store import VectorStoreBuilder
from utils.custom_exceptions import CustomException
from utils.logger import get_logger

logger = get_logger(__name__)


def main(persist_dir: str = CHROMA_DIR):
    try:
        logger.info("Starting build pipeline")
        processed_csv = AnimeDataLoader(str(RAW_CSV), str(PROCESSED_CSV)).load_and_process()
        logger.info("data loaded and processed")

        VectorStoreBuilder(processed_csv, persist_dir).build_save_vector_store()
        logger.info("vector store built and saved successfully")
    except Exception as e:
        logger.error(f"Failed to build pipeline: {str(e)}")
        raise CustomException("Error during pipeline", e)


if __name__ == "__main__":
    main()
