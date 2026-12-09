import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document

from config.config import CHROMA_DIR


class VectorStoreBuilder:
    """Builds and loads the Chroma vector store.

    No embedding model is passed, so Chroma uses its built-in all-MiniLM-L6-v2
    (ONNX version). It is the same model as sentence-transformers' MiniLM, but it
    does not need PyTorch, which keeps the install small enough for free hosting.
    """

    def __init__(self, csv_path: str = "", persist_dir: str = CHROMA_DIR):
        self.csv_path = csv_path
        self.persist_dir = persist_dir

    def build_save_vector_store(self):
        df = pd.read_csv(self.csv_path, encoding="utf-8")
        # One document per anime (no splitting), so every search result maps to exactly
        # one anime card. The metadata travels with the vector and comes back with results.
        docs = [
            Document(
                page_content=row.combined_info,
                metadata={
                    "mal_id": int(row.mal_id),
                    "name": row.name,
                    "score": float(row.score) if pd.notna(row.score) else 0.0,
                    "genres": row.genres,
                },
            )
            for row in df.itertuples()
        ]
        self.load_vector_store().delete_collection()  # start fresh, so rebuilding never duplicates
        Chroma.from_documents(docs, persist_directory=self.persist_dir)  # saved to disk automatically

    def load_vector_store(self):
        return Chroma(persist_directory=self.persist_dir)

    def is_built(self) -> bool:
        """True only if the store exists AND was built by this version (has the metadata
        the app needs). A store left by an older version, e.g. on a server or laptop that
        kept the old folder, is treated as missing, so the app rebuilds it."""
        first = self.load_vector_store().get(limit=1, include=["metadatas"])
        return bool(first["ids"]) and "mal_id" in (first["metadatas"][0] or {})
