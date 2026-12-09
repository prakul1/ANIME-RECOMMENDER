import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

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
        data = [Document(page_content=text) for text in df["combined_info"]]  # one document per anime
        docs = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0).split_documents(data)
        self.load_vector_store().delete_collection()  # start fresh, so rebuilding never duplicates
        Chroma.from_documents(docs, persist_directory=self.persist_dir)  # saved to disk automatically

    def load_vector_store(self):
        return Chroma(persist_directory=self.persist_dir)

    def is_built(self) -> bool:
        return len(self.load_vector_store().get(limit=1)["ids"]) > 0
