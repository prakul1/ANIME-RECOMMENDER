import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Project folder, worked out from this file's location, so paths work on any machine.
ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "anime_with_synopsis.csv"
PROCESSED_CSV = ROOT / "data" / "anime_updated.csv"
# ONE place for the vector store path, so building and loading always use the same folder.
CHROMA_DIR = str(ROOT / "chroma_db_anime")

DEFAULT_MODEL = "llama-3.1-8b-instant"


def groq_api_key():
    """Read the key when it's needed, not at import, so Streamlit secrets set later still count."""
    return os.getenv("GROQ_API_KEY")


def groq_model():
    """Groq retires models over time. Set GROQ_MODEL (in .env or Streamlit secrets)
    to switch to a current one without changing the code."""
    return os.getenv("GROQ_MODEL") or DEFAULT_MODEL
