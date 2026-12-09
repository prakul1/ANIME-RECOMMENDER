import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Project folder, worked out from this file's location, so paths work on any machine.
ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "anime_with_synopsis.csv"
PROCESSED_CSV = ROOT / "data" / "anime_updated.csv"
POSTERS_CSV = ROOT / "data" / "posters.csv"  # mal_id -> poster URL, made by scripts/fetch_posters.py
# ONE place for the vector store path, so building and loading always use the same folder.
CHROMA_DIR = str(ROOT / "chroma_db_anime")

DEFAULT_MODEL = "gpt-4o-mini"  # cheap and fast; used for the recommendations only


def openai_api_key():
    """Read the key when it's needed, not at import, so Streamlit secrets set later still count."""
    return os.getenv("OPENAI_API_KEY")


def openai_model():
    """Providers retire models over time. Set OPENAI_MODEL (in .env or Streamlit secrets)
    to switch models without changing the code."""
    return os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
