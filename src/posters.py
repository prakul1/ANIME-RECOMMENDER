import sys
import time
from functools import lru_cache

import pandas as pd
import requests

from config.config import POSTERS_CSV

JIKAN_URL = "https://api.jikan.moe/v4/anime/{}"  # free MyAnimeList API, no key needed


@lru_cache  # read the file once
def saved_posters() -> dict:
    """Poster URLs saved ahead of time by scripts/fetch_posters.py (mal_id -> URL).
    Using these means the live app needs no API call, so cloud rate limits don't matter."""
    if not POSTERS_CSV.exists():
        return {}
    df = pd.read_csv(POSTERS_CSV).dropna()
    return dict(zip(df["mal_id"].astype(int), df["image_url"]))


def fetch_from_jikan(mal_id: int):
    """Ask Jikan for the poster URL. Returns None if it can't be fetched.

    Jikan allows about 3 requests per second, so on HTTP 429 (too many requests)
    we wait a moment and try once more. Failures are printed, so they show up in
    the Streamlit Cloud logs.
    """
    for attempt in range(2):
        try:
            response = requests.get(JIKAN_URL.format(mal_id), timeout=5)
            if response.status_code == 429 and attempt == 0:
                time.sleep(1)
                continue
            response.raise_for_status()
            return response.json()["data"]["images"]["jpg"]["large_image_url"]
        except (requests.RequestException, KeyError, ValueError) as error:
            print(f"Poster lookup failed for {mal_id}: {error!r}", file=sys.stderr)
            return None
    return None


def poster_url(mal_id: int):
    """Saved URL first; only ask Jikan for anime missing from the saved file."""
    return saved_posters().get(int(mal_id)) or fetch_from_jikan(mal_id)


def anime_page_url(mal_id: int) -> str:
    return f"https://myanimelist.net/anime/{mal_id}"
