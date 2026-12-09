import sys
from functools import lru_cache

import pandas as pd
import requests

from config.config import POSTERS_CSV

ANILIST_URL = "https://graphql.anilist.co"  # free GraphQL API, no account or key needed
BATCH_SIZE = 50  # AniList returns at most 50 results per page
QUERY = """
query ($ids: [Int], $perPage: Int) {
  Page(perPage: $perPage) {
    media(idMal_in: $ids, type: ANIME) { idMal coverImage { large } }
  }
}
"""


@lru_cache  # read the file once
def saved_posters() -> dict:
    """Poster URLs saved ahead of time by scripts/fetch_posters.py (mal_id -> URL).
    Using these means the live app needs no API call, so cloud rate limits don't matter."""
    if not POSTERS_CSV.exists():
        return {}
    df = pd.read_csv(POSTERS_CSV).dropna()
    return dict(zip(df["mal_id"].astype(int), df["image_url"]))


def fetch_from_anilist(mal_ids) -> dict:
    """Look up poster URLs on AniList by MyAnimeList ID, up to 50 IDs in one request.
    Returns {mal_id: url} for the ones found; failures are printed (they show up
    in the Streamlit Cloud logs) and give an empty result instead of crashing."""
    variables = {"ids": [int(i) for i in mal_ids], "perPage": BATCH_SIZE}
    try:
        response = requests.post(ANILIST_URL, json={"query": QUERY, "variables": variables}, timeout=10)
        response.raise_for_status()
        media = response.json()["data"]["Page"]["media"]
        return {m["idMal"]: m["coverImage"]["large"] for m in media if m["coverImage"]["large"]}
    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
        print(f"Poster lookup failed for {list(mal_ids)[:5]}...: {error!r}", file=sys.stderr)
        return {}


def poster_url(mal_id: int):
    """Saved URL first; only ask AniList for an anime missing from the saved file."""
    mal_id = int(mal_id)
    return saved_posters().get(mal_id) or fetch_from_anilist([mal_id]).get(mal_id)


def anime_page_url(mal_id: int) -> str:
    return f"https://myanimelist.net/anime/{mal_id}"
