import time

import requests

JIKAN_URL = "https://api.jikan.moe/v4/anime/{}"  # free MyAnimeList API, no key needed


def poster_url(mal_id: int):
    """Return the official poster image URL for an anime, or None if it can't be fetched.

    Jikan allows about 3 requests per second, so on HTTP 429 (too many requests)
    we wait a moment and try once more. The app caches results, so each poster
    is only looked up once.
    """
    for attempt in range(2):
        try:
            response = requests.get(JIKAN_URL.format(mal_id), timeout=5)
            if response.status_code == 429 and attempt == 0:
                time.sleep(1)
                continue
            response.raise_for_status()
            return response.json()["data"]["images"]["jpg"]["large_image_url"]
        except (requests.RequestException, KeyError, ValueError):
            return None  # no picture is better than a crashed page
    return None


def anime_page_url(mal_id: int) -> str:
    return f"https://myanimelist.net/anime/{mal_id}"
