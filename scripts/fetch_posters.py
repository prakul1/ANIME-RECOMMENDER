"""Run once on a normal internet connection, from the project folder:

    python -m scripts.fetch_posters

It looks up every anime's poster URL on Jikan and saves them to data/posters.csv.
Commit that file, and the live app shows posters without calling any API.
"""
import time

import pandas as pd

from config.config import POSTERS_CSV, RAW_CSV
from src.posters import fetch_from_jikan


def main():
    ids = pd.read_csv(RAW_CSV)["MAL_ID"].astype(int).tolist()
    rows, missing = [], 0
    for number, mal_id in enumerate(ids, 1):
        url = fetch_from_jikan(mal_id)
        missing += url is None
        rows.append({"mal_id": mal_id, "image_url": url})
        print(f"{number}/{len(ids)}  {mal_id}  {'ok' if url else 'MISSING'}")
        time.sleep(0.5)  # stay under Jikan's limit of about 3 requests per second
    pd.DataFrame(rows).to_csv(POSTERS_CSV, index=False)
    print(f"Saved {len(ids) - missing}/{len(ids)} poster URLs to {POSTERS_CSV}")


if __name__ == "__main__":
    main()
