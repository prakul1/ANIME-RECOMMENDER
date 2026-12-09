"""Run once on a normal internet connection, from the project folder:

    python -m scripts.fetch_posters

It looks up every anime's poster URL on AniList (50 at a time) and saves them to
data/posters.csv. Commit that file, and the live app shows posters without calling any API.
"""
import time

import pandas as pd

from config.config import POSTERS_CSV, RAW_CSV
from src.posters import BATCH_SIZE, fetch_from_anilist


def main():
    ids = pd.read_csv(RAW_CSV)["MAL_ID"].astype(int).tolist()
    found = {}
    for start in range(0, len(ids), BATCH_SIZE):
        batch = ids[start:start + BATCH_SIZE]
        found.update(fetch_from_anilist(batch))
        print(f"Looked up {start + len(batch)}/{len(ids)}, posters found so far: {len(found)}")
        time.sleep(1)  # be gentle with the free API
    rows = [{"mal_id": mal_id, "image_url": found.get(mal_id)} for mal_id in ids]
    pd.DataFrame(rows).to_csv(POSTERS_CSV, index=False)
    missing = [mal_id for mal_id in ids if mal_id not in found]
    print(f"Saved {len(found)}/{len(ids)} poster URLs to {POSTERS_CSV}")
    if missing:
        print(f"Missing (these show 'No image'): {missing}")


if __name__ == "__main__":
    main()
