import pandas as pd


class AnimeDataLoader:
    def __init__(self, original_csv: str, processed_csv: str):
        self.original_csv = original_csv
        self.processed_csv = processed_csv

    def load_and_process(self):
        df = pd.read_csv(self.original_csv, encoding='utf-8', on_bad_lines='skip', skipinitialspace=True)
        df.columns = df.columns.str.strip().str.lower()
        required_col = {'mal_id', 'name', 'score', 'genres', 'sypnopsis'}
        missing = required_col - set(df.columns)
        if missing:
            print(f"Available columns: {set(df.columns)}")
            print(f"Missing columns: {missing}")
            raise ValueError("Missing column in csv file")

        # Drop rows where the text we embed is missing
        df = df.dropna(subset=['name', 'genres', 'sypnopsis'])

        df['combined_info'] = (
            "title :" + df['name'] + ".. Overview:" + df['sypnopsis'] + "Genres:" + df['genres']
        )

        # Keep id, name, score and genres too: the app shows them on each card,
        # and mal_id is used to fetch the poster.
        columns = ['mal_id', 'name', 'score', 'genres', 'combined_info']
        df[columns].to_csv(self.processed_csv, index=False, encoding='utf-8')

        return self.processed_csv
