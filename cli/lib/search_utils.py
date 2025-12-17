import json
import os

DEFAULT_SEARCH_LIMIT = 5

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "movies.json")
BM25_K1 = 1.5
BM25_B = 0.75


def load_movies() -> list[dict]:
    with open(DATA_PATH, "r") as f:
        data = json.load(f)
    return data["movies"]


def load_stopwords() -> set[str]:
    stopwords_path = os.path.join(PROJECT_ROOT, "data", "stopwords.txt")
    with open(stopwords_path, "r") as f:
        stopwords = f.read().splitlines()
    return set(stopwords)
