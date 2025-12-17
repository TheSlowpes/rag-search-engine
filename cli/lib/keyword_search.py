import string
import math
import os
import pickle
from collections import Counter
from nltk.stem import PorterStemmer

from .search_utils import BM25_B, BM25_K1, DEFAULT_SEARCH_LIMIT, load_stopwords


class InvertedIndex:
    def __init__(self):
        self.index: dict[str, set[int]] = {}
        self.docmap: dict[int, dict] = {}
        self.term_frequencies: dict[int, Counter] = {}
        self.doc_lengths: dict[int, int] = {}

    def __add_document(self, doc_id: int, text: str):
        tokens = tokenize_text(text)
        self.term_frequencies[doc_id] = Counter()
        self.doc_lengths[doc_id] = len(tokens)
        for token in tokens:
            if token not in self.index:
                self.index[token] = set()
            self.index[token].add(doc_id)
            self.term_frequencies[doc_id][token] += 1

    def __get_average_doc_length(self) -> float:
        if len(self.doc_lengths) == 0:
            return 0.0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def get_documents(self, term: str) -> list[int]:
        doc_set = self.index.get(term.lower(), set())
        return sorted([doc_id for doc_id in doc_set])

    def get_tf(self, doc_id: int, term: str) -> int:
        tokens = tokenize_text(term)
        if len(tokens) > 1:
            raise ValueError("Term frequency can only be retrieved for single terms.")
        term = tokens[0]
        if doc_id not in self.term_frequencies:
            return 0
        return self.term_frequencies[doc_id].get(term, 0)

    def get_idf(self, term: str) -> float:
        token = tokenize_text(term)
        if len(token) > 1:
            raise ValueError("IDF can only be retrieved for single terms.")
        term = token[0]
        doc_count = len(self.docmap)
        term_doc_count = [self.get_tf(doc_id, term) > 0 for doc_id in self.docmap]
        return math.log((doc_count + 1) / (sum(term_doc_count) + 1))

    def get_bm25_idf(self, term: str) -> float:
        token = tokenize_text(term)
        if len(token) > 1:
            raise ValueError("BM25 IDF can only be retrieved for single terms.")
        term = token[0]
        N = len(self.docmap)
        n_q = len(self.get_documents(term))
        return math.log((N - n_q + 0.5) / (n_q + 0.5) + 1)

    def get_bm25_tf(
        self, doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B
    ) -> float:
        token = tokenize_text(term)
        length_norm = (
            1 - b + b * (self.doc_lengths[doc_id] / self.__get_average_doc_length())
        )
        if len(token) > 1:
            raise ValueError("BM245 TF can only be retrieved for single terms.")
        term = token[0]
        tf = self.get_tf(doc_id, term)
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def bm25(self, doc_id: int, term: str) -> float:
        tf = self.get_bm25_tf(doc_id, term)
        idf = self.get_bm25_idf(term)
        return tf * idf

    def bm25_search(self, query: str, limit: int = DEFAULT_SEARCH_LIMIT):
        print("DEBUG: Performing BM25 search for query:", query)
        query_tokens = tokenize_text(query)
        print("DEBUG: Query tokens:", query_tokens)
        print("DEBUG: Number of documents in index:", len(self.docmap))
        scores: dict[int, float] = {}
        for term in query_tokens:
            matching_doc_ids = self.get_documents(term)
            print(f"DEBUG: Term '{term}' matches {len(matching_doc_ids)} documents.")
            for doc_id in matching_doc_ids:
                if doc_id not in scores:
                    scores[doc_id] = 0.0
                scores[doc_id] += self.bm25(doc_id, term)
        print("DEBUG: Computed scores for documents:", len(scores))
        ranked_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        results = []
        for doc_id, _ in ranked_docs[:limit]:
            result = self.docmap.get(doc_id, {}).copy()
            result["score"] = scores[doc_id]
            results.append(result)
        return results

    def build(self, documents: list[dict]):
        for doc in documents:
            doc_id = doc["id"]
            self.docmap[doc_id] = doc
            self.__add_document(doc_id, f"{doc['title']} {doc['description']}")

    def save(self):
        if not os.path.exists("cache/"):
            os.makedirs("cache/")
        with open("cache/index.pkl", "wb") as f:
            pickle.dump(self.index, f)
        with open("cache/docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)
        with open("cache/term_frequencies.pkl", "wb") as f:
            pickle.dump(self.term_frequencies, f)
        with open("cache/doc_lengths.pkl", "wb") as f:
            pickle.dump(self.doc_lengths, f)

    def load(self):
        try:
            with open("cache/index.pkl", "rb") as f:
                self.index = pickle.load(f)
            with open("cache/docmap.pkl", "rb") as f:
                self.docmap = pickle.load(f)
            with open("cache/term_frequencies.pkl", "rb") as f:
                self.term_frequencies = pickle.load(f)
            with open("cache/doc_lengths.pkl", "rb") as f:
                self.doc_lengths = pickle.load(f)
        except FileNotFoundError:
            print("Inverted index files not found in cache/")


def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    idx = InvertedIndex()
    idx.load()
    query_tokens = tokenize_text(query)
    seen, results = set(), []
    for query_token in query_tokens:
        matching_doc_ids = idx.get_documents(query_token)
        for doc_id in matching_doc_ids:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            doc = idx.docmap[doc_id]
            results.append(doc)
            if len(results) >= limit:
                return results

    return results


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text


def tokenize_text(text: str) -> list[str]:
    text = preprocess_text(text)
    stopwords = load_stopwords()
    stemmer = PorterStemmer()
    tokens = text.split()
    valid_tokens = []
    for token in tokens:
        if token in stopwords:
            continue
        if token:
            token = stemmer.stem(token)
            valid_tokens.append(token)
    return valid_tokens
