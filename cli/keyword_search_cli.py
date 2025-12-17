import argparse

from lib.search_utils import BM25_B, load_movies
from lib.keyword_search import search_command, InvertedIndex
from lib.search_utils import BM25_K1


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    subparsers.add_parser("build", help="Build inverted index from movie dataset")
    tf_parser = subparsers.add_parser(
        "tf", help="Get term frequency for a document and term"
    )
    idf_parser = subparsers.add_parser(
        "idf", help="Get inverse document frequency for a term"
    )
    tfidf_parser = subparsers.add_parser(
        "tfidf", help="Get TF-IDF for a document and term"
    )
    bm25_idf_parser = subparsers.add_parser(
        "bm25idf", help="Get BM25 inverse document frequency for a term"
    )
    bm25_tf_parser = subparsers.add_parser(
        "bm25tf", help="Get BM25 TF score for a given document ID and term"
    )
    search_parser.add_argument("query", type=str, help="Search query")
    tf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term to get frequency for")
    idf_parser.add_argument("term", type=str, help="Term to get IDF for")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF for")
    tfidf_parser.add_argument("doc_id", type=int, help="Document ID")
    tfidf_parser.add_argument("term", type=str, help="Term to get TF-IDF for")
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument(
        "k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 parameter"
    )
    bm25_tf_parser.add_argument(
        "b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 B parameter"
    )
    bm25search_parser = subparsers.add_parser(
        "bm25search", help="Search movies using full BM25 scoring"
    )
    bm25search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    match args.command:
        case "search":
            print("Searching for:", args.query)
            results = search_command(args.query)
            for i, res in enumerate(results, 1):
                print(f"{i}. {res['title']} (ID: {res['id']})")
        case "tf":
            print(
                f"Getting term frequency for doc ID {args.doc_id} and term '{args.term}'"
            )
            indexed = InvertedIndex()
            indexed.load()
            tf = indexed.get_tf(args.doc_id, args.term)
            print(f"Term Frequency: {tf}")
        case "idf":
            print(f"Getting inverse document frequency for term '{args.term}'")
            indexed = InvertedIndex()
            indexed.load()
            idf = indexed.get_idf(args.term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")
        case "tfidf":
            print(f"Getting TF-IDF for doc ID {args.doc_id} and term '{args.term}'")
            indexed = InvertedIndex()
            indexed.load()
            tf = indexed.get_tf(args.doc_id, args.term)
            idf = indexed.get_idf(args.term)
            tf_idf = tf * idf
            print(
                f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}"
            )
        case "bm25idf":
            print(f"Getting BM25 inverse document frequency for term '{args.term}'")
            indexed = InvertedIndex()
            indexed.load()
            bm25_idf = indexed.get_bm25_idf(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25_idf:.2f}")
        case "bm25tf":
            print(
                f"Getting BM25 TF score for doc ID {args.doc_id} and term '{args.term}'"
            )
            indexed = InvertedIndex()
            indexed.load()
            bm25tf = indexed.get_bm25_tf(args.doc_id, args.term, k1=args.k1, b=args.b)
            print(
                f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25tf:.2f}"
            )
        case "bm25search":
            print("Searching for:", args.query)
            indexed = InvertedIndex()
            indexed.load()
            results = indexed.bm25_search(args.query)
            for i, res in enumerate(results, 1):
                print(
                    f"{i}. ({res['id']}) {res['title']} - Score: {res.get('score', 0):.2f}"
                )
        case "build":
            print("Building inverted index...")
            indexed = InvertedIndex()
            indexed.build(load_movies())
            indexed.save()
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
