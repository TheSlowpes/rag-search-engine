import argparse

from lib.semantic_search import verify_model

def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    verify_parser = subparsers.add_parser("verify", help="Verify semantic search setup")
    args = parser.parse_args()

    match args.command:
        case "verify":
            model_name = "all-MiniLM-L6-v2"
            verify_model(model_name)
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
