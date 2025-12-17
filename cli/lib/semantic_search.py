from sentence_transformers import SentenceTransformer

class SemanticSearch:
    def __init__(self, model: str):
        self.model = SentenceTransformer(model)

def verify_model(model: str):
    search = SemanticSearch(model)
    print(f"Model loaded: {search.model}")
    print(f"Max sequence length: {search.model.max_seq_length}")
