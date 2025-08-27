from sentence_transformers import CrossEncoder

def get_reranker_model():
    """
    Initializes and returns a SentenceTransformer Cross-Encoder model.
    Downloads the model on the first run.
    """
    # We use a model specifically trained for reranking
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")