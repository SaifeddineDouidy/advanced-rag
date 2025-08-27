import os
import pickle
from src.components.document_loader import load_pdf
from src.components.text_processing import clean_text
from src.components.chunking import get_parent_child_chunks
from src.components.embedding import get_embedding_model
from src.components.vector_store import create_faiss_vector_store, save_faiss_vector_store

def run_ingestion_pipeline(file_path: str, index_folder: str):
    """
    Runs the complete data ingestion pipeline and saves the FAISS index
    and parent documents to a local folder.
    """
    print("--- Starting Ingestion Pipeline ---")

    # 1. Load & Clean
    print(f"Loading and cleaning PDF: {file_path}")
    documents = load_pdf(file_path)
    cleaned_documents = clean_text(documents)

    # 2. Chunk
    print("Chunking documents...")
    child_chunks, parent_docs_dict = get_parent_child_chunks(cleaned_documents)

    # 3. Embed & Create Vector Store
    print("Initializing embedding model and creating FAISS index...")
    embedding_model = get_embedding_model()
    vector_store = create_faiss_vector_store(child_chunks, embedding_model)

    # 4. Save to disk
    print(f"Saving FAISS index to '{index_folder}'...")
    os.makedirs(index_folder, exist_ok=True)
    save_faiss_vector_store(vector_store, index_folder)

    # 5. Save parent docs dict
    parent_docs_path = os.path.join(index_folder, "parent_docs.pkl")
    print(f"Saving parent documents to '{parent_docs_path}'...")
    with open(parent_docs_path, "wb") as f:
        pickle.dump(parent_docs_dict, f)

    print("--- Ingestion Pipeline Complete ---")
