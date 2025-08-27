from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document
from langchain.embeddings.base import Embeddings

def create_faiss_vector_store(documents: list[Document], embedding_model: Embeddings):
    """Creates a FAISS vector store from documents."""
    return FAISS.from_documents(documents, embedding_model)

def save_faiss_vector_store(vector_store, folder_path: str):
    """Saves a FAISS vector store to a local folder."""
    vector_store.save_local(folder_path)

def load_faiss_vector_store(folder_path: str, embedding_model: Embeddings):
    """Loads a FAISS vector store from a local folder."""
    return FAISS.load_local(folder_path, embedding_model, allow_dangerous_deserialization=True)