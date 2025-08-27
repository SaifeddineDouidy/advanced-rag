import os
import pickle
from operator import itemgetter
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough, RunnableLambda
from langchain.schema.output_parser import StrOutputParser
from src.components.llm import get_llm
from src.components.embedding import get_embedding_model
from src.components.vector_store import load_faiss_vector_store

def create_rag_chain(index_folder: str):
    """
    Creates the main RAG chain for querying by loading the FAISS index
    and parent documents from a local folder.
    """
    # 1. Load components from disk
    embedding_model = get_embedding_model()
    vector_store = load_faiss_vector_store(index_folder, embedding_model)
    
    parent_docs_path = os.path.join(index_folder, "parent_docs.pkl")
    with open(parent_docs_path, "rb") as f:
        parent_docs_dict = pickle.load(f)

    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    llm = get_llm()

    # 2. Define the RAG chain
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    template = """Answer the question based only on the following context. If the context is empty, say you could not find an answer in the document.

    Context:
    {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)

    # This dictionary defines the inputs to the prompt template.
    inputs = {
        "context": itemgetter("question") 
                   | retriever 
                   | RunnableLambda(lambda docs: [parent_docs_dict[doc.metadata['parent_id']] for doc in docs]) 
                   | RunnableLambda(format_docs),
        "question": itemgetter("question")
    }

    rag_chain = (
        RunnablePassthrough.assign(question=itemgetter("query")) # Assumes input is a dict like {"query": "..."}
        | inputs
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain