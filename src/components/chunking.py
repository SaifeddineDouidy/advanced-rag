import uuid
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

def get_parent_child_chunks(documents: list[Document]) -> tuple[list[Document], dict]:
    """
    Splits documents into parent and child chunks.

    Args:
        documents: A list of cleaned LangChain Documents.

    Returns:
        A tuple containing:
        - A list of all child documents.
        - A dictionary mapping parent chunk IDs to parent documents.
    """
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=40)
    
    parent_documents = parent_splitter.split_documents(documents)
    child_documents = []
    parent_docs_dict = {}

    for parent_doc in parent_documents:
        parent_id = str(uuid.uuid4())
        parent_doc.metadata["parent_id"] = parent_id
        parent_docs_dict[parent_id] = parent_doc
        
        child_docs = child_splitter.split_documents([parent_doc])
        for child_doc in child_docs:
            child_doc.metadata["parent_id"] = parent_id
            child_documents.append(child_doc)
            
    return child_documents, parent_docs_dict