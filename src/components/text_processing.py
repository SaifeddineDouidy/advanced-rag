import re
from langchain.docstore.document import Document

def clean_text(documents: list[Document]) -> list[Document]:
    """
    Cleans the text content of a list of LangChain Documents.

    - Merges hyphenated words.
    - Removes multiple newlines.
    - Removes any whitespace characters except single spaces.
    """
    cleaned_documents = []
    for doc in documents:
        text = doc.page_content
        
        # Merge hyphenated words
        text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
        
        # Remove multiple newlines
        text = re.sub(r"\n{2,}", "\n", text)
        
        # Remove any whitespace characters except single spaces
        text = re.sub(r"[ \t]+", " ", text)
        
        cleaned_documents.append(Document(page_content=text, metadata=doc.metadata))
        
    return cleaned_documents