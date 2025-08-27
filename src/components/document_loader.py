import fitz  # PyMuPDF
from langchain.docstore.document import Document

def load_pdf(file_path: str) -> list[Document]:
    """
    Loads a PDF file and extracts text content.

    Args:
        file_path: The path to the PDF file.

    Returns:
        A list containing a single LangChain Document object with the entire text content.
    """
    try:
        doc = fitz.open(file_path)
        text = ""
        for page in doc:
            text += page.get_text()
        
        # Create a LangChain Document
        # We use a single document for the whole PDF to make parent chunking easier later.
        metadata = {"source": file_path}
        return [Document(page_content=text, metadata=metadata)]

    except Exception as e:
        print(f"Error loading PDF {file_path}: {e}")
        return []