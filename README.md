# 🧠 Advanced RAG System for PDFs

This project is a comprehensive Retrieval-Augmented Generation (RAG) system designed to answer questions from PDF documents. It uses a sophisticated Parent-Child retrieval strategy and a fully local, open-source stack for embedding and retrieval, orchestrated with LangChain.

## ✨ Features

- **📄 PDF Processing:** Ingests and extracts text from PDF files.
- **🔗 Parent-Child Chunking:** Maintains contextual integrity by splitting documents into large parent chunks for context and small child chunks for precise searching.
- **🧠 Local Embeddings:** Uses Hugging Face SentenceTransformers for high-quality, private, and free text embeddings.
- **⚡ Fast Retrieval:** Employs a FAISS vector store for rapid, in-memory similarity searches.
- **🤖 LLM Generation:** Leverages the Gemini API to generate accurate, context-aware answers.
- **🌐 API Interface:** Exposes all functionality through a clean FastAPI server.

## 🛠️ Tech Stack

- **Orchestration:** LangChain
- **Generative LLM:** Google Gemini
- **Embeddings:** Hugging Face SentenceTransformers (`all-MiniLM-L6-v2`)
- **Vector Store:** FAISS (File-based)
- **Web Framework:** FastAPI
- **PDF Parsing:** PyMuPDF

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.9+
- A Google API Key with the "Generative Language API" enabled.

### 2. Installation

Clone the repository and install the required dependencies:
```bash
git clone [<your-repo-url>](https://github.com/SaifeddineDouidy/advanced-rag)
cd advanced-rag
pip install -r requirements.txt
```

### 3. Configuration

Create a `.env` file in the root directory and add your Google API key:
```
GOOGLE_API_KEY="YOUR_GOOGLE_API_KEY"
```

### 4. Running the Application

Place a PDF you want to query into the `data/` directory. Then, start the FastAPI server:
```bash
uvicorn src.main:app --reload
```

## ⚙️ Usage

Once the server is running, you can access the interactive API documentation at `http://127.0.0.1:8000/docs`.

### Ingest a Document

- Use the `/ingest` endpoint to process a PDF and create a FAISS index. The `index_name` will be a new folder created under `faiss_indexes/`.

### Query a Document

- Use the `/query` endpoint to ask a question. Make sure to provide the same `index_name` that you used during ingestion.
