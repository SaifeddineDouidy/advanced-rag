import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.pipeline.ingestion import run_ingestion_pipeline
from src.pipeline.query import create_rag_chain

app = FastAPI(
    title="RAG System API",
    description="API for interacting with the RAG system.",
    version="1.0.0",
)

# Define a root folder for storing FAISS indexes
INDEX_ROOT = "./faiss_indexes"

class IngestRequest(BaseModel):
    file_path: str
    index_name: str # e.g., "my_book_index"

class QueryRequest(BaseModel):
    query: str
    index_name: str

@app.post("/ingest", summary="Ingest a PDF and create a FAISS index")
def ingest_document(request: IngestRequest):
    if not os.path.exists(request.file_path):
        raise HTTPException(status_code=404, detail="File not found.")
    
    index_folder = os.path.join(INDEX_ROOT, request.index_name)
    
    try:
        run_ingestion_pipeline(request.file_path, index_folder)
        return {"message": f"Successfully ingested {request.file_path} into index '{request.index_name}'"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

@app.post("/query", summary="Query a FAISS index")
def query_index(request: QueryRequest):
    index_folder = os.path.join(INDEX_ROOT, request.index_name)
    
    if not os.path.exists(index_folder):
        raise HTTPException(status_code=404, detail=f"Index '{request.index_name}' not found.")
    
    try:
        rag_chain = create_rag_chain(index_folder)
        answer = rag_chain.invoke({"query": request.query})
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {e}")