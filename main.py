from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ingest import ingest_folder
from retrieve import ask_question, compare_retrieval_methods

app = FastAPI(title="RAG Document Assistant")
BASE_DIR = Path(__file__).resolve().parent
PDF_FOLDER = BASE_DIR / "files"


class QuestionRequest(BaseModel):
    question: str
    method: str = "hybrid"


class CompareRequest(BaseModel):
    question: str


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/ingest")
def ingest_documents():
    if not PDF_FOLDER.exists():
        raise HTTPException(status_code=404, detail="The files folder does not exist.")
    if not list(PDF_FOLDER.glob("*.pdf")):
        raise HTTPException(status_code=404, detail="No PDF files found in the files folder.")
    try:
        result = ingest_folder(str(PDF_FOLDER), recursive=False)
        return {
            "message": "Folder ingestion completed.",
            "pdf_count": result["pdf_count"],
            "files": list(result["files"].keys()),
            "total_chunks": result["total_chunks"],
            "chunk_counts": result["files"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ask")
def ask(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        return ask_question(request.question, method=request.method)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/compare")
def compare(request: CompareRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        return compare_retrieval_methods(request.question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
