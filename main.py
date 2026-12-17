from pathlib import Path
import shutil
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from evaluate import run_evaluation
from ingest import ingest_folder, ingest_pdf_paths
from retrieve import ask_question, compare_retrieval_methods

app = FastAPI(title="RAG Document Assistant (Local)")
BASE_DIR = Path(__file__).resolve().parent
PDF_FOLDER = BASE_DIR / "files"


class QuestionRequest(BaseModel):
    question: str
    method: str = "hybrid"


class CompareRequest(BaseModel):
    question: str


class EvalCaseItem(BaseModel):
    question: str
    expected_keyword: str = ""
    expected_answer: str = ""


class EvaluateRequest(BaseModel):
    questions: list[str] = Field(default_factory=list)
    test_cases: list[EvalCaseItem] = Field(default_factory=list)
    top_k: int = 3
    use_llm_judge: bool = True


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/upload")
async def upload_documents(files: list[UploadFile] = File(...)):
    """Save user-selected PDF files from the UI into local files/ and ingest them into ChromaDB."""
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    PDF_FOLDER.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for uploaded in files:
        filename = Path(uploaded.filename or "").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Only PDF files are supported. Invalid file: {uploaded.filename}",
            )
        dest = PDF_FOLDER / filename
        with dest.open("wb") as buffer:
            shutil.copyfileobj(uploaded.file, buffer)
        saved_paths.append(dest)

    try:
        result = ingest_pdf_paths(saved_paths)
        return {
            "message": "Uploaded PDFs ingested into local ChromaDB.",
            "pdf_count": result["pdf_count"],
            "files": list(result["files"].keys()),
            "total_chunks": result["total_chunks"],
            "chunk_counts": result["files"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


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


@app.post("/evaluate")
def evaluate(request: EvaluateRequest) -> dict[str, Any]:
    cases: list[dict[str, str]] = []
    for q in request.questions:
        if q.strip():
            cases.append({"question": q.strip(), "expected_keyword": "", "expected_answer": ""})
    for c in request.test_cases:
        if c.question.strip():
            cases.append(c.model_dump())

    if not cases:
        raise HTTPException(
            status_code=400,
            detail="Please provide at least one question asked by the user for evaluation.",
        )
    try:
        return run_evaluation(
            test_cases=cases,
            top_k=request.top_k,
            use_llm_judge=request.use_llm_judge,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc