from pathlib import Path
import hashlib

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chroma_db"
FILES_DIR = BASE_DIR / "files"
COLLECTION_NAME = "pdf_collection"


def extract_and_chunk_pdf(file_path: Path, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Use chunk_size > 0 and 0 <= chunk_overlap < chunk_size")

    reader = PdfReader(str(file_path))
    full_text = "\n".join(
        text for page in reader.pages if (text := page.extract_text())
    )
    chunks = []
    step = chunk_size - chunk_overlap
    for start in range(0, len(full_text), step):
        chunk = full_text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def _get_chroma_collection():
    DB_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(DB_PATH))
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
    )


def ingest_pdf_paths(pdf_paths: list[Path]) -> dict:
    """Ingest a specific list of local PDF file paths into ChromaDB."""
    collection = _get_chroma_collection()
    summary = {}
    valid_paths = [Path(p).resolve() for p in pdf_paths if Path(p).exists()]

    for pdf_path in valid_paths:
        chunks = extract_and_chunk_pdf(pdf_path)
        source = pdf_path.name
        # Replace this PDF's old chunks on re-ingestion to avoid duplicate accumulation.
        try:
            collection.delete(where={"source": source})
        except Exception:
            pass

        if chunks:
            file_key = hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]
            ids = [f"{file_key}_{i}" for i in range(len(chunks))]
            metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]
            collection.add(documents=chunks, ids=ids, metadatas=metadatas)
        summary[source] = len(chunks)

    return {
        "pdf_count": len(valid_paths),
        "files": summary,
        "total_chunks": sum(summary.values()),
    }


def ingest_folder(folder_path: str, recursive: bool = False) -> dict:
    folder = Path(folder_path).resolve()
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")

    pdf_files = sorted(folder.rglob("*.pdf") if recursive else folder.glob("*.pdf"))
    return ingest_pdf_paths(pdf_files)


if __name__ == "__main__":
    result = ingest_folder(str(FILES_DIR))
    print(result)