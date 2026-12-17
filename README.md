# RAGEval

A full-stack, **100% local** Retrieval-Augmented Generation (RAG) lab for ingesting PDFs, comparing **Dense**, **BM25**, and **Hybrid (Reciprocal Rank Fusion)** retrieval side by side, and evaluating RAG pipelines directly on the questions you ask—powered by **FastAPI**, **ChromaDB**, **Ollama**, and **Streamlit**.

---

## ✨ Key Features

- **Browser-Based PDF Upload & Ingestion**: Select and upload one or more PDFs directly from the Streamlit UI (`POST /upload`), automatically extracting text, chunking with overlap, embedding with `all-MiniLM-L6-v2`, and storing persistently in local `chroma_db/`.
- **Three Retrieval Strategies**:
  - **Dense Retrieval**: Semantic vector search using Sentence-Transformers and ChromaDB.
  - **BM25 Retrieval**: Exact keyword matching via `rank-bm25` (great for IDs, invoice numbers, vehicle numbers, and codes).
  - **Hybrid Retrieval (RRF)**: Combines Dense and BM25 rankings using **Reciprocal Rank Fusion** ($k = 60$).
- **Side-by-Side Retriever Comparison**: Inspect the top ranked chunks returned by Dense, BM25, and Hybrid for the same query.
- **Question-Driven RAG Evaluation (No Hardcoded Test Bank)**:
  - Automatically pulls the questions you asked during your session.
  - Computes **Hit Rate@k** and **MRR@k** using key terms extracted directly from your questions.
  - Runs **LLM-as-a-Judge** (via local Ollama) to score **Faithfulness (Groundedness)** and **Answer Relevance** on a `0.0`–`1.0` scale with short judge rationales.
- **Interactive Dark + Ice-Blue UI**: Single continuous scroll-down dashboard featuring styled KPI cards and interactive **Plotly** donut/pie charts (plus a grouped bar overview option).

---

## 🏗️ Project Structure

```text
.
├── ingest.py          # PDF text extraction, chunking, embedding & ChromaDB persistence
├── retrieve.py        # Dense, BM25, and Hybrid (RRF) retrieval + Ollama generation
├── evaluate.py        # Question-driven Hit Rate@k, MRR@k & LLM-as-a-Judge scoring
├── main.py            # Local FastAPI backend (/health, /upload, /ingest, /ask, /compare, /evaluate)
├── ui.py              # Single-scroll Streamlit UI with interactive Plotly pie charts
├── requirements.txt   # Python dependencies
└── files/             # Local folder where uploaded PDFs are stored (auto-created)
```

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit, Plotly
- **Backend**: FastAPI, Uvicorn
- **Vector Store**: ChromaDB (local persistent storage)
- **Embeddings**: Sentence-Transformers (`all-MiniLM-L6-v2`)
- **Keyword Search**: `rank-bm25` (`BM25Okapi`)
- **Local LLM & Judge**: Ollama (`llama3.2`)

---

## 🚀 Quick Start (Local Setup)

### 1. Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally

### 2. Pull the Local LLM Model
```bash
ollama pull llama3.2
```

### 3. Clone & Install Dependencies
```bash
git clone https://github.com/Haricharanpampad/RAG-Basics.git
cd RAG-Basics

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt plotly
```

### 4. Start the FastAPI Backend (Terminal 1)
```bash
uvicorn main:app --reload --port 8000
```
Verify it is running at `http://127.0.0.1:8000/health` (returns `{"status": "ok"}`).

### 5. Start the Streamlit UI (Terminal 2)
```bash
streamlit run ui.py
```
Open the URL shown in your terminal (usually `http://localhost:8501`).

---

## 📊 How Evaluation Works

1. **Retrieval Metrics** (no LLM required):
   - **Hit Rate@k**: Fraction of your asked questions where a chunk matching the question's extracted key terms appears in the top-$k$ results.
   - **MRR@k (Mean Reciprocal Rank)**: Average of $\frac{1}{\text{rank}}$ for the best matching chunk across your questions (Rank 1 = `1.0`, Rank 2 = `0.5`, Rank 3 = `0.33`, missing = `0.0`).
2. **Generation Metrics (LLM-as-a-Judge via Ollama)**:
   - **Faithfulness (`0.0`–`1.0`)**: Checks whether every claim in the answer is directly supported by the retrieved context (or is a valid refusal).
   - **Answer Relevance (`0.0`–`1.0`)**: Checks how directly and accurately the answer addresses your question.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Check if the FastAPI server is running |
| `POST` | `/upload` | Upload PDF(s) from the UI and ingest into ChromaDB |
| `POST` | `/ingest` | Re-ingest all PDFs inside the local `files/` folder |
| `POST` | `/ask` | Retrieve top chunks and generate an answer with Ollama |
| `POST` | `/compare` | Compare top retrieved chunks across Dense, BM25, and Hybrid |
| `POST` | `/evaluate` | Run Hit Rate@k, MRR@k, and LLM-as-a-Judge on user questions |

---

## 📝 License

This project is intended for local learning, experimentation, and portfolio demonstration.