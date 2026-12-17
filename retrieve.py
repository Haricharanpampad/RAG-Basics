
def retrieve_documents(collection, question: str, method: str = "hybrid", top_k: int = 3):
    """Return ranked chunk records using dense, BM25, or hybrid retrieval."""
    method = method.lower()
    if method not in {"dense", "bm25", "hybrid"}:
        raise ValueError("method must be 'dense', 'bm25', or 'hybrid'")

    stored = collection.get(include=["documents", "metadatas"])
    documents = stored.get("documents") or []
    ids = stored.get("ids") or []
    metadatas = stored.get("metadatas") or [{} for _ in documents]
    if not documents:
        return []

    limit = min(10, len(documents))
    dense_ids = []
    if method in {"dense", "hybrid"}:
        dense = collection.query(query_texts=[question], n_results=limit)
        dense_ids = dense["ids"][0]

    bm25_ids = []
    if method in {"bm25", "hybrid"}:
        corpus = [tokenize(doc) for doc in documents]
        bm25 = BM25Okapi(corpus)
        scores = bm25.get_scores(tokenize(question))
        sparse_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:limit]
        bm25_ids = [ids[i] for i in sparse_indices]

    if method == "dense":
        ranked_ids = dense_ids[:top_k]
    elif method == "bm25":
        ranked_ids = bm25_ids[:top_k]
    else:
        # Reciprocal Rank Fusion: documents ranked highly by both methods rise to the top.
        rrf_scores = {}
        rrf_k = 60
        for ranking in (dense_ids, bm25_ids):
            for rank, doc_id in enumerate(ranking, start=1):
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        ranked_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

    lookup = {
        doc_id: {"text": doc, "source": (meta or {}).get("source", "Unknown source")}
        for doc_id, doc, meta in zip(ids, documents, metadatas)
    }
    return [lookup[doc_id] for doc_id in ranked_ids if doc_id in lookup]


def compare_retrieval_methods(question: str, top_k: int = 3):
    collection = get_collection()
    return {
        method: retrieve_documents(collection, question, method=method, top_k=top_k)
        for method in ("dense", "bm25", "hybrid")
    }


def ask_question(question: str, method: str = "hybrid"):
    collection = get_collection()
    retrieved = retrieve_documents(collection, question, method=method, top_k=3)
    if not retrieved:
        return {"answer": "No documents found. Please process your PDFs first.", "sources": []}

    context = "\n\n---\n\n".join(
        f"Source: {item['source']}\n{item['text']}" for item in retrieved
    )
    prompt = f"""Answer the question using ONLY the context below.
If the context does not contain the answer, say that the information is not present in the documents.
Do not invent details.

Context:
{context}

Question: {question}
Answer:"""

    response = ollama_client.generate(model=OLLAMA_MODEL, prompt=prompt)
    return {
        "answer": response["response"],
        "sources": [item["text"] for item in retrieved],
        "retrieval_method": method,
    }
