import json
import re
from typing import Any

from retrieve import (
    OLLAMA_MODEL,
    ask_question,
    get_collection,
    ollama_client,
    retrieve_documents,
)

# Stopwords for extracting key terms directly from a user question when no explicit keyword is given.
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did",
    "do", "does", "for", "from", "get", "give", "has", "have", "how", "i",
    "in", "is", "it", "its", "list", "me", "my", "of", "on", "or", "please",
    "show", "tell", "that", "the", "their", "them", "there", "these", "they",
    "this", "to", "was", "what", "when", "where", "which", "who", "whom",
    "whose", "why", "will", "with", "would", "you", "your",
}


def extract_query_terms(question: str) -> list[str]:
    """Extract meaningful terms from the user's question (preserving exact tokens like IDs/numbers)."""
    tokens = re.findall(r"[A-Za-z0-9_-]+", question)
    terms: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in _STOPWORDS:
            continue
        if len(low) >= 2 and tok not in terms:
            terms.append(tok)
    return terms


def _find_best_keyword_rank(retrieved: list[dict[str, str]], question: str, expected_keyword: str = "") -> int | None:
    """Find 1-based rank of the best matching chunk using expected_keyword or terms extracted from question."""
    if expected_keyword and expected_keyword.strip() == "__NONE__":
        return None

    if expected_keyword and expected_keyword.strip():
        kw = expected_keyword.strip().lower()
        for idx, item in enumerate(retrieved, start=1):
            if kw in item["text"].lower():
                return idx
        return None

    terms = [t.lower() for t in extract_query_terms(question)]
    if not terms:
        return 1 if retrieved else None

    best_rank = None
    best_hits = 0
    for idx, item in enumerate(retrieved, start=1):
        chunk_lower = item["text"].lower()
        hits = sum(1 for t in terms if t in chunk_lower)
        if hits > best_hits:
            best_hits = hits
            best_rank = idx

    return best_rank if best_hits > 0 else None


def _extract_json_score(raw_text: str) -> tuple[float, str]:
    """Parse a JSON object containing score (0.0-1.0) and reason from LLM judge output."""
    match = re.search(r"\{[\s\S]*\}", raw_text)
    if match:
        try:
            parsed = json.loads(match.group(0))
            score = float(parsed.get("score", 0.0))
            score = max(0.0, min(1.0, score))
            reason = str(parsed.get("reason", "")).strip()
            return round(score, 2), reason
        except (ValueError, TypeError):
            pass

    num_match = re.search(r"\b(0(?:\.\d+)?|1(?:\.0+)?)\b", raw_text)
    if num_match:
        return round(float(num_match.group(1)), 2), raw_text.strip()[:160]
    return 0.0, "Could not parse judge output."


def judge_faithfulness(question: str, context: str, answer: str) -> dict[str, Any]:
    """Use local Ollama LLM as a judge to check whether the answer is grounded in context."""
    prompt = f"""You are a strict RAG evaluation judge measuring FAITHFULNESS (groundedness).
Check whether every claim in the generated answer is directly supported by the provided context or is a valid refusal when the context lacks the answer. Do not use outside knowledge.

Return ONLY valid JSON with keys "score" (a float from 0.0 to 1.0) and "reason" (one short sentence).

Question: {question}

Context:
{context}

Answer:
{answer}

JSON:"""
    response = ollama_client.generate(model=OLLAMA_MODEL, prompt=prompt)
    score, reason = _extract_json_score(response.get("response", ""))
    return {"faithfulness": score, "faithfulness_reason": reason}


def judge_answer_relevance(question: str, answer: str, expected_answer: str = "") -> dict[str, Any]:
    """Use local Ollama LLM as a judge to check whether the answer addresses the question."""
    expected_block = f"\nReference expectation: {expected_answer}" if expected_answer else ""
    prompt = f"""You are a strict RAG evaluation judge measuring ANSWER RELEVANCE.
Score from 0.0 to 1.0 how directly and helpfully the answer addresses the user's question (or appropriately states that the document does not contain the answer).{expected_block}

Return ONLY valid JSON with keys "score" (a float from 0.0 to 1.0) and "reason" (one short sentence).

Question: {question}

Answer:
{answer}

JSON:"""
    response = ollama_client.generate(model=OLLAMA_MODEL, prompt=prompt)
    score, reason = _extract_json_score(response.get("response", ""))
    return {"answer_relevance": score, "relevance_reason": reason}


def evaluate_method(
    method: str,
    test_cases: list[dict[str, str]],
    top_k: int = 3,
    use_llm_judge: bool = True,
) -> dict[str, Any]:
    """Evaluate retrieval (Hit Rate@k, MRR@k) and optionally generation (LLM-as-a-Judge) from user questions."""
    collection = get_collection()

    if not test_cases:
        return {
            "method": method,
            f"hit_rate@{top_k}": 0.0,
            f"mrr@{top_k}": 0.0,
            "avg_faithfulness": None,
            "avg_answer_relevance": None,
            "details": [],
        }

    hits = 0
    mrr_sum = 0.0
    faithfulness_scores: list[float] = []
    relevance_scores: list[float] = []
    details: list[dict[str, Any]] = []

    for case in test_cases:
        question = case["question"].strip()
        if not question:
            continue
        keyword = case.get("expected_keyword", "").strip()
        expected_answer = case.get("expected_answer", "").strip()
        extracted_terms = extract_query_terms(question)

        retrieved = retrieve_documents(collection, question, method=method, top_k=top_k)
        rank = _find_best_keyword_rank(retrieved, question, expected_keyword=keyword)

        if rank is not None:
            hits += 1
            mrr_sum += 1.0 / rank

        row: dict[str, Any] = {
            "question": question,
            "extracted_terms": extracted_terms,
            "matched_rank": rank,
            "hit": rank is not None,
        }

        if use_llm_judge:
            rag_out = ask_question(question, method=method)
            answer = rag_out.get("answer", "")
            context = "\n\n---\n\n".join(rag_out.get("sources", []))

            faith = judge_faithfulness(question, context, answer)
            rel = judge_answer_relevance(question, answer, expected_answer=expected_answer)

            faithfulness_scores.append(faith["faithfulness"])
            relevance_scores.append(rel["answer_relevance"])

            row.update(
                {
                    "answer": answer,
                    "faithfulness": faith["faithfulness"],
                    "faithfulness_reason": faith["faithfulness_reason"],
                    "answer_relevance": rel["answer_relevance"],
                    "relevance_reason": rel["relevance_reason"],
                }
            )

        details.append(row)

    denom = len(details)
    return {
        "method": method,
        f"hit_rate@{top_k}": round(hits / denom, 2) if denom else 0.0,
        f"mrr@{top_k}": round(mrr_sum / denom, 2) if denom else 0.0,
        "avg_faithfulness": round(sum(faithfulness_scores) / len(faithfulness_scores), 2)
        if faithfulness_scores
        else None,
        "avg_answer_relevance": round(sum(relevance_scores) / len(relevance_scores), 2)
        if relevance_scores
        else None,
        "details": details,
    }


def run_evaluation(
    test_cases: list[dict[str, str]],
    top_k: int = 3,
    use_llm_judge: bool = True,
) -> dict[str, Any]:
    """Run evaluation across dense, BM25, and hybrid retrieval using user-supplied questions."""
    valid_cases = [c for c in test_cases if c.get("question", "").strip()]
    if not valid_cases:
        raise ValueError("At least one user question is required for evaluation.")

    methods = ("dense", "bm25", "hybrid")
    summary = []
    by_method: dict[str, dict[str, Any]] = {}

    for method in methods:
        res = evaluate_method(
            method=method,
            test_cases=valid_cases,
            top_k=top_k,
            use_llm_judge=use_llm_judge,
        )
        by_method[method] = res
        summary.append(
            {
                "Method": method.upper(),
                f"Hit Rate@{top_k}": res[f"hit_rate@{top_k}"],
                f"MRR@{top_k}": res[f"mrr@{top_k}"],
                "Avg Faithfulness": res["avg_faithfulness"],
                "Avg Answer Relevance": res["avg_answer_relevance"],
            }
        )

    return {"summary": summary, "by_method": by_method}