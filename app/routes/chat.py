
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.vector_store import search_chunks
from app.services.llm import generate_answer

router = APIRouter()

FALLBACK_ANSWER = (
    "This information is not available in the HR policy handbook."
)

# Experimental Cross-Encoder threshold
RERANK_SCORE_THRESHOLD = 0.0


class ChatRequest(BaseModel):
    question: str


@router.post("/chat")
def chat_with_hr_policy(request: ChatRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    # Hybrid retrieval + Cross-Encoder reranking
    retrieved_chunks = search_chunks(question, top_k=3)

    # Keep only sufficiently relevant results
    relevant_chunks = [
        item for item in retrieved_chunks
        if item.get("rerank_score") is not None
        and item["rerank_score"] >= RERANK_SCORE_THRESHOLD
    ]

    if not relevant_chunks:
        return {
            "question": question,
            "answer": FALLBACK_ANSWER,
            "context": [],
            "sources": []
        }

    context = "\n\n".join(
        item["text"] for item in relevant_chunks
    )

    answer = generate_answer(question, context)

    sources = [
        {
            "filename": item["filename"],
            "page_number": item["page_number"],
            "text": item["text"],
            "rerank_score": item.get("rerank_score"),
            "hybrid_score": item.get("hybrid_score"),
            "distance": item.get("distance")
        }
        for item in relevant_chunks
    ]

    return {
        "question": question,
        "answer": answer,
        "context": [item["text"] for item in relevant_chunks],
        "sources": sources
    }
