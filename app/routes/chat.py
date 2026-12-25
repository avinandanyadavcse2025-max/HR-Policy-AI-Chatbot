
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.vector_store import search_chunks
from app.services.llm import generate_answer


router = APIRouter()

FALLBACK_ANSWER = (
    "This information is not available in the HR policy handbook."
)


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
    # No fixed reranking threshold:
    # Cross-Encoder scores are ranking scores,
    # not probabilities.

    retrieved_chunks = search_chunks(
        question,
        top_k=5
    )

    if not retrieved_chunks:

        return {
            "question": question,
            "answer": FALLBACK_ANSWER,
            "context": [],
            "sources": []
        }

    context = "\n\n".join(
        item["text"]
        for item in retrieved_chunks
    )

    answer = generate_answer(
        question,
        context
    )

    sources = [
        {
            "filename": item["filename"],
            "page_number": item["page_number"],
            "text": item["text"],
            "rerank_score": item.get("rerank_score"),
            "hybrid_score": item.get("hybrid_score"),
            "distance": item.get("distance")
        }
        for item in retrieved_chunks
    ]

    return {
        "question": question,
        "answer": answer,
        "context": [
            item["text"]
            for item in retrieved_chunks
        ],
        "sources": sources
    }
