from fastapi import APIRouter
from backend.api.schemas import (
    QueryRequest,
    QueryResponse,
)
from backend.graph.graph_builder import (
    rag_graph
)

router = APIRouter()


# HEALTH CHECK
@router.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


# RAG QUERY ENDPOINT
@router.post(
    "/ask",
    response_model=QueryResponse
)
def ask_question(request: QueryRequest):

    response = rag_graph.invoke({
        "question": request.question
    })

    return QueryResponse(
        question=response["question"],
        answer=response["answer"],
        context=response["context"],
        sources=response["sources"],
    )