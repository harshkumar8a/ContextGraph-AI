from pydantic import BaseModel


# REQUEST
class QueryRequest(BaseModel):
    question: str

# RESPONSE
class QueryResponse(BaseModel):
    question: str
    answer: str
    context: str
    sources: str