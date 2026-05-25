from typing import TypedDict, List


class GraphState(TypedDict):
    question: str
    retrieved_docs: List[dict]
    context: str
    answer: str
    sources: str