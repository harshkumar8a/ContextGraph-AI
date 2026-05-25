from langchain_ollama import ChatOllama
from backend.retrieval.retriever import (
    retrieve_and_rerank
)
from backend.utils.util import *
from backend.prompts.rag_prompt import (
    RAG_PROMPT_TEMPLATE
)
from backend.constants.constant import *
from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq

llm = os.getenv("Groq_API_KEY")

load_dotenv()


# LLM
llm = ChatGroq(
    model=llm,
    temperature=0
)


# MAIN RAG FUNCTION
def ask_rag(query: str):

    # Retrieval
    docs = retrieve_and_rerank(query)

    if not docs:
        return {
            "answer": (
                "I could not find relevant "
                "information in the documents."
            ),
            "sources": [],
        }

    # Context Building
    context = build_context(docs)

    # Prompt Creation
    prompt = RAG_PROMPT_TEMPLATE.format(
        context=context,
        question=query,
    )

    # LLM Generation
    response = llm.invoke(prompt)

    # Citations
    sources = format_sources(docs)

    return {
        "answer": response.content,
        "sources": sources,
    }