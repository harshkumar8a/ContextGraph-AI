from backend.retrieval.retriever import (
    retrieve_and_rerank
)
from backend.utils.util import *
from backend.prompts.rag_prompt import (
    RAG_PROMPT_TEMPLATE
)
from langchain_ollama import ChatOllama
from backend.constants.constant import *
from dotenv import load_dotenv

load_dotenv()


llm = ChatOllama(
    model=LLM_MODEL,
    base_url=BASE_URL,
    temperature=0,
)


# RETRIEVAL NODE
def retrieve_node(state):
    question = state["question"]
    docs = retrieve_and_rerank(question)

    return {
        "retrieved_docs": docs
    }


# CONTEXT NODE
def context_node(state):
    docs = state["retrieved_docs"]
    context = build_context(docs)
    sources = format_sources(docs)

    return {
        "context": context,
        "sources": sources,
    }


# GENERATION NODE
def generate_node(state):

    question = state["question"]

    context = state["context"]

    prompt = RAG_PROMPT_TEMPLATE.format(
        context=context,
        question=question,
    )

    response = llm.invoke(prompt)

    return {
        "answer": response.content
    }