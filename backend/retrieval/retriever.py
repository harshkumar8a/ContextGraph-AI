# backend/retrieval/retriever.py
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from sentence_transformers import CrossEncoder
from dotenv import load_dotenv
from backend.constants.constant import *
from utils.util import *
import os

load_dotenv()
# =========================
# EMBEDDING MODEL
# =========================
EMBEDDINGS = OllamaEmbeddings(
    model=EMBED_MODEL,
    base_url=BASE_URL,
)


# =========================
# VECTOR STORE
# =========================
VECTORSTORE = Chroma(
    persist_directory=CHROMA_PERSIST_DIR,
    embedding_function=EMBEDDINGS,
    collection_name=CHROMA_COLLECTION_NAME,
)


# =========================
# RERANKER
# =========================
_cross_encoder = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# =========================
# RETRIEVAL FUNCTION
# =========================
def retrieve_and_rerank(
    query: str,
    k: int = 10,
    top_n: int = 4,
    min_score: float = 0.40,
) -> list:

    print(f"\n🔍 Query: {query}")

    print(
        f"📦 Total documents in DB: "
        f"{VECTORSTORE._collection.count()}"
    )

    # -----------------------------------
    # Stage 1: MMR Retrieval
    # -----------------------------------
    candidates = VECTORSTORE.max_marginal_relevance_search(
        query,
        k=k,
        fetch_k=20,
    )

    print(f"📄 Candidates retrieved: {len(candidates)}")

    if not candidates:
        return []

    # -----------------------------------
    # Stage 2: Cross-Encoder Reranking
    # -----------------------------------
    pairs = [
        (query, doc.page_content)
        for doc in candidates
    ]

    scores = _cross_encoder.predict(pairs)

    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: x[1],
        reverse=True,
    )

    # -----------------------------------
    # Threshold Filtering
    # -----------------------------------
    filtered_docs = []

    for doc, score in ranked:

        if score < min_score:
            continue

        filtered_docs.append({
            "content": doc.page_content,
            "metadata": doc.metadata,
            "score": float(score),
        })

    print(f"✅ Final docs after filtering: {len(filtered_docs)}")

    return filtered_docs[:top_n]