import json
import hashlib
from pathlib import Path
from tqdm import tqdm
from langsmith import traceable
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from backend.constants.constant import *
from utils.util import *
import os


  
# INIT
EMBEDDINGS = OllamaEmbeddings(
    model=EMBED_MODEL,
    base_url=BASE_URL,
)

vectorstore = Chroma(
    persist_directory=CHROMA_PERSIST_DIR,
    collection_name=CHROMA_COLLECTION_NAME,
    embedding_function=EMBEDDINGS,
)


# LOAD PDFs
@traceable(name="Load PDFs")
def load_pdfs():
    processed = load_processed_map()
    documents = []

    for path in DOCUMENT_DIR.glob("*.pdf"):
        file_name = path.name
        mod_time = path.stat().st_mtime

        if file_name not in processed or processed[file_name] != mod_time:
            print(f"📄 Loading: {file_name}")
            docs = PyMuPDFLoader(str(path)).load()

            for d in docs:
                d.metadata["source"] = file_name

            documents.extend(docs)
            processed[file_name] = mod_time
        else:
            print(f"⏩ Skipping: {file_name}")

    save_processed_map(processed)
    return documents


# SPLIT
@traceable(name="Split Documents")
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)

# EMBED + STORE
@traceable(name="Embedding + Storage")
def embed_and_store(chunks):
    if not chunks:
        print("✅ Nothing to process")
        return

    print(f"🧠 Total chunks: {len(chunks)}")

    # =========================
    # REMOVE EMPTY CHUNKS
    # =========================
    texts = []
    metadatas = []
    filtered_chunks = []

    for chunk in chunks:

        text = chunk.page_content.strip()

        # Skip empty chunks
        if not text:
            continue

        texts.append(text)
        metadatas.append(chunk.metadata)
        filtered_chunks.append(chunk)

    chunks = filtered_chunks

    # =========================
    # GENERATE UNIQUE IDS
    # =========================
    ids = []

    for idx, chunk in enumerate(chunks):

        text = chunk.page_content.strip()

        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", 0)

        unique_content = f"{source}_{page}_{idx}_{text}"

        chunk_id = hashlib.md5(
            unique_content.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    # =========================
    # CHECK EXISTING IDS
    # =========================
    try:
        existing_ids = set(vectorstore.get(include=[])["ids"])
    except:
        existing_ids = set()

    new_data = [
        (t, m, i)
        for t, m, i in zip(texts, metadatas, ids)
        if i not in existing_ids
    ]

    if not new_data:
        print("✅ All embeddings already exist")
        return

    texts, metadatas, ids = zip(*new_data)

    texts = list(texts)
    metadatas = list(metadatas)
    ids = list(ids)

    print(f"⚡ New chunks to embed: {len(texts)}")

    # =========================
    # CREATE EMBEDDINGS
    # =========================
    all_embeddings = []

    pbar = tqdm(
        total=len(texts),
        desc="Embedding",
        unit="chunks"
    )

    for i in range(0, len(texts), EMBED_BATCH_SIZE):

        batch_texts = texts[i:i + EMBED_BATCH_SIZE]

        embeddings = EMBEDDINGS.embed_documents(batch_texts)

        all_embeddings.extend(embeddings)

        pbar.update(len(batch_texts))

    pbar.close()

    # =========================
    # STORE IN CHROMA
    # =========================
    print("💾 Storing embeddings...")

    for i in tqdm(
        range(0, len(texts), DB_BATCH_SIZE),
        desc="Storing"
    ):

        vectorstore._collection.upsert(
            documents=texts[i:i + DB_BATCH_SIZE],
            embeddings=all_embeddings[i:i + DB_BATCH_SIZE],
            metadatas=metadatas[i:i + DB_BATCH_SIZE],
            ids=ids[i:i + DB_BATCH_SIZE],
        )

    print(f"✅ Stored {len(texts)} embeddings")

# MAIN
@traceable(name="Full Ingestion Pipeline")
def ingest():
    print("=" * 50)
    print("🚀 RAG INGESTION PIPELINE")
    print("=" * 50)

    documents = load_pdfs()

    if not documents:
        print("✅ No new files")
        return

    chunks = split_documents(documents)
    print(f"✂️ Created {len(chunks)} chunks")

    embed_and_store(chunks)

    print("\n🎉 Ingestion complete!")


if __name__ == "__main__":
    ingest()