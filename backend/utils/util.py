import json 
import hashlib
from pathlib import Path
import os

TRACK_FILE = Path("processed_files.json")
DOCUMENT_DIR = Path("./data")

def generate_id(text):
    return hashlib.md5(text.encode()).hexdigest()


def load_processed_map():
    if TRACK_FILE.exists():
        return json.loads(TRACK_FILE.read_text())
    return {}


def save_processed_map(processed):
    TRACK_FILE.write_text(json.dumps(processed, indent=2))

def build_context(docs: list) -> str:

    if not docs:
        return ""

    contexts = []

    for idx, doc in enumerate(docs, 1):

        content = doc["content"]

        contexts.append(
            f"[Document {idx}]\n{content}"
        )

    return "\n\n".join(contexts)

def format_sources(docs: list) -> str:

    if not docs:
        return "No sources found."

    citations = set()

    for doc in docs:

        metadata = doc["metadata"]

        source = metadata.get("source", "Unknown")
        page = metadata.get("page", "N/A")

        citations.add(
            f"- {source} (Page {page})"
        )

    return "\n".join(citations)