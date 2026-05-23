import os
from pathlib import Path

import yaml
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "Config" / "config.yaml"
ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(ENV_PATH)

with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
    config = yaml.safe_load(config_file)


def _resolve_value(value: str) -> str:
    if not isinstance(value, str):
        return value

    if value.startswith("${") and value.endswith("}") and ":" in value:
        env_name, default = value[2:-1].split(":", 1)
        return os.getenv(env_name, default)

    return value


LLM_MODEL = os.getenv("OLLAMA_MODEL", _resolve_value(config["models"]["llm_model"]))
EMBED_MODEL = os.getenv(
    "EMBED_MODEL",
    os.getenv("EMBEDDING_MODEL", _resolve_value(config["models"]["embedding_model"])),
)
BASE_URL = os.getenv("OLLAMA_BASE_URL", _resolve_value(config["ollama"]["base_url"]))


CHUNK_SIZE = config["text_splitting"]["chunk_size"]
CHUNK_OVERLAP = config["text_splitting"]["chunk_overlap"]

RETRIEVER_K = config["retrieval"]["retriever_k"]

CHROMA_PERSIST_DIR = config["paths"]["chroma_persist_dir"]
CHROMA_COLLECTION_NAME = config["paths"]["chroma_collection_name"]


EMBED_BATCH_SIZE = 32
DB_BATCH_SIZE = 64

DOCUMENT_DIR = Path("./documents")
TRACK_FILE = Path("processed_files.json")