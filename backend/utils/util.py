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