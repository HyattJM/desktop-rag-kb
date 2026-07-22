"""
ingest.py — Local Knowledge Base Ingestion Script

Recursively walks the workspace directory, reads supported text files,
chunks their content, generates embeddings using a local sentence-transformers
model, and upserts the chunks into a persistent ChromaDB collection.

Usage:
    python ingest.py
"""

import os
import sys
import hashlib
import chromadb
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# The workspace to index — the directory this script lives in.
WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))

# Persistent ChromaDB storage location (inside the workspace).
CHROMA_DB_DIR = os.path.join(WORKSPACE_DIR, "chroma_db")

# Collection name inside ChromaDB.
COLLECTION_NAME = "workspace_kb"

# Embedding model (runs locally, no API calls).
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# File extensions to index.
ALLOWED_EXTENSIONS = {".txt", ".md", ".py", ".csv", ".json"}

# Directories to always skip.
EXCLUDED_DIRS = {
    "chroma_db",
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
    ".git",
    ".hg",
    ".svn",
    "dist",
    "build",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
}

# Chunking parameters (in characters).
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def should_skip_dir(dirname: str) -> bool:
    """Return True if the directory name should be excluded."""
    return dirname.lower() in EXCLUDED_DIRS or dirname.startswith(".")


def collect_files(root_dir: str) -> list[str]:
    """Recursively collect all indexable file paths under *root_dir*."""
    collected = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        # Prune excluded directories in-place so os.walk won't descend.
        dirnames[:] = [d for d in dirnames if not should_skip_dir(d)]

        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext in ALLOWED_EXTENSIONS:
                collected.append(os.path.join(dirpath, fname))
    return collected


def read_file(path: str) -> str | None:
    """Read a file as UTF-8 text, returning None on failure."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except (OSError, PermissionError) as exc:
        print(f"  ⚠  Skipped (read error): {path} — {exc}")
        return None


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split *text* into overlapping chunks of roughly *size* characters."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def stable_id(filepath: str, chunk_index: int) -> str:
    """Generate a deterministic document ID from file path + chunk index."""
    raw = f"{filepath}::chunk_{chunk_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  Local Knowledge Base — Ingestion")
    print("=" * 60)
    print(f"  Workspace : {WORKSPACE_DIR}")
    print(f"  ChromaDB  : {CHROMA_DB_DIR}")
    print(f"  Model     : {EMBEDDING_MODEL}")
    print()

    # 1. Collect files --------------------------------------------------
    files = collect_files(WORKSPACE_DIR)
    if not files:
        print("No indexable files found. Add .txt, .md, .py, .csv, or .json files")
        print("to your workspace and run this script again.")
        sys.exit(0)

    print(f"Found {len(files)} file(s) to index.\n")

    # 2. Load embedding model ------------------------------------------
    print("Loading embedding model (first run downloads ~90 MB)...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print("Model loaded.\n")

    # 3. Initialize ChromaDB -------------------------------------------
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    # Delete and recreate the collection for a clean re-index.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # 4. Process files -------------------------------------------------
    total_chunks = 0
    for filepath in files:
        rel = os.path.relpath(filepath, WORKSPACE_DIR)
        content = read_file(filepath)
        if content is None or not content.strip():
            continue

        chunks = chunk_text(content)
        if not chunks:
            continue

        ids = [stable_id(filepath, i) for i in range(len(chunks))]
        metadatas = [
            {"source": rel, "chunk_index": i, "total_chunks": len(chunks)}
            for i in range(len(chunks))
        ]

        # Embed all chunks for this file in one batch.
        embeddings = model.encode(chunks, show_progress_bar=False).tolist()

        collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        total_chunks += len(chunks)
        print(f"  OK {rel}  ({len(chunks)} chunk{'s' if len(chunks) != 1 else ''})")

    print()
    print(f"Ingestion complete - {total_chunks} chunk(s) from {len(files)} file(s).")
    print(f"ChromaDB persisted to: {CHROMA_DB_DIR}")


if __name__ == "__main__":
    main()
