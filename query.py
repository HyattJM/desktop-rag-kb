"""
query.py — Local Knowledge Base Query Script

Searches the ChromaDB collection for chunks that are semantically similar
to the user's query string, and prints the top results with source metadata.

Usage:
    python query.py "your search query here"
    python query.py --top 10 "your search query here"
"""

import argparse
import os
import sys
import chromadb
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration (must match ingest.py)
# ---------------------------------------------------------------------------

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_DIR = os.path.join(WORKSPACE_DIR, "chroma_db")
COLLECTION_NAME = "workspace_kb"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Semantic search over your local knowledge base."
    )
    parser.add_argument("query", help="The search query string.")
    parser.add_argument(
        "--top", "-n",
        type=int,
        default=5,
        help="Number of results to return (default: 5).",
    )
    args = parser.parse_args()

    # Verify the database exists.
    if not os.path.isdir(CHROMA_DB_DIR):
        print("Error: ChromaDB directory not found.")
        print(f"Expected: {CHROMA_DB_DIR}")
        print("Run  python ingest.py  first to build the knowledge base.")
        sys.exit(1)

    # Load model + database.
    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        print(f"Error: Collection '{COLLECTION_NAME}' not found in ChromaDB.")
        print("Run  python ingest.py  first.")
        sys.exit(1)

    doc_count = collection.count()
    if doc_count == 0:
        print("The knowledge base is empty. Add files and run ingest.py first.")
        sys.exit(0)

    # Embed the query and search.
    query_embedding = model.encode([args.query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(args.top, doc_count),
        include=["documents", "metadatas", "distances"],
    )

    # Display results.
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    print()
    print("=" * 60)
    print(f"  Query: \"{args.query}\"")
    print(f"  Results: {len(documents)} (from {doc_count} indexed chunks)")
    print("=" * 60)

    for rank, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances), 1):
        source = meta.get("source", "unknown")
        chunk_idx = meta.get("chunk_index", "?")
        total = meta.get("total_chunks", "?")

        # Cosine distance: 0 = identical, 2 = opposite.
        similarity_pct = max(0.0, (1.0 - dist)) * 100

        print(f"\n--- Result {rank}  (similarity: {similarity_pct:.1f}%) ---")
        print(f"Source : {source}  [chunk {chunk_idx}/{total}]")
        print(f"Content:")
        # Indent the content for readability.
        for line in doc.splitlines():
            print(f"  {line}")

    print()


if __name__ == "__main__":
    main()
