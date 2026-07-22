# Local Knowledge Base — Sample Notes

This is a sample file used to verify the RAG ingestion pipeline.

## Project Goals
- Build a fully local semantic search system over personal files.
- Use sentence-transformers for embedding generation (no API keys needed).
- Store vectors in ChromaDB for fast cosine-similarity retrieval.

## Architecture
The system consists of two scripts:
1. **ingest.py** — Crawls the workspace, chunks text files, and upserts
   embeddings into a persistent ChromaDB database.
2. **query.py** — Accepts a natural language query, embeds it with the same
   model, and retrieves the most relevant chunks from the database.

## Tech Stack
- Python 3.10+
- ChromaDB (persistent local vector store)
- sentence-transformers/all-MiniLM-L6-v2 (384-dimensional embeddings)

## Notes
- All processing happens locally. No data leaves the machine.
- The ChromaDB database is stored in ./chroma_db/ for portability.
- Re-running ingest.py rebuilds the index from scratch.
