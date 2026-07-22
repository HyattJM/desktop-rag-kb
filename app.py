import os
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration (matches ingest.py)
# ---------------------------------------------------------------------------

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_DIR = os.path.join(WORKSPACE_DIR, "chroma_db")
COLLECTION_NAME = "workspace_kb"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

st.set_page_config(page_title="Local RAG Interface", page_icon="🧠", layout="centered")

# ---------------------------------------------------------------------------
# Caching & Initialization
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    """Load the sentence transformer model only once."""
    return SentenceTransformer(EMBEDDING_MODEL)

@st.cache_resource
def load_db():
    """Connect to the local ChromaDB only once."""
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    try:
        collection = client.get_collection(COLLECTION_NAME)
        return collection
    except Exception:
        return None

# ---------------------------------------------------------------------------
# UI layout
# ---------------------------------------------------------------------------

st.title("🧠 Desktop Knowledge Base")
st.markdown("Search your local workspace using semantic RAG capabilities.")

# Load resources
with st.spinner("Loading models and database..."):
    model = load_model()
    collection = load_db()

if collection is None:
    st.error(f"Error: Could not connect to ChromaDB at `{CHROMA_DB_DIR}`. Did you run `ingest.py`?")
    st.stop()

doc_count = collection.count()
st.caption(f"Knowledge Base Status: Connected ({doc_count} chunks indexed)")

# Search interface
query = st.text_input("Enter your search query:")
num_results = st.slider("Number of results to retrieve", min_value=1, max_value=10, value=5)

if st.button("Search", type="primary") and query:
    if doc_count == 0:
        st.warning("The database is empty. Please run ingestion first.")
    else:
        with st.spinner("Searching..."):
            query_embedding = model.encode([query]).tolist()
            results = collection.query(
                query_embeddings=query_embedding,
                n_results=min(num_results, doc_count),
                include=["documents", "metadatas", "distances"],
            )

            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]

            st.success(f"Found {len(documents)} results")

            for rank, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances), 1):
                source = meta.get("source", "unknown")
                chunk_idx = meta.get("chunk_index", "?")
                total = meta.get("total_chunks", "?")
                similarity_pct = max(0.0, (1.0 - dist)) * 100

                with st.expander(f"Result {rank} - {source} (Match: {similarity_pct:.1f}%)", expanded=(rank==1)):
                    st.caption(f"Chunk {chunk_idx}/{total} from file: `{source}`")
                    st.code(doc, language="text")
