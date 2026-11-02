"""
============================================================
STEP 2 — EMBEDDINGS & VECTOR STORE  (LangChain only)
============================================================
LangChain modules used:
  • OpenAIEmbeddings  → converts text chunks into vectors
  • Chroma            → persists vectors to disk (local vector DB)

What happens here:
  chunks (list[Document])
      │
      │  OpenAIEmbeddings.embed_documents()
      ▼
  vectors  [[0.12, -0.45, ...], ...]   ← 1536 floats per chunk
      │
      │  Chroma.from_documents()
      ▼
  ChromaDB  (saved to ./chroma_db/)    ← survives restarts
============================================================
"""

import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import chromadb
load_dotenv()

# ── Config ─────────────────────────────────────────────────
EMBED_MODEL  = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHROMA_DIR   = "chroma_db"          # folder where ChromaDB persists data
COLLECTION   = "pdf_rag_store"      # logical name for this collection


# ===========================================================
# STEP 2A — BUILD EMBEDDING MODEL
# ===========================================================
def get_embeddings() -> OpenAIEmbeddings:
    """
    OpenAIEmbeddings wraps the OpenAI /embeddings endpoint.
    It is passed directly to ChromaDB — LangChain calls it
    automatically whenever text needs to be vectorised.
    """
    return OpenAIEmbeddings(
        model=EMBED_MODEL,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )


# ===========================================================
# STEP 2B — EMBED CHUNKS & PERSIST TO CHROMADB
# ===========================================================
def create_vector_store(chunks: list, persist_dir: str = CHROMA_DIR) -> Chroma:
    """
    Chroma.from_documents():
      1. Calls OpenAIEmbeddings on every chunk's page_content.
      2. Stores (text, vector, metadata) in a local ChromaDB folder.
      3. Returns a Chroma object you can query immediately.

    The store survives restarts — call load_vector_store() next time
    instead of re-embedding everything.
    """
    embeddings = get_embeddings()

    print(f"\n📦 [VectorStore] Embedding {len(chunks)} chunks → ChromaDB ...")
    chroma_client = chromadb.PersistentClient(path=persist_dir)
    
    #check if the collection exists
    vector_store = load_vector_store(persist_dir=persist_dir)

    #if the collection does not exist, create it
    if not vector_store.collection.exists():
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=chroma_client,
            collection_name=COLLECTION,
        )

    print(f"✅ [VectorStore] Stored {len(chunks)} vectors → '{persist_dir}/'")
    return vector_store


# ===========================================================
# STEP 2C — LOAD EXISTING STORE (no re-embedding needed)
# ===========================================================
def load_vector_store(persist_dir: str = CHROMA_DIR) -> Chroma:
    """
    Loads an already-persisted ChromaDB store from disk.
    Use this on subsequent runs — avoids paying for re-embedding.
    """
    embeddings = get_embeddings()

    vector_store = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
        collection_name=COLLECTION,
    )

    count = vector_store._collection.count()
    print(f"📂 [VectorStore] Loaded '{persist_dir}/' → {count} vectors")
    return vector_store


# ===========================================================
# DEMO
# ===========================================================
if __name__ == "__main__":
    import sys
    from step1_load_and_split import load_pdf, split_documents

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "sample.pdf"

    # ── Load & Split ──────────────────────────────────────
    documents = load_pdf(pdf_path)
    chunks    = split_documents(documents)

    # ── Embed & Store ─────────────────────────────────────
    vector_store = create_vector_store(chunks)

    # ── Quick similarity test ─────────────────────────────
    test_query = "What is this document about?"
    results    = vector_store.similarity_search_with_score(test_query, k=3)

    print(f"\n🔍 Test query: '{test_query}'")
    print("=" * 60)
    for doc, score in results:
        print(f"\nScore : {score:.4f}")
        print(f"Page  : {doc.metadata.get('page', '?')}")
        print(f"Source: {doc.metadata.get('source', '?')}")
        print(f"Text  : {doc.page_content[:200]}...")
        print("-" * 60)
