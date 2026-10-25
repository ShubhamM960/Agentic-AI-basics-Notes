"""
============================================================
PRODUCTION RAG APP  — Complete Pipeline (LangChain only)
============================================================
Usage:
  # 1. Ingest a PDF (run once per document)
  python rag_app.py --ingest  path/to/document.pdf

  # 2. Ask a single question
  python rag_app.py --query  "What is this document about?"

  # 3. Interactive chat
  python rag_app.py --chat

Full architecture:
  ┌──────────────────────────────────────────────────────┐
  │  INGESTION  (run once)                               │
  │                                                      │
  │  PDF                                                 │
  │   │  PyPDFLoader                                     │
  │   ▼                                                  │
  │  list[Document]  ← page_content + metadata           │
  │   │  RecursiveCharacterTextSplitter                  │
  │   │  chunk_size=1000, chunk_overlap=200              │
  │   ▼                                                  │
  │  list[Document]  ← smaller chunks, same metadata     │
  │   │  OpenAIEmbeddings (text-embedding-3-small)       │
  │   ▼                                                  │
  │  Vectors  [[0.12, -0.45, ...], ...]  1536-dim each   │
  │   │  Chroma.from_documents()                         │
  │   ▼                                                  │
  │  ChromaDB  (./chroma_db/)  ← persisted to disk ✅    │
  └──────────────────────────────────────────────────────┘

  ┌──────────────────────────────────────────────────────┐
  │  QUERY  (every user question)                        │
  │                                                      │
  │  User Question                                       │
  │   │  OpenAIEmbeddings                                │
  │   ▼                                                  │
  │  Query Vector                                        │
  │   │  Chroma.as_retriever(k=5)                        │
  │   │  cosine similarity search                        │
  │   ▼                                                  │
  │  Top-5 Relevant Chunks  (list[Document])             │
  │   │  create_stuff_documents_chain                    │
  │   │  fills {context} in the prompt                   │
  │   ▼                                                  │
  │  ┌────────────────────────────────────┐              │
  │  │ system: "Answer only from context" │              │
  │  │ context: [chunk1][chunk2]...       │              │
  │  │ human:  "user question"            │              │
  │  └────────────────────────────────────┘              │
  │   │  ChatOpenAI (gpt-4o-mini)                        │
  │   ▼                                                  │
  │  Grounded Answer  ✅                                 │
  └──────────────────────────────────────────────────────┘
============================================================
"""

import os
import sys
import argparse
from dotenv import load_dotenv

# ── LangChain: Document Loading ────────────────────────────
from langchain_community.document_loaders import PyPDFLoader

# ── LangChain: Text Splitting ──────────────────────────────
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── LangChain: Embeddings ──────────────────────────────────
from langchain_openai import OpenAIEmbeddings

# ── LangChain: Vector Store ────────────────────────────────
from langchain_chroma import Chroma

# ── LangChain: LLM ─────────────────────────────────────────
from langchain_openai import ChatOpenAI

# ── LangChain: Prompt ──────────────────────────────────────
from langchain_core.prompts import ChatPromptTemplate

# ── LangChain: RAG Chain ───────────────────────────────────
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

load_dotenv()

# ── Config ─────────────────────────────────────────────────
EMBED_MODEL  = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL   = os.getenv("OPENAI_CHAT_MODEL",      "gpt-4o-mini")
CHROMA_DIR   = "chroma_db"
COLLECTION   = "pdf_rag_store"
CHUNK_SIZE   = 1000
CHUNK_OVERLAP = 200
TOP_K        = 5


# ╔══════════════════════════════════════════════════════════╗
# ║  STEP 1 — LOAD PDF                                      ║
# ╚══════════════════════════════════════════════════════════╝
def load_pdf(pdf_path: str) -> list:
    """
    PyPDFLoader  →  one LangChain Document per page.

    Document.page_content = raw page text
    Document.metadata     = { "source": "file.pdf", "page": 0 }
    """
    loader    = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"✅ [1/4] Loaded   {len(documents)} pages  ← '{pdf_path}'")
    return documents


# ╔══════════════════════════════════════════════════════════╗
# ║  STEP 2 — SPLIT INTO CHUNKS                             ║
# ╚══════════════════════════════════════════════════════════╝
def split_documents(documents: list) -> list:
    """
    RecursiveCharacterTextSplitter splits each Document.
    Separator priority (tried in order):
          "\n\n"  → paragraph break   (most natural)
          "\n"    → line break
          ". "    → sentence end
          " "     → word boundary
          ""      → character         (last resort)
    
    Metadata ( source, page ) is inherited by every child chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"✅ [2/4] Split    {len(documents)} pages → {len(chunks)} chunks "
          f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


# ╔══════════════════════════════════════════════════════════╗
# ║  STEP 3 — EMBED & STORE IN CHROMADB                     ║
# ╚══════════════════════════════════════════════════════════╝
def embed_and_store(chunks: list) -> Chroma:
    """
    OpenAIEmbeddings converts each chunk to a 1536-dim vector.
    Chroma.from_documents() persists (text + vector + metadata) to disk.
    """
    embeddings = OpenAIEmbeddings(
        model=EMBED_MODEL,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )
    print(f"⏳ [3/4] Embedding {len(chunks)} chunks with '{EMBED_MODEL}' ...")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION,
    )
    print(f"✅ [3/4] Stored   {len(chunks)} vectors → '{CHROMA_DIR}/'")
    return vector_store


def load_store() -> Chroma:
    """Load an existing ChromaDB store (no re-embedding)."""
    embeddings = OpenAIEmbeddings(
        model=EMBED_MODEL,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )
    store = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION,
    )
    count = store._collection.count()
    print(f"📂 [VectorStore] Loaded  {count} vectors ← '{CHROMA_DIR}/'")
    return store


# ╔══════════════════════════════════════════════════════════╗
# ║  STEP 4 — BUILD RAG CHAIN                               ║
# ╚══════════════════════════════════════════════════════════╝
def build_rag_chain(vector_store: Chroma):
    """
    Assembles:
      retriever            ← Chroma similarity search (top-k chunks)
      answer_chain         ← stuff chunks into prompt → LLM
      rag_chain            ← retriever + answer_chain combined

    Invoke with:
      result = rag_chain.invoke({"input": "your question"})
      result["answer"]   → the LLM's response
      result["context"]  → list[Document] chunks used
    """
    llm = ChatOpenAI(
        model=CHAT_MODEL,
        temperature=0,                          # deterministic / factual
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a precise document assistant. "
         "Answer the user's question using ONLY the context excerpts provided below. "
         "Always cite the page number when referencing information. "
         "If the answer is not present in the context, say: "
         "'I don't have enough information in the provided document to answer this.'\n\n"
         "CONTEXT:\n{context}"),
        ("human", "{input}"),
    ])

    retriever    = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )
    answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain    = create_retrieval_chain(retriever, answer_chain)

    print(f"✅ [4/4] RAG Chain ready  (model={CHAT_MODEL}, top_k={TOP_K})")
    return rag_chain


# ╔══════════════════════════════════════════════════════════╗
# ║  QUERY                                                  ║
# ╚══════════════════════════════════════════════════════════╝
def ask(rag_chain, question: str) -> str:
    """Run one question through the RAG chain and print the result."""
    print(f"\n{'='*60}")
    print(f"❓  {question}")
    print(f"{'='*60}")

    result = rag_chain.invoke({"input": question})
    answer = result["answer"]

    print(f"\n💬 ANSWER:\n{'-'*60}\n{answer}")

    print(f"\n📄 SOURCE CHUNKS ({len(result['context'])} used):")
    for i, doc in enumerate(result["context"], 1):
        page   = doc.metadata.get("page", "?")
        source = os.path.basename(doc.metadata.get("source", "?"))
        print(f"  [{i}] Page {page} | {source} | {len(doc.page_content)} chars")

    return answer


# ╔══════════════════════════════════════════════════════════╗
# ║  INGESTION PIPELINE (run once per PDF)                  ║
# ╚══════════════════════════════════════════════════════════╝
def ingest(pdf_path: str) -> Chroma:
    print(f"\n{'='*60}")
    print(f"  INGESTION PIPELINE")
    print(f"{'='*60}")
    documents    = load_pdf(pdf_path)
    chunks       = split_documents(documents)
    vector_store = embed_and_store(chunks)
    print(f"\n🎉 Ingestion complete! Ready to answer questions.\n")
    return vector_store


# ╔══════════════════════════════════════════════════════════╗
# ║  CLI                                                    ║
# ╚══════════════════════════════════════════════════════════╝
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Production RAG Pipeline")
    parser.add_argument("--ingest", metavar="PDF",      help="Ingest a PDF into ChromaDB")
    parser.add_argument("--query",  metavar="QUESTION", help="Ask a single question")
    parser.add_argument("--chat",   action="store_true",help="Interactive chat mode")
    args = parser.parse_args()

    if args.ingest:
        ingest(args.ingest)

    elif args.query:
        store     = load_store()
        rag_chain = build_rag_chain(store)
        ask(rag_chain, args.query)

    elif args.chat:
        if not os.path.exists(CHROMA_DIR):
            print("❌ No vector store found. Run --ingest first.")
            sys.exit(1)
        store     = load_store()
        rag_chain = build_rag_chain(store)
        print("\n" + "🔍 RAG Chat Ready ".center(60, "="))
        print("Ask anything about your PDF. Type 'quit' to exit.\n")
        while True:
            q = input("You: ").strip()
            if q.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break
            if q:
                ask(rag_chain, q)
                print()
    else:
        parser.print_help()
        print("\n📌 Quick Start:")
        print("  pip install -r requirements.txt")
        print("  python rag_app.py --ingest  my_document.pdf")
        print("  python rag_app.py --query   'What is this document about?'")
        print("  python rag_app.py --chat")
