"""
============================================================
STEP 1 — PDF LOADING & SPLITTING  (LangChain only)
============================================================
LangChain modules used:
  • PyPDFLoader                  → loads PDF, returns LangChain Documents
  • RecursiveCharacterTextSplitter → splits Documents into chunks

LangChain Document object:
  Document(
      page_content = "...text...",
      metadata     = { "source": "file.pdf", "page": 0 }
  )
============================================================
"""

import json
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ===========================================================
# STEP 1A — LOAD PDF
# ===========================================================
def load_pdf(pdf_path: str) -> list:
    """
    PyPDFLoader reads the PDF and returns one LangChain Document per page.
    Each Document carries:
      .page_content  → raw text of the page
      .metadata      → { "source": "path/to/file.pdf", "page": 0 }
    """
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    print(f"✅ [Loader]   '{pdf_path}' → {len(documents)} pages loaded")
    return documents


# ===========================================================
# STEP 1B — SPLIT INTO CHUNKS
# ===========================================================
def split_documents(documents: list, chunk_size: int = 1000, chunk_overlap: int = 200) -> list:
    """
    RecursiveCharacterTextSplitter splits each Document's page_content.

    Separator priority (tried in order):
      "\n\n"  → paragraph break   (most natural)
      "\n"    → line break
      ". "    → sentence end
      " "     → word boundary
      ""      → character         (last resort)

    chunk_overlap ensures sentences are not cut at chunk boundaries —
    the last `chunk_overlap` characters of chunk N are repeated at the
    start of chunk N+1.

    Returns a list of Document objects (same type, smaller page_content).
    Metadata from the original page is preserved automatically.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    print(f"✅ [Splitter] {len(documents)} pages → {len(chunks)} chunks "
          f"(size={chunk_size}, overlap={chunk_overlap})")
    return chunks


# ===========================================================
# DEMO
# ===========================================================
if __name__ == "__main__":
    import sys

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "sample.pdf"

    # ── Load ──────────────────────────────────────────────
    documents = load_pdf(pdf_path)

    # ── Split ─────────────────────────────────────────────
    chunks = split_documents(documents, chunk_size=1000, chunk_overlap=200)

    # ── Preview first 3 chunks ────────────────────────────
    print("\n" + "=" * 60)
    print("SAMPLE CHUNKS")
    print("=" * 60)
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n[Chunk {i} | Page {chunk.metadata.get('page', '?')} | "
              f"{len(chunk.page_content)} chars]")
        print(chunk.page_content[:300])
        print(f"Metadata: {chunk.metadata}")
        print("-" * 60)

    print(f"\n📦 Total chunks ready for embedding: {len(chunks)}")
