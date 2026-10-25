from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.tools import tool
from langchain.agent import create_agent
from langchain.messages import HumanMessage
import os
import chromadb
from dotenv import load_dotenv


load_dotenv()

# ===========================================================
#  LOAD PDF
# ===========================================================
file_name = 'myfile.pdf'

@tool
def load_doc(pdf_path: str) -> list[Document] : # return type list if wea re returning the whole pdf instead of going through pages and use Document()
    """ PyPDFLoader reads the PDF and returns one LangChain Document per page. """
    #load Documents
    pdf_loader =  PyPDFLoader(pdf_path)
    pdf = pdf_loader.load()
    
    documents = []
    for i, page in enumerate(pdf.pages):
        text = (page.extract_text() or "").strip()
        if text:
            docs = Document(
                page_content = text,
                metadata = {
                    "page_number": i + 1,
                    "source": pdf
                }
                            
            )
        
        documents.add(docs)       
    
    
    # print(f"✅ [Loader]   '{pdf_path}' → {len(documents)} pages loaded")
    # return pdf
    
    print(f"✅ Loaded {len(documents)} pages from '{pdf_path}'")
    return documents



# ===========================================================
#  — SPLIT INTO CHUNKS
# ===========================================================    
@tool
def split_doc(documents : list, chunk_size : int =500, chunk_overlap : int =50 ) -> list:
    """ Separator priority (tried in order):
      "\n\n"  → paragraph break   (most natural)
      "\n"    → line break
      ". "    → sentence end
      " "     → word boundary
      ""      → character         (last resort)

    chunk_overlap ensures sentences are not cut at chunk boundaries —
    the last `chunk_overlap` characters of chunk N are repeated at the
    start of chunk N+1.

    Returns a list of Document objects (same type, smaller page_content).
    Metadata from the original page is preserved automatically.  """
    #Split / Chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size= chunk_size, chunk_overlap=chunk_overlap,separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""])
    chunks_pdf = splitter.split_documents(documents)
    
    print(f"✅ [Splitter] {len(documents)} pages → {len(chunks)} chunks "
          f"(size={chunk_size}, overlap={chunk_overlap})")
    
    return chunks_pdf




# ── Config ─────────────────────────────────────────────────
EMBED_MODEL  = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHROMA_DIR   = "./database/chroma_db"         # folder where ChromaDB persists data
COLLECTION   = "pdf_rag_store"                 # logical name for this collection
##─────────────────────────────────────────────────



# ===========================================================
# BUILD EMBEDDING MODEL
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
#  EMBED CHUNKS & PERSIST TO CHROMADB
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
    
    # Create a persistent client FIRST  
    chroma_client = chromadb.PersistentClient(path=persist_dir)
    
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=chroma_client,
        collection_name=COLLECTION,
    )

    print(f"✅ [VectorStore] Stored {len(chunks)} vectors → '{persist_dir}/'")
    return vector_store


# ===========================================================
# LOAD EXISTING STORE (no re-embedding needed)
# ===========================================================
def load_vector_store(persist_dir: str = CHROMA_DIR) -> Chroma:
    """
    Loads an already-persisted ChromaDB store from disk.
    Use this on subsequent runs — avoids paying for re-embedding.
    """
    embeddings = get_embeddings()
    
    # Create a persistent client FIRST  
    chroma_client = chromadb.PersistentClient(path=persist_dir)
    vector_store = Chroma(
        persist_directory=chroma_client,
        embedding_function=embeddings,
        collection_name=COLLECTION,
    )

    count = vector_store._collection.count()
    print(f"📂 [VectorStore] Loaded '{persist_dir}/' → {count} vectors")
    return vector_store


    

@tool
def search_value(que : str) -> list :
    """ This method helps to find the best matching answer from the vector database """
    pdf = load_doc() 
    
    chunks_pdf = split_doc(pdf)


    exist_vector_store = load_vector_store(CHROMA_DIR)
    if load_vector_store(CHROMA_DIR) :
       vector_store = load_vector_store(CHROMA_DIR)
    else :
       vector_store = create_vector_store(chunks_pdf )
       

    # #Retrival :
    retriever = vector_store.as_retriever(search_type = 'mmr',search_kwargs={ "k": 3, 'lambda_mult' : 0.7 })
    
    #Generation   
    results = retriever.invoke(que)
    
    
    # results    = vector_store.similarity_search_with_score(que, k=3)
    
    return results


#create rag agent 
rag_agent = create_agent(
     model="gpt-5-nano",
    tools=[search_value, split_doc, load_doc],
    system_prompt="You are a helpful assistant to search the answer from vector database."
)

que =  "How many days of vacation does an employee get in their first year as per HR Policy ?"

response = rag_agent.invoke(
    { "message" : que}
)
