"""
============================================================
STEP 3 — RETRIEVAL CHAIN & ANSWER GENERATION  (LangChain only)
============================================================
LangChain modules used:
  • ChatOpenAI                    → LLM for generating answers
  • ChatPromptTemplate            → structures system + context + question
  • create_stuff_documents_chain  → stuffs retrieved chunks into the prompt
  • create_retrieval_chain        → ties retriever + answer chain together

Full flow:
  User Question
      │
      │  vector_store.as_retriever()   ← similarity search
      ▼
  Top-K Relevant Chunks  (list[Document])
      │
      │  create_stuff_documents_chain  ← inserts chunks into prompt
      ▼
  ┌───────────────────────────────────────┐
  │ System: "Answer only from context…"  │
  │ Context: {chunk1} {chunk2} ...       │
  │ Question: {user input}               │
  └───────────────────────────────────────┘
      │
      │  ChatOpenAI (gpt-4o-mini)
      ▼
  Grounded Answer  ✅
============================================================
"""

import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.output_parsers import StrOutputParser  # Parse LLM output
from langchain_core.runnables import RunnablePassthrough  # Pass data through pipeline

load_dotenv()

CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")


# ===========================================================
# STEP 3A — LLM
# ===========================================================
def get_llm() -> ChatOpenAI:
    """
    ChatOpenAI wraps gpt-4o-mini (or any OpenAI chat model).
    temperature=0  → deterministic, factual answers (best for RAG).
    """
    return ChatOpenAI(
        model=CHAT_MODEL,
        temperature=0,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )


# ===========================================================
# STEP 3B — PROMPT TEMPLATE
# ===========================================================
def get_prompt() -> ChatPromptTemplate:
    """
    ChatPromptTemplate defines the exact messages sent to the LLM.

    {context}  → filled automatically by create_stuff_documents_chain
                 with the retrieved Document chunks.
    {input}    → filled with the user's question.

    Rules baked into the system message:
      1. Answer ONLY from the provided context.
      2. Cite page numbers.
      3. Say "I don't know" if the context doesn't contain the answer.
    """
    return ChatPromptTemplate.from_messages([
        ("system",
         "You are a precise document assistant. "
         "Answer the user's question using ONLY the context excerpts below. "
         "Always mention the page number when citing information. "
         "If the answer is not in the context, respond with: "
         "'I don't have enough information in the provided document to answer this.'\n\n"
         "CONTEXT:\n{context}"),
        ("human", "{input}"),
    ])


# ===========================================================
# STEP 3C — BUILD RAG CHAIN
# ===========================================================
def build_rag_chain(vector_store, k: int = 5):
    """
    Assembles the full retrieval + generation chain.

    create_stuff_documents_chain:
      Takes the LLM + prompt, and "stuffs" all retrieved
      Document chunks into the {context} placeholder.

    create_retrieval_chain:
      Wraps the retriever (similarity search) and the
      answer chain into one callable pipeline.

    Returns a chain you call like:
      chain.invoke({"input": "your question"})
    """
    llm       = get_llm()
    prompt    = get_prompt()
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},        # retrieve top-k chunks
    )

    # 1. Chain: retrieved docs + prompt → LLM
    answer_chain = create_stuff_documents_chain(llm, prompt)

    # 2. Chain: question → retriever → answer_chain
    rag_chain = create_retrieval_chain(retriever, answer_chain)

    print(f"✅ [RAG Chain] Ready  (model={CHAT_MODEL}, top_k={k})")
    return rag_chain


# ===========================================================
# STEP 3D — ASK A QUESTION
# ===========================================================
def ask(chain, question: str) -> dict:
    """
    Runs the RAG chain for a single question.

    Returns:
      {
        "input"    : original question,
        "answer"   : LLM-generated answer,
        "context"  : list[Document] — the chunks used as context
      }
    """
    print(f"\n{'='*60}")
    print(f"❓  {question}")
    print(f"{'='*60}")

    result = chain.invoke({"input": question})

    print(f"\n💬 ANSWER:\n{'-'*60}")
    print(result["answer"])

    print(f"\n📄 SOURCE CHUNKS USED:")
    for i, doc in enumerate(result["context"], 1):
        print(f"  [{i}] Page {doc.metadata.get('page', '?')} | "
              f"{doc.metadata.get('source', '?')} | "
              f"{len(doc.page_content)} chars")

    return result


# ===========================================================
# DEMO
# ===========================================================
if __name__ == "__main__":
    import sys
    from step2_embed_and_store import load_vector_store

    # Load the already-ingested vector store
    vector_store = load_vector_store()
    chain        = build_rag_chain(vector_store, k=5)

    questions = [
        "What is this document about?",
        "Summarise the key points.",
        "What does the document say about machine learning?",
    ]

    for q in questions:
        ask(chain, q)
        print()
