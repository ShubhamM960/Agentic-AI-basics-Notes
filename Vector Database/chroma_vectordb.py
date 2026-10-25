#Chroma i have been using in all the RAG classess please folow

from langchain_community.vectorstores import Chroma
from langchain.tools import tool
from langchain.agent import create_agent
from langchain.messages import HumanMessage
import os
import chromadb

### CREATE VECTOR DB
chroma_client = chromadb.PersistentClient( path= './database/chroma_db')
    
vector_store = Chroma.from_documents(
        documents= chunks,
        embedding= OpenAIEmbeddings(model = "text-embedding-3-small"),
        persist_directory=chroma_client,
        collection_name='my collection name',
    )


#### IF VECTOR DB IS ALREADY PRESENT THEN HOW TO LOAD IT 
chroma_client = chromadb.PersistentClient(path='./database/chroma_db')
vector_store = Chroma(
        persist_directory=chroma_client,
        embedding_function=OpenAIEmbeddings(model = "text-embedding-3-small"),
        collection_name=COLLECTION,
    )