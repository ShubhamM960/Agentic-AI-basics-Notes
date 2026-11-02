#### e.g.-1 ######
import pinecone
from pinecone import Pinecone, ServerlessSpec
import os
from dotnev import load_dotnev, find_dotnev

load_dotnev(find_dotnev(), override = True)
pc= Pinecone(api_key = os.environ.get('PINECONE_API_KEY') , environment = os.environ.get('PINECONE_ENV'))

print(pc.indexes())

#create indexes
pc.create_index (
            name = 'new_index_name',
            dimension = 200, # any number 0 to 1536
            metric = "cosine",
            specs = ServerlessSpec(cloud = 'aws', region = 'us-east-1')
        )


indexname = 'new_index_name'
#Upsert data into vector database
index_1 = pc.index(name = indexname)
index_1.upsert(
            [
               ("Dog", [4.0, 0, 1.0]),
               ("Cat", [3.0, 0.2, 0.8]),
                ("Elephant", [8.0, 3.0, 5.0]),
                ("Chicken", [2.0, 0.1, 0.3])           
            ]
                )

# CREATE ANOTHER INDEX
indxname = 'index_name_model'

pc.create_index_for_model (
            name = indxname,
            dimension = 1536,
            metric = "cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            embed = {
                "model" : "llama-text-embed-v2",
                "field_map" :{ "text" : "chunk_test"}
            } 
        )
#Upsert data into vector database
index_2 = pc.index(name = indxname)
index_2.upsert( 'example-namespace', [
                                    { "_id" : "rec001", "chunk_test" : "Renewable energy with solar, wind, power.", "catagory" : "energy" },
                                    { "_id" : "rec002", "chunk_test" : "Aeroplanes fly due to principle of lift aerodynamics.", "catagory" : "physics" } ,
                                    { "_id" : "rec003", "chunk_test" : "Vincent van Gogh painted Starry nights.", "catagory" : "art" }           
                                ]
                
            )

stats = index_2.describe_index_stats()
print(stats)

question = 'Aeroplanes flying techniques'
response = index_2.search(
    namespace = 'example-namespace',
    query = {
        "top_k" : 3,
        "input" : {
            "text" : question
        }
        }
)
#############################################################################
############################# e.g. -2 : #####################################

###Store in Pinecone DB #####
#---------------------------------
import os
import truststore
truststore.inject_into_ssl()

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# 1) Connect and create the index (only the first time)
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index_name = "langgraph-demo"

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=1536,            # must match the embedding model (text-embedding-3-small = 1536)
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

index = pc.Index(index_name)

# 2) Embedding model + vector store
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# 3) Your data (could also come from PDFs, web pages, etc.)
docs = [
    Document(page_content="Cats sleep 12-16 hours a day.", metadata={"topic": "cats"}),
    Document(page_content="Dogs were domesticated over 15,000 years ago.", metadata={"topic": "dogs"}),
    Document(page_content="LangGraph lets you build stateful multi-step LLM apps.", metadata={"topic": "langgraph"}),
]

# Split long text into chunks (good practice for big documents)
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# 4) Embed and store (upsert)
doc_ids = [f"doc-{i+1}" for i in range(len(chunks))]   # fixed IDs mean re-running won't create duplicates
vector_store = PineconeVectorStore(index=index, embedding=embeddings)
vector_store.add_documents(documents=chunks, ids=doc_ids)
#vector_store = PineconeVectorStore.from_documents(index=index, embedding=embeddings, documents=chunks, ids=doc_ids)
print("Stored", len(chunks), "chunks")


##5)SEARCH 
query = "How long do cats sleep?"

# Basic similarity search
results = vector_store.similarity_search(query, k=2)
for doc in results:
    print(doc.page_content, doc.metadata)

# With relevance scores
for doc, score in vector_store.similarity_search_with_score(query, k=2):
    print(f"{score:.3f}", doc.page_content)

# With a metadata filter
results = vector_store.similarity_search(query, k=2, filter={"topic": "cats"})

# As a retriever (for chains or graphs)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})
docs = retriever.invoke(query)