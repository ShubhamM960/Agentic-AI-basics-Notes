######## INDEXING ###############
# Indexing is not that require as Vector database like Pinecone / Chroma handles it . 

# this indexing techniques stays in memory only 


# Key Takeaways:
# ──────────────
# 1. Vector Index: Best for semantic/meaning-based queries
# 2. Keyword Index: Best for exact term matching (IDs, error codes)
# 3. Tree Index: Good for large hierarchical documents
# 4. Summary Index: Good for high-level queries on small datasets
# 5. Hybrid: Combine vector + keyword for best coverage
# 6. Always persist indexes to save rebuild time and API costs


#Frameworrk : Llamaindex

import json
from llama_index.core import (
    VectorStoreIndex, SummaryIndex, TreeIndex, KeywordTableIndex,
    Document, Settings, StorageContext, load_index_from_storage
)
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter

with open('../../data/synthetic_tickets.json', 'r', encoding='utf-8') as f:
    tickets = json.load(f)


documents = [
    Document(
        text=f"Title: {t['title']}\nDescription: {t['description']}\nResolution: {t['resolution']}",
        metadata={
            'ticket_id': t['ticket_id'],
            'category': t['category'],
            'priority': t['priority']
        }
    )
    for t in tickets
]
query = 'User not able to log in'

vector_index = VectorStoreIndex.from_documents(documents)
query_engine = vector_index.as_query_engine(similarity_top_k=3)
response = query_engine.query(query)


keyword_index = KeywordTableIndex.from_documents(documents)
keyword_engine = keyword_index.as_query_engine(similarity_top_k = 3)
response = keyword_engine.query(query)


summary_index = SummaryIndex.from_documents(documents)
summary_engine = summary_index.as_query_engine(similarity_top_k = 3)
response = summary_engine.query(query)



######  Storage   ###########
# A vector storage is already present and want to query from that 
storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
loaded_index = load_index_from_storage(storage_context)
response = loaded_index.as_query_engine().query(query)

### with filter # With category filter ##########
categories = ["Authentication", "Database", "Performance"]

for category in categories:
    filters = MetadataFilters(filters=[
        ExactMatchFilter(key="category", value=category)
    ])
    filtered_engine = vector_index.as_query_engine(similarity_top_k=3, filters=filters)
    

########+++++++++++++++++++################
# Get retrievers
vector_index = VectorStoreIndex.from_documents(documents)
vector_retriever = vector_index.as_retriever(similarity_top_k=5)
vector_nodes = vector_retriever.retrieve(query)

keyword_index = KeywordTableIndex.from_documents(documents)
keyword_retriever = keyword_index.as_retriever()
keyword_retriever = keyword_index.as_retriever()

