####### Chunking and Vector Store ##################

# Chunking type : (IK , RAG class -1 Docs)
#     1) Fixed Size Chunking 
#     2) Semantic Chunking 
#     3) Recursive Chunking
#     4) Document Structured based Chunking
#     5) LLM Based Chunking 

#########
#for Production ready format refer : rag_agents files, 
#############

###########
#'''This file contains the basics of chunks how it is being done and different ways available    '''
##########


# filter 
#===========
#vectorstore.similarity_search(que, k=3, filter=combined_filter)   :
    #to use filter during search we must need to define the "metadata" for each chunks of the document 
#     METADATA FILTERING is powerful
#    → Filter by category, priority, date, etc.
#    → Faster than post-retrieval filtering


###============================================================================######
### e.g.: 1 : Chunking &Vector Store, RETRIVE, Generation
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters.character import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

#load Documents
pdf_loader =  PyPDFLoader('myfile.pdf')
pdf = pdf_loader.load()

text_loader = TextLoader("my_file.txt")
docs = text_loader.load()

# with open('../../data/synthetic_tickets.json', 'r', encoding='utf-8') as f:
#     tickets = json.load(f)


# documents = []
# for ticket in tickets:
#     # Combine all ticket fields into a single text block
#     # TIP: Include all relevant context that helps understand the document
#     full_text = f"""
# Ticket ID: {ticket['ticket_id']}
# Title: {ticket['title']}
# Category: {ticket['category']}
# Priority: {ticket['priority']}
# Description: {ticket['description']}
# Resolution: {ticket['resolution']}
#     """.strip()
    
#     # Create Document object with metadata
#     doc = Document(
#         page_content=full_text,  # The actual text content
#         metadata={
#             'ticket_id': ticket['ticket_id'],   # For identifying results
#             'category': ticket['category'],      # For category filtering
#             'priority': ticket['priority']       # For priority filtering
#         }
#     )
#     documents.append(doc)


#Split / Chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", ". ", " ", ""])
chunks_pdf = splitter.split_documents(pdf)

splitter_1 = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks_text = splitter_1.split_documents(docs)

                #   print(len(chunks_text))    #print(chunks_text)
                #    print(chunks_text[0].page_content)           #print( len( chunks_text[0].page_content) )

#Convert chunks into Embeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
                 #vector_pdf = embeddings.embed_documents( [ ctx.page_content for ctx in chunks_text] ) 

#SemanticChubker to split                 
semantic_splitter = SemanticChunker(
    embeddings=embeddings,
    # How to detect "topic change":
    # - "percentile": Split where similarity is in bottom X percentile
    # - "standard_deviation": Split where similarity is X std devs below mean
    # - "interquartile": Split where similarity is below Q1 - 1.5*IQR (outlier detection)
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1.0  # Split when similarity drops 1 std dev below mean
)

semantic_chunks = semantic_splitter.split_documents([demo_doc])


#Store the data into vectordatabase and create a new path for it
vectorstore = Chroma.from_documents(
    documents=chunks_text, #documents=chunks_pdf
    embedding=embeddings,
    collection_name="my_db",
    persist_directory="./chroma_db"
)
            #print(vectorstore.get())
            
#vector DB is already present want to use it  
######  OR  ######
#Store and then load the vector store / vectore DB
existing_vector_store = Chroma(
    collection_name="support_tickets",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

### RETRIVAL :
#==============
# MMR (diverse results)
#results = vectorstore.max_marginal_relevance_search(query, k=3)

#vectorstore.similarity_search(Question , k = , filter = )       # k = number of  documents retrived
#results = vectorstore.similarity_search_with_score(query, k=3)
que = 'How many number of AI model do we have'
categories = ["Authentication", "Database", "Performance", "Email"]
results = vectorstore.similarity_search(que, k=3, filter={"category": categories})

for ans in results:
    print(ans.page_content[:300])

##########
##Single filter 
filter_val={"category": "Authentication"}

filter_res = vectorstore.similarity_search(que, k=5, filter = filter_val)

# Combined filter: category AND priority
que = "system not working"
combined_filter = {"$and": [{"category": "Authentication"}, {"priority": "High"}]}
results = vectorstore.similarity_search(que, k=3, filter=combined_filter)    



###############
# as_retriver 
###############
#vectorstore.as_retriever(search_type = 'mmr', search_kwargs = {'k' : 3} )
#  .invoke(question)
retriever = vectorstore.as_retriever(search_type = 'mmr',search_kwargs={ "k": 3, 'lambda_mult' : 0.7 })
#Generation
que = 'which are the databases are faster for Data and AI'
results = retriever.invoke("What are the payment terms?")
for ans in results:
    print(ans.page_content[:300])




###############################++++++++++++++++++++++++++++++
  ##################  SemanticChunker ######################
##############################+++++++++++++++++++++++++++++++
from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.documents import Document

# Initialize OpenAI embeddings for semantic chunker
# IMPORTANT: This costs money! Each sentence needs an embedding API call
embeddings_model = OpenAIEmbeddings(
    model = 'text-embedding-3-small'
)

# Demo with a paragraph that has CLEAR topic shifts
# Using completely unrelated domains for clearer separation
demo_paragraph = """
The Mars rover collected soil samples from the Jezero crater last week. Scientists believe these rocks may contain signs of ancient microbial life. NASA plans to retrieve these samples in a future mission. The discovery could reshape our understanding of life in the solar system.

Grandma's apple pie recipe starts with peeling six large Granny Smith apples. Mix flour, sugar, and cinnamon for the filling. Roll the dough thin and crimp the edges carefully. Bake at 375 degrees for 45 minutes until golden brown.

The defendant was charged with breach of contract under Section 12. The plaintiff seeks damages of fifty thousand dollars plus legal fees. Both parties agreed to mediation before proceeding to trial. The judge scheduled the preliminary hearing for next month.
"""

semantic_splitter = SemanticChunker(
    embeddings=embeddings_model,
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1.0  # Split when similarity drops 1 std dev below mean
)

demo_doc = Document(page_content=demo_paragraph.strip())
semantic_chunks = semantic_splitter.split_documents([demo_doc])
print(f"\n✓ Created {len(semantic_chunks)} chunks")

for i, chunk in enumerate(semantic_chunks):
    print(f"\n  Chunk {i+1} ({len(chunk.page_content)} chars):")
    # Show full content for clarity
    for line in chunk.page_content.strip().split('\n'):
        if line.strip():
            print(f"    {line.strip()}")
   





###################################+++++++++++++++++++++++++++


#========================================================================

##### E.G.-2 :  Retrival and GENERATION using PromptTemplate for Chaining / add chat history
#                                              (use the above created vectordatabase)
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters.character import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

prompt = '''  
    Answer the following questions : {questions}

    To answer the question, use only the following context:
    {context}
    
    At the end of the response sepcify the name of the lecture this context is taken from in the format
        Resource : "Lecture Title"
        where "LEcture title" should be substitutied with the title of all resources 

'''

prompt_template = ChatPromptTemplate.form_template(prompt)


llm = ChatOpenAI( temperature=0.0,
                    model="gpt-4o-mini",        # or "gpt-3.5-turbo" if you prefer
                    openai_api_key= "OPENAI_API_KEY",
                    max_token = 80)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = Chroma.from_documents(
    embedding_function=embeddings,
    persist_directory="./chroma_db" #use the same vectordatabase used in e.g.-1 where we store the embeddings
)

retriever = vectorstore.as_retriever(search_type = 'mmr',search_kwargs={ "k": 3, 'lambda_mult' : 0.7 })


# chain =  ({
#             "questions" : "What software Data scients use?",
#             "context" : retriever
#         }  )
#   
# res = RunnableParallel.invoke(chain)



chain =  ({
            "questions" : RunnablePassthrough(),
            "context" : retriever
        } |
        prompt_template | llm
    )
question = 'what are teh software use by data scientiests'
res = chain.invoke(question)

print(res.content)

#################################################