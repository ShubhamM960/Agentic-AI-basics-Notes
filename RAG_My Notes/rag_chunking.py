####### Chunking and Vector Store ##################

#vectorstore.similarity_search(que, k=3, filter=combined_filter)   :
    #to use filter during search we must need to define the "metadata" for each chunks of the document 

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


# documents = [
#     Document(
#         text=f"Title: {t['title']}\nDescription: {t['description']}\nResolution: {t['resolution']}",
#         metadata={
#             'ticket_id': t['ticket_id'],
#             'category': t['category'],
#             'priority': t['priority']
#         }
#     )
#     for t in tickets
# ]

#Split / Chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks_pdf = splitter.split_documents(pdf)

splitter_1 = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks_text = splitter_1.split_documents(docs)

                #   print(len(chunks_text))    #print(chunks_text)
                #    print(chunks_text[0].page_content)           #print( len( chunks_text[0].page_content) )


#Convert chunks into Embeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
                 #vector_pdf = embeddings.embed_documents( [ ctx.page_content for ctx in chunks_text] ) 


#Store the data into vectordatabase
vectorstore = Chroma.from_documents(
    documents=chunks_text, #documents=chunks_pdf
    embedding=embeddings,
    persist_directory="./chroma_db"
)
            #print(vectorstore.get())


#Retrival :
    #vectorstore.similarity_search(Question , k = , filter = )       # k = number of  documents retrived
que = 'How many number of AI model do we have'
categories = ["Authentication", "Database", "Performance", "Email"]
results = vectorstore.similarity_search(que, k=3, filter={"category": categories})

for ans in results:
    print(ans.page_content[:300])

##########
# Combined filter: category AND priority
que = "system not working"
combined_filter = {"$and": [{"category": "Authentication"}, {"priority": "High"}]}
results = vectorstore.similarity_search(que, k=3, filter=combined_filter)    

   
#vectorstore.as_retriever(search_type = 'mmr', search_kwargs = {'k' : 3} )
#  .invoke(question)
retriever = vectorstore.as_retriever(search_type = 'mmr',search_kwargs={ "k": 3, 'lambda_mult' : 0.7 })
#Generation
que = 'which are the databases are faster for Data and AI'
results = retriever.invoke("What are the payment terms?")
for ans in results:
    print(ans.page_content[:300])




#========================================================================

##### E.G.-2 :  Retrival and GENERATION using PromptTemplate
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

prompt_template = PromptTemplate.form_template(prompt)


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

question = 'what are teh software use by data scientiests'

chain =  ({
            "questions" : RunnablePassthrough(),
            "context" : retriever
        } |
        prompt_template | llm
    )

res = chain.invoke(question)

print(res.content)

#################################################