from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.tools import tool
from langchain.agent import create_agent
from langchain.messages import HumanMessage

file_name = 'myfile.pdf'
def load_doc() :
    """ Load the pdf file . """
    #load Documents
    pdf_loader =  PyPDFLoader()
    pdf = pdf_loader.load()
    
    return pdf

def split_doc(pdf):
    """ Split the document content of the pdf into chunks  """
    #Split / Chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks_pdf = splitter.split_documents(pdf)
    
    return chunks_pdf
    

@tool
def search_value(que : str) -> list :
    """ This method helps to find the best matching answer from the vector database """
    pdf = load_doc() 
    
    chunks_pdf = split_doc(pdf)

    #Embeddings
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    #Store the data into vectordatabase
    vectorstore = Chroma.from_documents(
        documents=chunks_pdf, 
        embedding=embeddings,
        persist_directory="./database/chroma_db"
    )

    # #Retrival :
    retriever = vectorstore.as_retriever(search_type = 'mmr',search_kwargs={ "k": 3, 'lambda_mult' : 0.7 })
    
    #Generation   
    results = retriever.invoke(que)
    
    return results


#create rag agent 
rag_agent = create_agent(
     model="gpt-5-nano",
    tools=[search_value],
    system_prompt="You are a helpful assistant to search the answer from vector database."
)

que =  "How many days of vacation does an employee get in their first year?"

response = rag_agent.invoke(
    { "message" : que}
)
