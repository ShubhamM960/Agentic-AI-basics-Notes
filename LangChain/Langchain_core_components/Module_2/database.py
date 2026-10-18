from dataclasses import dataclass
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain_community.utilities import SQLDatabase
from langchain.messages import HumanMessage
db = SQLDatabase.form_uri("sqlite:///resources/Chinook.db")  # database URL
@tool
def search_data(criteria : str) :
    """Obtain information from the database using SQL queries"""
    try:
        return db.query(criteria)
    except Exception as e:
        return f"error is {e}"
    
search_agent = create_agent(
    model="gpt-5-nano",
    tools=[search_data]
)

query = HumanMessage(content = 'Search all the records from letter \'S\' ')

res = search_agent.invoke(
    {
        "query_res" : [query]
    }
)