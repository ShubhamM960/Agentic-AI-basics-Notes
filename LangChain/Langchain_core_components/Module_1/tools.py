from langchain.agents import create_agent
from langchain.messages import HumanMessage, AIMessage, SystemMessage
from langchain.tools import tool

@tool
def squre_root(x:float) -> float:
    ''' Calculate the square root of a number '''
    return x ** 0.5

agent = create_agent(
    model = 'openai:gpt-5.5',
    system_prompt="You are an arithmetic wizard. Use your tools to calculate the square root and square of any number.",
    tools = [squre_root]
)

que = [ HumanMessage('what is squre root of 532 ?') ] 

res = agent.invoke(
      {
        "tool_response" : que
      }
    )

print(res["tool_response"][-1].content)
print(res["tool_response"][-1].tool_calls)


######=============================================================================
## e.g.2 : websearch using tool , from "tavily"
######=============================================================================
from langchain.tools import tool
from typing import Dict, Any
from tavily import TavilyClient

tavily_client = TavilyClient()

@tool
def web_search(text : str) -> Dict[str, Any] :
    ''' perform the websearch based on the context asked '''
    
    return tavily_client.search(text)


agent = create_agent(
    model = 'openai:gpt-5.5',
    system_prompt="You are an web search expert. Please provide only relevent information Give a small summary",
    tools = [web_search]
)

que = [
    HumanMessage('Find the information about india indepence. ')
]

res = agent.invoke(
    {
        'search_ans' : que
    }
)

