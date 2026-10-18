from langchain.agents import create_agent
from langchain.messages import HumanMessage, AIMessage, SystemMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver  
from typing import Dict, Any
from tavily import TavilyClient
from pydantic import BaseModel

class StructureResponse(BaseModel):
    ''' Provide the receipe information in this structure and also provide basic information how mych quantity required while adding  '''
    receipe_name: str
    ingredients: list
    quantity : str
    alternative: str
   

tavily_client = TavilyClient()
@tool
def web_search(receipe : str) -> Dict[str, Any] :
    ''' Search the ingredients for the asked receipe '''
    return tavily_client.search(receipe)


chef_agent = create_agent(
     model = 'openai:gpt-5.5',
        system_prompt="""

You are a personal chef. The user will give you a list of ingredients they have left over in their house.

Using the web search tool, search the web for recipes that can be made with the ingredients they have.

Return recipe suggestions and eventually the recipe instructions to the user, if requested.

""",
        tools = [web_search],
        response_format = StructureResponse,
        checkpointer = InMemorySaver()
)
thread_config = {"configurable": {"thread_id": "1"}}



res = chef_agent.invoke(
    {
        "receipe_info" : [ HumanMessage("Find the best receipe to build cicken tikka masala ?") ]
    },
    config = thread_config
)
