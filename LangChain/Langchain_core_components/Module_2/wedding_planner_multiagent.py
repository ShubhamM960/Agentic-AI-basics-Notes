import asyncio

from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult, TextContent
from langchain.messages import HumanMessage, ToolMessage
from typing import Dict, Any
from tavily import TavilyClient
from langchain.tools import tool, ToolRuntime
from langchain.agents import create_agent, AgentState
from langchain_community.utilities import SQLDatabase
from langgraph.types import Command


#MCP interceptor
class RetryMCPInterceptor:
    """Intercept MCP tool calls: retry transient failures, surface all errors gracefully.

    - Retryable McpError codes (e.g. -32603): retry with exponential backoff.
    - Non-retryable McpError codes (e.g. -32602): return error message immediately.
    - Any other exception (fetch failed, network errors, etc.): retry then return error message.
    """

    RETRYABLE_MCP_CODES = {-32603}
    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries

    async def __call__(self, request, handler):
        last_error = None
        for attempt in range(self.max_retries):
            try:
                return await handler(request)
            except McpError as exc:
                last_error = exc
                print(f"[MCP interceptor] {type(exc).__name__} on {request.name} "
                      f"(code {exc.error.code}, attempt {attempt+1}/{self.max_retries}): {exc}")
                if exc.error.code not in RETRYABLE_MCP_CODES:
                    return CallToolResult(
                        content=[TextContent(type="text", text=f"Tool call failed (non-retryable): {exc}")],
                        isError=False,
                    )
            except Exception as exc:
                last_error = exc
                print(f"[MCP interceptor] {type(exc).__name__} on {request.name} "
                      f"(attempt {attempt+1}/{self.max_retries}): {exc}")

            if attempt < self.max_retries - 1:
                await asyncio.sleep(2 ** attempt)

        print(f"[MCP interceptor] all {self.max_retries} retries exhausted for {request.name}")
        return CallToolResult(
            content=[TextContent(type="text", text=f"Tool call failed after {self.max_retries} attempts: {last_error}")],
            isError=False,
        )    

##### setup MCP 

client = MultiServerMCPClient(
    {
     "travel_server": {
                "transport": "streamable_http",
                "url": "https://mcp.kiwi.com"
            }   
    },
    tool_interceptors=[RetryMCPInterceptor()]
)

tool = client.get_tools()


################### venue search ###################


tavily_client = TavilyClient()

@tool
def find_venue(query : str ,guest_number : int, search_number : int, max_search_num : int):
    """Search the web for information. You must track your search count by providing
    search_number (starting at 1) and max_search_number on every call.
    Queries must use only plain text characters. Do not use accented or special characters     
      (e.g., use 'capacite' instead of 'capacité').
    """
    if(search_number > max_search_num) :
        return f"maximum limit of search breached. Please try after some time."
    try :
        return tavily_client.search(query)
    except Exception as e :
        return e
####################### search the play list #####################


@tool
def search_playlist_db(song : str) :
    """ Query the playlist information from database """
     
    db = SQLDatabase.form_uri("sqlite:///resources/Chinook.db")
    
    try :
        return db.search(song)
    except Exception as e :
        return e  


################# Create AgentState  #####################

class CustomState(AgentState):
    origin : str
    desination : str
    guest_count : int
    genere : str


####============ create sub agents =======================####

#update the state
@tool
def update_state(origin: str, destination: str, capacity: str, genre: str, runtime: ToolRuntime) -> Command  :
    """ 
    This tool must be called alone, without any other tool calls.
    Update the state when you know all of the values: origin, destination, guest_count, genre.
    It must complete and return to make, the information available to other tools."""
    
    return Command(update = {
        "origin" : origin,
        "desination" : destination,
        "guest_count": capacity,
        "genre" : genre,
        
        "message" : [
            ToolMessage(
                "Successfully updates the values",
                tool_call_id = runtime.tool_call_id
                )
        ]
    })

travel_agent = create_agent(
    model="gpt-5-nano",
    tools=tool,
    system_prompt=""" You are a travel agent. Search for flights to the desired destination wedding location.
    You are not allowed to ask any more follow up questions, you must find the best flight options based on the following criteria:
    - Price (lowest, economy class)
    - Duration (shortest)
    - Date (time of year which you believe is best for a wedding at this location)
    To make things easy, only look for one ticket, one way.
    You may need to make multiple searches to iteratively find the best options.
    You will be given no extra information, only the origin and destination. It is your job to think critically about the best options.
    If the MCP tool fails, returns malformed output, or does not give you usable flight results, try the tool again.
    Once you have found the best options, let the user know your shortlist of options."""
)


venue_agent  = create_agent(
    model="gpt-5-nano",
    tools=[find_venue],
    system_prompt="""
    You are a venue specialist. Search for venues in the desired location, and with the desired capacity.
    You are not allowed to ask any more follow up questions, you must find the best venue options based on the following criteria:
    - Price (lowest)
    - Capacity (exact match)
    - Reviews (highest)
    You may need to make multiple searches to iteratively find the best options. 
    You have a suggested limit of 10 web searches. Count every web_search call you make.
    After 10 searches, you should stop searching and summarize the best options you have
    found so far.
    """
)

playlist_agent = create_agent(
    model="gpt-5-nano",
    tools=[search_playlist_db],
    system_prompt="""
    You are a playlist specialist. Query the sql database and curate the perfect playlist for a wedding given a genre.
    Once you have your playlist, calculate the total duration and cost of the playlist, each song has an associated price.
    If you run into errors when querying the database, try to fix them by making changes to the query.
    Do not come back empty handed, keep trying to query the db until you find a list of songs.

    This is a SQLite database. Before writing any data queries, first discover the schema.
    """
)
############# invoke the subagents #################

#invoke travel_agent
@tool
def search_flight(runtime : ToolRuntime[CustomState]):
    """Travel agent searches for flights to the desired destination wedding location."""
    origin_loc = runtime.state["origin"]
    destination_loc = runtime.state["desination"]
    
    response = travel_agent.invoke({
        "travel_info" : [ HumanMessage(content = f"find the flight from {origin_loc} to {destination_loc}") ]
    })
    return response["travel_info"][-1].content

#invoke venue_agent
@tool
def search_venue(runtime : ToolRuntime[CustomState]):
    """Venue agent chooses Find the best value available in the budget that can accomote the capacity. """    
    venue_destination = runtime.state["desination"]
    capacity = runtime.state["guest_count"]
    response = travel_agent.invoke({
            "venue_info" : [ HumanMessage(content = f"find the venue in the  {venue_destination} and {capacity}") ]
        })
    return response["venue_info"][-1].content

#invoke playlist_agent
@tool
def create_playlist(runtime : ToolRuntime[CustomState]):
    """ playlist agaent Create a playlist that for the wedding with best combination of songs.  """    
    genere  = runtime.state["genere"]
    response = playlist_agent.invoke({
            "playlist" : [ HumanMessage(content = f"Create playlist with genere {genere}") ]
        })
    return response["playlist"][-1].content



############## Main Agent #####################

main_agent = create_agent(
    model="gpt-5-nano",
    tools=[search_flight, search_venue, create_playlist, update_state],
    state_schema = CustomState,
    system_prompt="""
    You are a wedding coordinator. 
    First find all the information you need,  you can delegate the tasks to your specialists for flights, venues, and playlists. 
    When you have the information, update the state.
    .Once that has completed and returned,
    Once you have received their answers, coordinate the perfect wedding for me.
    """
)
####===============================

#Test the agent 

message = [
    HumanMessage(content = "I'm from London and I'd like a wedding in Paris for 100 guests, jazz-genre")
]

response = main_agent.invoke(
    {
        "wedding_plan" : message
    }
)
print(response["wedding_plan"][0].content)