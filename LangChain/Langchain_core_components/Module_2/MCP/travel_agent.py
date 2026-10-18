from langchain_mcp_adapters.client import MultiServerMCPClient
import sys
import asyncio
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

client = MultiServerMCPClient({
    "travel_server": {
            "transport": "streamable_http",
             "url": "https://mcp.kiwi.com",
        }
    }
)

tool = client.get_tools()

travel_agent = create_agent(
    model="gpt-5-nano",
    tools=tool,
    temperature = 0,
    checkpointer = InMemorySaver(),
    system_prompt = 'You are a travel assistant helps to ticket booking with cheaper price and best possible combination of travel from source to destination'
)
thread_config = {"configurable" : {"thread_id" : "1"}}

travel_req = [
    HumanMessage(content = 'Get me a direct flight from San Francisco to Tokyo on March 31st')
]
response = travel_agent.invoke(
    {
        "travel_plan" : travel_req
    },
    config = thread_config
)

