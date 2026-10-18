# MCP has 3 elements : 
#     MCP Host ==> who is going to use (i.e. - External system, Agent)
#     MCP Client ==> who is going to provide services (e.g. - Claude, OpenAI, Google)
#     MCP Services ==> Actions, services , tool that client allows 
  
  
############## Online MCP Server ###########################  
from langchain_mcp_adapters.client import MultiServerMCPClient
import sys
import asyncio
from langchain.agents import create_agent
from langchain.messages import HumanMessage

#Check the online connection link for a particular client and paste it here 
client = MultiServerMCPClient(
    {
        "time": {
            "transport": "stdio",
            "command": "uv",
            "args": [
                "run",
                "python",
                "-m",
                "mcp_server_time",
                "--local-timezone=America/New_York"
            ]
        }
    }
)

tools = await client.get_tools()
  
agent = create_agent(
    model="gpt-5-nano",
    tools=tools,
)  

thread_config = {"configurable" : {"thread_id" : "1"}}

messages = [
    HumanMessage(content = "Questions")
]

res = await agent.invoke(
    {
        "mcp_response" : messages
    },
    config = thread_config
    
)

print(res)
    
    
    
###### ###### ###### ###### ###### ######     
###### ###### Local Server ############### 
###### ###### ###### ###### ###### ###### 
from langchain_mcp_adapters.client import MultiServerMCPClient
import sys
import asyncio
from langchain.messages import HumanMessage

client = MultiServerMCPClient(
    {
        "local_server": {
                "transport": "stdio",
                "command": "python",
                "args": ["resources/2.1_mcp_server.py"],  ## Path of the file in your system
            }
    }
)

# get tools
tools = await client.get_tools()

# get resources
resources = await client.get_resources("local_server")

# get prompts
prompt = await client.get_prompt("local_server", "prompt")
prompt = prompt[0].content

from langchain.agents import create_agent

agent = create_agent(
    model="gpt-5-nano",
    tools=tools,
    system_prompt=prompt
)

thread_config = {"configurable": {"thread_id": "1"}}

response = await agent.ainvoke(
    {"messages": [HumanMessage(content="Tell me about the langchain-mcp-adapters library")]},
    config=thread_config
)

print(response.choi)