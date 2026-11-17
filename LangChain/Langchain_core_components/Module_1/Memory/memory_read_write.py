from langchain.agents import create_agent
from langchain.messages import HumanMessage, AIMessage, SystemMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver  
from dotenv import load_dotenv


load_dotenv()

agent = create_agent(
    model ="gpt-5-nano",
    system_prompt = 'my system prompts',
    checkpointer=InMemorySaver()
)
question = HumanMessage(content="Hello my name is Seán and my favourite colour is green")
thread_config = {"configurable": {"thread_id": "1"}}
response = agent.invoke(
    thread_config, [question]
)

ques = HumanMessage(content="what is my favourite colour ?")
response = agent.invoke(
    [ques],
    config = thread_config
)

print(response.content)

#########=================================
######################### Read from Short Term Memomry #########################
#### Use : Context or AgentState  
#########=================================
#e.g.: 1 
from langchain.agents import create_agent, AgentState
from langchain.tools import tool, ToolRuntime


class CustomState(AgentState):
    user_id: str

@tool
def get_user_info( runtime: ToolRuntime ) -> str:
    """Look up user info."""
    user_id = runtime.state["user_id"]
    return "User is John Smith" if user_id == "user_123" else "Unknown user"

agent = create_agent(
    model="gpt-5-nano",
    tools=[get_user_info],
    state_schema=CustomState,
)

result = agent.invoke({
    "messages": "look up user information",
    "user_id": "user_123"
})
print(result["messages"][-1].content)
# > User is John Smith.

##+++++++++++++++++

#e.g.-2 : 
@dataclass
class CustomContext:
    user_id: str

@tool
def get_user_info( runtime: ToolRuntime ) -> str:
    """Look up user info."""
    user_id = runtime.state["user_id"]
    return "User is John Smith" if user_id == "user_123" else "Unknown user"

agent = create_agent(
    model="gpt-5-nano",
    tools=[get_user_info],
    context_schema=CustomContext,
)

result = agent.invoke({
    "messages": "look up user information"
    },
    context = CustomContext(user_id = 'udr7743')
)
print(result["messages"][-1].content)
# > User is John Smith.

#########=================================
######################### WRITE SHORT TERM MEMORY ##################
######### use : AgentState 
#########=================================
## First update the values in the AgentState , and then later we can use it
####see the example of "Wedding Planner" realted to ==>  AgentState

from langgraph.types import Command
from dataclasses import dataclass
from langchain.messages import ToolMessage

class CustomState(AgentState):
    user_name: str

@dataclass
class CommonContext :
    user_id: str
    
@tool
def update_user_info( runtime: ToolRuntime[CommonContext, CustomState] ) -> Command:
    """Look up and update user info."""
    user_id = runtime.context.user_id    # runtime.context["user_id"]
    name = "John Smith" if user_id == "user_123" else "Unknown user"
    return Command(update={
        "user_name": name,
        # update the message history
        "messages": [
            ToolMessage(
                "Successfully looked up user information",
                tool_call_id=runtime.tool_call_id
            )
        ]
    })
    
@tool
def use_agent_info( runtime: ToolRuntime[CommonContext, CustomState] ) -> Command:
    """Use the existing user info."""
    user_id = runtime.state.user_id    # runtime.context["user_id"]
    return f"user info is{user_id}"

agent = create_agent(
    model="gpt-5-nano",
    tools=[get_user_info],
    system_prompt = """ You are an helpful agent . First get all the information required . Update the STate. Then return it use in other methods """,
    state_schema=CustomState,
    context_schema=CommonContext,
)

result = agent.invoke({
    "messages": "look up user information",
},
   context = CommonContext(user_id = 'us3674')                   
)

#=================================

