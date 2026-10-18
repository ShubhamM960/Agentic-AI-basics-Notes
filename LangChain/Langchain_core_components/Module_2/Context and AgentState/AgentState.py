#AgentState class variables are mutable .


#########=================================
##### Read from Short Term Memomey #####
#########=================================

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


#########=================================
##### Write Short Term Memomey #####
#########=================================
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

agent = create_agent(
    model="gpt-5-nano",
    tools=[get_user_info],
    state_schema=CustomState,
    context_schema=CommonContext,
)

result = agent.invoke(
    {
    "messages": "look up user information",
},
   context = CommonContext(user_id = 'us3674')                   
)