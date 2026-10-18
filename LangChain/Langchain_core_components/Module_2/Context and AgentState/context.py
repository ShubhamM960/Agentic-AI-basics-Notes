#Context schema is actually immuatable
# @dataclass annotation use with context_schema



from dataclasses import dataclass
from langchain.agents import create_agent

@dataclass
class CustomContext:
    user_id: str

agent = create_agent(
    model="gpt-5-nano",
    tools=[update_user_info],
    context_schema=CustomContext,   # dataclass
)

agent.invoke(
    {"messages": [{"role": "user", "content": "greet the user"}]},
    context=CustomContext(user_id="user_123"),
)

###############  ==========================  #############################
########### Run time Context using Function ######################
##############.  ==========================  #############################
from dataclasses import dataclass
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime

@dataclass
class CustomContext:
    user_id: str

@tool
def get_user_info( runtime : ToolRuntime ) -> str:
    '''  Provide user info  '''
    userId = runtime.context["user_id"]
    return f"user id of the following is {userId}"

agent = create_agent(
    model="gpt-5-nano",
    tools=[update_user_info],
    state_schema=CustomState,       # TypedDict, not a dataclass
    context_schema=CustomContext,   # dataclass
)

agent.invoke(
    {"messages": [{"role": "user", "content": "greet the user"}]},
    context=CustomContext(user_id="user_123"),
)
