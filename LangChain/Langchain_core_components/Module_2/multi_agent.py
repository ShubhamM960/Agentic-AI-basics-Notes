from langchain.agent import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool, ToolRuntime

@tool
def square_root(x: float) -> float:
    """Calculate the square root of a number"""
    return x ** 0.5

@tool
def square(x: float) -> float:
    """Calculate the square of a number"""
    return x ** 2

sub_gent_1 = create_agent(
    model="gpt-5-nano",
    tools=[square_root],
    
    
)

sub_gent_2 = create_agent(
    model="gpt-5-nano",
       tools=[square],
        
)

main_agent = sub_gent_2 = create_agent(
    model="gpt-5-nano",
    tools=[call_sub_gent_one, call_sub_agent_two],
    system_prompt="You are a helpful assistant who can call subagents to calculate the square root or square of a number."
        
)

@tool
def call_sub_gent_one(num : float) -> float : 
    ''' Return the result from subgent 1 '''
    return sub_gent_1.invoke({ "prompt_msg" : f"find the squre root of {num}"} )

@tool
def call_sub_agent_two(num : float) -> float : 
    ''' Return the result from subgent 2 '''
    return sub_gent_2.invoke({ "prompt_msg" : f"find the squre  of {num}" })


response_1 = main_agent.invoke(
    {
        "final_res" : [HumanMessage(content = 'what is the squre root of 76 ?' )]
    }
)

response_2 = main_agent.invoke(
    {
        "final_res" : [HumanMessage(content = 'what is the squre  of 43 ?' )]
    }
)
