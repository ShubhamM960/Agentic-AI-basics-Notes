# HumanInTheLoopMiddleware : To take important decision where it require Human intervention / approval to proceed at important requirement 
#                             e.g.: Send Email, approve the loan, approve budget, 
   
    # Syntax :  
    # -------------                          
        #  middleware = ( HumanInTheLoopMiddleware({
        #     interrupt_on = {
        #         "ToolName" : True,
        #         "toolName_2" : False,
        #         .
        #         .
        #         "toolName_n" : True
        #     }
        # }) )
from langchain.agent import create_agent, AgentState
from langchain.messages import HumanMessage
from langchain.tools import tool, ToolRuntime
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver 
from langgraph.types import Command

class CustomState(AgentState):
    email : str

#use for invoke_2
# @tool
# def draft_email(runtime: ToolRuntime) -> str:
#     """Read an email from the given address.
#     please follow the below format 
    
#      email = 
#      Hi Sender,
#     <email content>
     
#      from
#      receiver"""
     
#     email : str
   
#     return email

@tool
def draft_email(runtime: ToolRuntime) -> str:
    """Draft an email for the sender from the given receiver."""
    # take email from state
    return runtime.state["email"]


@tool
def send_email(body: str) -> str:
    """Send an email to the given address with the given subject and body."""
    # fake email sending
    return f"Email sent"

agent = create_agent(
    model="gpt-5-nano",
    tools=[read_email, send_email],
    state_schema=CustomState,
    checkpointer=InMemorySaver(),
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "read_email": False,
                "send_email": True,
            },
            description_prefix="Tool execution requires approval",
        ),
    ],
)

message = [
    HumanMessage(content = 'Please read my email and send immediately')  
]
thread_config = {'configurable' :{'thread_id' : '1'}} 
response = agent.invoke({
    "hilt_msg" : message,
     "email" : "Hi Seán, I'm going to be late for our meeting tomorrow. Can we reschedule? Best, John."
    },
    config = thread_config     
)

                    #invoke_2
                    # agent.invoke({
                    #     "hilt_msg" : [ HumanMessage(content = 'Please writwe an email to : Sean , from : John . Related to schedule a meeting and send the email immediately')  ]
                    # })

#print(response['__interrupt__'])


####### APPROVE ####
approve_response = agent.invoke(
    Command( 
        resume={"decisions": [{"type": "approve"}]}
    ), 
    config=thread_config # Same thread ID to resume the paused conversation
)

print(approve_response.content)

####### REJECT ####
REJECT_response = agent.invoke(
    Command(        
        resume={
            "decisions": [
                {
                    "type": "reject",
                    # An explanation of why the request was rejected
                    "message": "No please sign off - Your merciful leader, Seán."
                }
            ]
        }
    ), 
    config=thread_config # Same thread ID to resume the paused conversation
    )   

print(response)

####### EDIT EMAIL IF REQUIRED ####
response = agent.invoke(
    Command(        
        resume={
            "decisions": [
                {
                    "type": "edit",
                    # Edited action with tool name and args
                    "edited_action": {
                        # Tool name to call.
                        # Will usually be the same as the original action.
                        "name": "send_email",
                        # Arguments to pass to the tool.
                        "args": {"body": "This is the last straw, you're fired!"},
                    }
                }
            ]
        }
    ), 
    config=thread_config # Same thread ID to resume the paused conversation
    )   

print(response)