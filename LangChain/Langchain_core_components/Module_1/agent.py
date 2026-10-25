from langchain.agents import create_agent
from langchain.messages import HumanMessage, AIMessage, SystemMessage
agent = create_agent(model="openai:gpt-5.5")

response = agent.invoke("Question")



message = [
    SystemMessage("You are an assistant to solve the problem."),
    HumanMessage(content="What's the capital of the Moon?"),
    AIMessage(content="The capital of the Moon is Luna City."),
    HumanMessage(content="Interesting, tell me more about Luna City")
    ]

response_1 = agent.invoke(
    {
        "message" : message
    }
)

print(response_1["message"].content)
######==================
#.stream()
#=======================
response = agent.stream(
    {
        "message" : message
    }
)

for res in response["message"] :
    print(res.content)
    
####======================================================================
                 #system_prompt --> It helps for shorter and higher quality response
####======================================================================
sysprompts = ''' 
    You are a science fiction writer, create a space capital city at the users request.

    Please keep to the below structure.

    Name: The name of the capital city

    Location: Where it is based

    Vibe: 2-3 words to describe its vibe

    Economy: Main industries

'''

agent = create_agent(
    model = 'openai:gpt-5.5',
    system_prompt = sysprompts
)

response = agent.invoke({
    "message" : [
        HumanMessage('what is the Country of Australia?')
    ]
})

print(response["message"].content)

#######+++++++++++=+++++++++++++=====================================================
###### Structured output
####=======================================

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from pydantic import BaseModel

class StructureResponse(BaseModel):
    name: str
    location: str
    vibe: str
    economy: str

agent = create_agent(
    model='gpt-5-nano',
    system_prompt="You are a science fiction writer, create a capital city at the users request.",
    response_format=StructureResponse
)

question = [ HumanMessage(content="What is the capital of The Moon?") ]

response = agent.invoke(
    {"structured_response": question}
)

print( response["structured_response"].content )




    