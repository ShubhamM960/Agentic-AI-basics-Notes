#https://academy.langchain.com/courses/take/intro-to-langgraph/lessons/58239303-optional-lesson-8-intro-to-deployment

##########################################################
################## LANGGRAPH API #########################
#########################################################
# Agents or chatbots deployed to Studio  and Langgraph API serves as back-end for Studio to interact with the users.
# We can interact with them using API via LangGraph SDK .



#This file contain information about testing of the assistant from LOCALHOST SERVER URL and CLOUD URL  GRAPH using LangGraph API

#check the "deployment.ipynb" for --> Deployment steps and better understanding of cloud testing  using  URL OF THE DEPLOYED GRAPH



#=================================================================
####################### TESTING LOCALLY : #######################
#=================================================================

import asyncio
from langgraph_sdk import get_client
from langchain_core.messages import HumanMessage

LOCAL_HOST_URL = "http://127.0.0.1:2024"


async def main():
    client = get_client(url=LOCAL_HOST_URL)

    # Search all hosted graphs
    assistants = await client.assistants.search()
    for a in assistants:
        print(a["graph_id"], a["assistant_id"])

    # Create a thread to track the state of our run
    thread = await client.threads.create()

    # Input
    input = {"messages": [HumanMessage(content="Multiply 3 by 2.")]}

#Run "client.runs.stream" with the following parameters:
#     * The `thread_id`
#     * The `graph_id`
#     * The `input` 
#     * The `stream_mode` = "values" or "updates" or "messages"
# Stream
    async for chunk in client.runs.stream(thread["thread_id"], assistants[0]["graph_id"], input=input, stream_mode="values"):
        #assistant[x]["graph_id"] ,   x--> is the index of the assistant in the assistants list running in the localhost server
        if chunk.data and chunk.event != "metadata":
            print(chunk.data["messages"][-1].content)
    
    # Get the final result
    result = await client.runs.get(thread["thread_id"], assistants[0]["graph_id"])
    print(result.data["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())


#=================================================================
####################### CLOUD TESTING : #######################
#=================================================================

import asyncio
from langgraph_sdk import get_client
from langchain_core.messages import HumanMessage

## Replace this with the URL of your deployed graph in langsmith deployement
CLOUD_URL = "https://langchain-academy-8011c561878d50b1883f7ed11b32d720.default.us.langgraph.app"


async def main():
    client = get_client(url=CLOUD_URL)

    # Search all hosted graphs
    assistants = await client.assistants.search()
    for a in assistants:
        print(a["graph_id"], a["assistant_id"])

    # Create a thread to track the state of our run
    thread = await client.threads.create()

    # Input
    input = {"messages": [HumanMessage(content="Multiply 3 by 2.")]}

#Run "client.runs.stream" with the following parameters:
#     * The `thread_id`
#     * The `graph_id`
#     * The `input` 
#     * The `stream_mode`
# Stream
    async for chunk in client.runs.stream(thread["thread_id"], assistants[0]["graph_id"], input=input, stream_mode="values"):
        #assistant[x]["graph_id"] ,   x--> is the index of the assistant in the assistants list running in the localhost server
        if chunk.data and chunk.event != "metadata":
            print(chunk.data["messages"][-1].content)
    
    # Get the final result
    result = await client.runs.get(thread["thread_id"], assistants[0]["graph_id"])
    print(result.data["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())