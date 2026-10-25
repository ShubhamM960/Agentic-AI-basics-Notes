#pip install langchain-openai
from langchain_openai import ChatOpenAI
from langchain.messages import SystemMessage, HumanMessage, AIMessage

llm = ChatOpenAI( temperature=0.0,
                    model="gpt-4o-mini",        # or "gpt-3.5-turbo" if you prefer
                    openai_api_key= "OPENAI_API_KEY",
                    max_token = 80)

# messages = [
#     {"role": "system", "content": "You are a poetry expert"},
#     {"role": "user", "content": "Write a haiku about spring"},
#     {"role": "assistant", "content": "Cherry blossoms bloom..."}
# ]
messages = [
    SystemMessage("You are a helpful coding assistant."),
    HumanMessage("How do I create a REST API?"),
    AIMessage("I'd be happy to help you with that question!")
]
#call LLM / Agent
response = llm.invoke(''' Help me to provide an apex class  ''')

response_new = llm.invoke(messages)

print(response.content)

print(response_new.content)

#==================================================================================
####     Prompt Template     ####
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template(
    "Write a {tone} product description for {product}."
)

print(prompt.invoke(
    {
    "tone": "funny",
    "product": "coffee mug",
    }
    ))

##======================================================
#######       Chatprompt template         ################
#######======================================###########
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "Translate this to {language}: {text}"),
])



response = chat_template.invoke({
    "language": "French",
    "text": "Good morning",
})
print(response.content)

# llm = chat_template | ChatOpenAI(model="gpt-4o-mini" )  

# response = llm.invoke({
#     "language": "French",
#     "text": "Good morning",
# })
#### ########                        

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

prochat_templatempt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])

response = prochat_templatempt.invoke({
    "history": [
        HumanMessage(content="My name is Sam."),
        AIMessage(content="Hi Sam!"),
    ],
    "input": "What is my name?",
})
print(response.content)

# llm = prochat_templatempt | ChatOpenAI(model="gpt-4o-mini" )  

# response = llm.invoke({
#     "history": [
#         HumanMessage(content="My name is Sam."),
#         AIMessage(content="Hi Sam!"),
#     ],
#     "input": "What is my name?",
# })





##=========================================================================
####### Combine ChatPromptTemplate / PromptTemplate and ChatOpenAIAgent ##############
##=========================================================================
chat_template = ChatPromptTemplate.from_messages([
    ("human", "Help me with some {pet} name")
])

prompt_template = chat_template.message[0].prompt.template()

template_res = prompt_template.invoke({"pet" : "dog"})

llm = ChatOpenAI( temperature=0.0,
                    model="gpt-4o-mini",        # or "gpt-3.5-turbo" if you prefer
                    openai_api_key= "OPENAI_API_KEY",
                    max_token = 80)
res = llm.invoke(template_res)


######## *** #######
prochat_templatempt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])

prompt_response = prochat_templatempt.invoke({
    "history": [
        HumanMessage(content="My name is Sam."),
        AIMessage(content="Hi Sam!"),
    ],
    "input": "What is my name?",
})

llm = ChatOpenAI( temperature=0.0,
                    model="gpt-4o-mini",        # or "gpt-3.5-turbo" if you prefer
                    openai_api_key= "OPENAI_API_KEY",
                    max_token = 80)
res = llm.invoke(prompt_response)
##==========================================================
#######       few shot messages         ##############
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate

examples = [
    {"input": "2+2", "output": "4"},
    {"input": "2+3", "output": "5"},
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

few_shot = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
)

chat_template = ChatPromptTemplate.from_messages([
    ("system", "You are a math assistant."),
    few_shot,
    ("human", "{input}"),
])

#Convert chattemplate to prompt template 
prompt_template = chat_template.message[0].prompt.template()

#prompttemplate response
template_res = prompt_template.invoke({"input": "2+4"})

llm = ChatOpenAI(model="gpt-4o-mini")
print( llm.invoke({template_res}).content )