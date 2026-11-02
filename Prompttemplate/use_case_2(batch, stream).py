######## batch() : 
# list of inputs → list of outputs
from langchain_openai import ChatOpenAI
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate.from_messages([
    ("human", "Help me with some {pet} name")
])

prompt_template = chat_template.message[0].prompt.template()


llm = ChatOpenAI( temperature=0.0,
                    model="gpt-4o-mini",        # or "gpt-3.5-turbo" if you prefer
                    openai_api_key= "OPENAI_API_KEY",
                    max_token = 80)

model  = prompt_template | llm

res = model.batch([
        {
            "pet" : "dog"
        },
        {
            "pet" : "cat"
        }
    ]
    
)



######## stream() :
# single input  → output token by token
# It prints the values in chunks , so best way if we store the response in a list and print it in a loop
from langchain_openai import ChatOpenAI
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate.from_messages([
    ("human", "Help me with some {pet} name , having {breed}")
])

prompt_template = chat_template.message[0].prompt.template()


llm = ChatOpenAI( temperature=0.0,
                    model="gpt-4o-mini",        # or "gpt-3.5-turbo" if you prefer
                    openai_api_key= "OPENAI_API_KEY",
                    max_token = 80)

model  = prompt_template | llm

response = model.stream({
            "pet" : "dog" , "breed" : "night fury"
        })

for res in response:
    print(res.content, end = '')