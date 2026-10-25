# Models can be utilized in two ways:
# With agents - Models can be dynamically specified when creating an agent.
# Standalone - Models can be called directly (outside of the agent loop) for tasks
#             like text generation, classification, or extraction without the need for an agent framework.


#URL : https://docs.langchain.com/oss/python/langchain/models#invocation-config

from dotenv import load_env
load_env()

import os
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage, SystemMessage
import getpass


#set up : OPENAI_API_KEY
def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")

_set_env("OPENAI_API_KEY")


model = init_chat_model(
    model = "gpt-5-nano",
    temperature=0.6,
    timeout=30,
    max_tokens=1000,
    max_retries=6,
)


conversation = [
    SystemMessage(content = "You are a helpful assistant that translates English to French."),
    HumanMessage(content="Translate: I love programming."),
    AIMessage("J'adore la programmation."), # content  --> is optional argument
    HumanMessage("Translate: I love building applications.")
]
response = model.invoke(''' Print any message''')
response_batch = model.batch([
    '''Que1''',
    '''Que2''',
    "Que3"
])
response_msg = model.invoke(conversation)
print(response.content)
print(response.response_metadata)

#===============================================
                                ## Tools calling 
#===============================================                                
from langchain.tools import tool
@tool
def get_weather() ->str :
    ''' get the weather type '''
    return f"weather is good today"

model_with_tool = model.bind_tools([get_weather])

response_tool = model_with_tool.invoke(''' Question ''')

#====================================#
                    #====================================#
                    ##Use the Provider model directly with langchain 
                    #====================================#
from langchain_openai import ChatOpenAI

#set up : OPENAI_API_KEY
def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")

_set_env("OPENAI_API_KEY")


model = ChatOpenAI( temperature=0.0,
                    model="gpt-4o-mini",        # or "gpt-3.5-turbo" if you prefer
                    openai_api_key= "OPENAI_API_KEY",
                    max_token = 80)


from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(model="claude-sonnet-4-6")
response = model.invoke(
    "Why do parrots have colorful feathers?",
    reasoning_effort="high",
)



from langchain_google_genai import ChatGoogleGenerativeAI

model = ChatGoogleGenerativeAI(model="gemini-3.1-pro-preview", api_key="...")

#===============================================================
####Exception Handling
from langchain_openai import ChatOpenAI

model = ChatOpenAI( temperature=0.0,
                    model="gpt-4o-mini",        # or "gpt-3.5-turbo" if you prefer
                    openai_api_key= "OPENAI_API_KEY",
                    max_token = 80)
try :
   response = model.invoke()
except Exception as e :
    print('error caught')
    
###=============================================================


                                ###Configurable models ##############
                                #===============================================
from langchain.chat_models import init_chat_model

configurable_model = init_chat_model(temperature=0)

configurable_model.invoke(
    "what's your name",
    config={"configurable": {"model": "gpt-5-nano"}},  # Run with GPT-5-Nano
)
configurable_model.invoke(
    "what's your name",
    config={"configurable": {"model": "claude-sonnet-4-6"}},  # Run with Claude
)


##########=====================
### config 

response = model.invoke(
    "Tell me a joke",
    config={
        "run_name": "joke_generation",      # Custom name for this run
        "tags": ["humor", "demo"],          # Tags for categorization
        "metadata": {"user_id": "123"},     # Custom metadata
        "callbacks": [my_callback_handler], # Callback handlers
    }
)