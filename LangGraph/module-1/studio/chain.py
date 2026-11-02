
from langchain.tools import tool
from typing import Annotated
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, SystemMessage
from typing import TypedDict
import os
import getpass
from IPython.display import Image, display
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

import truststore
truststore.inject_into_ssl() 

load_dotenv()

#set OPENAI_API_KEY
def _set_env(apikey_var : str):
    if not os.getenv(apikey_var):
        os.environ[apikey_var] = getpass.getpass(f"{apikey_var} : ") 
        
_set_env('OPENAI_API_KEY')

print('='*80)

#initialize the chat model
print('Define the chat model')
chat_model = init_chat_model("gpt-4o",
    temperature=0)


#Define the tools used chat model
print('Define the tools used chat model ')

def multiply(a:int, b:int) -> int :
    ''' Multiple a and b . return the answer'''
    return a*b

#chat model tools
model_tools = chat_model.bind_tools([multiply])

    
#Define AgentState
class MessagesState(TypedDict):
    messages : Annotated[list[AnyMessage], add_messages]


print('+'*80)
print('='*80)

#node
def llm_tool_call(state : MessagesState) :
    ''' Call the chat model , that will decide which method to call to provide the answer based on the message'''
    msg = state['messages']
    return {'messages' : model_tools.invoke(msg)}

#Set up and initialize Graph and its Node , edges
print('='*80)
print('Set up and initialize Graph and its Node , edges')
graph = StateGraph(MessagesState)
graph.add_node('llm_tool_call', llm_tool_call)

graph.add_edge(START, "llm_tool_call")
graph.add_edge("llm_tool_call", END)


graph_agent = graph.compile()


messages = graph_agent.invoke({"messages": HumanMessage(content="Hello!")})
for m in messages['messages']:
    m.pretty_print()
    
response = graph_agent.invoke({
    'messages' : [
            HumanMessage(content = 'what is the multiplication of 4 and 8')
            ]
    }   
)

for x in response['messages']:
    x.pretty_print()
    



print("-------------"*5)
print("Graph saved to graph.html")
print("-------------"*5)
if __name__ == "__main__":
    # to an HTML file and open it in the browser (the browser renders it).
    import webbrowser
    from pathlib import Path
    mermaid_code = graph.get_graph(xray=True).draw_mermaid()
    html = f"""<html><body>
<pre class="mermaid">{mermaid_code}</pre>
<script type="module">
  import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
  mermaid.initialize({{ startOnLoad: true }});
</script>
</body></html>"""
    out = Path(__file__).with_name("graph.html")
    out.write_text(html)
    print(f"Graph saved to {out}")
    webbrowser.open(out.as_uri())