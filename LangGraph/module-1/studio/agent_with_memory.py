from dotenv import load_dotenv

from pydantic import config
import truststore
truststore.inject_into_ssl() 
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_openai import ChatOpenAI

from langgraph.graph import START, StateGraph, MessagesState
from langgraph.prebuilt import tools_condition, ToolNode
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()  # load OPENAI_API_KEY etc. from .env

def add(a: int, b: int) -> int:
    """Adds a and b.

    Args:
        a: first int
        b: second int
    """
    return a + b

def multiply(a: int, b: int) -> int:
    """Multiplies a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b

def divide(a: int, b: int) -> float:
    """Divide a and b.

    Args:
        a: first int
        b: second int
    """
    return a / b

tools = [add, multiply, divide]

# Define LLM with bound tools
llm = ChatOpenAI(model="gpt-4o")
llm_with_tools = llm.bind_tools(tools)

# System message
sys_msg = SystemMessage(content="You are a helpful assistant tasked with writing performing arithmetic on a set of inputs.")

# Node
def assistant(state: MessagesState):
   return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}

# Build graph
builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant",
    # If the latest message (result) from assistant is a tool call -> tools_condition routes to tools
    # If the latest message (result) from assistant is a not a tool call -> tools_condition routes to END
    tools_condition,
)
builder.add_edge( "tools", "assistant")

# Compile graph
graph = builder.compile(checkpointer=MemorySaver())

#config
config = {'configuration' : {'thread_id' : "1"}}


messages = [HumanMessage(content="Add 3 and 4")]
response  = graph.invoke({"messages": messages}, config=config)
for m in response['messages']:
    m.pretty_print()
print("-------------"*5)
messages = [HumanMessage(content=" Multiply that by 2. Divide the output by 5")]
response  = graph.invoke({"messages": messages}, config=config)
for m in response['messages']:
    m.pretty_print()
print("-------------"*5)


messages = [HumanMessage(content=" Divide the that by 5")]
response  = graph.invoke({"messages": messages}, config=config)
for m in response['messages']:
    m.pretty_print()
print("-------------"*5)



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