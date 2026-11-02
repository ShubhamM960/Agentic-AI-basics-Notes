from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import HumanMessage

import truststore
truststore.inject_into_ssl() 

# Tool
def multiply(a: int, b: int) -> int:
    """Multiplies a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b

# LLM with bound tool
llm = ChatOpenAI(model="gpt-4o")
llm_with_tools = llm.bind_tools([multiply])

# Node
def tool_calling_llm(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

# Build graph
builder = StateGraph(MessagesState)
builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_node("tools", ToolNode([multiply]))
builder.add_edge(START, "tool_calling_llm")
builder.add_conditional_edges(
    "tool_calling_llm",
    # If the latest message (result) from assistant is a tool call -> tools_condition routes to tools
    # If the latest message (result) from assistant is a not a tool call -> tools_condition routes to END
    tools_condition,
)
builder.add_edge("tools", END)

# Compile graph
graph = builder.compile()

messages = graph.invoke({"messages": HumanMessage(content="Multiply 3 by 4")})
print(messages["messages"][-1].content)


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