# Faulttolerence : 
#     Agents in production encounter failures that rarely appear in development: rate limits, model timeouts, transient API errors. 
#     Fault tolerance middleware handles these at the infrastructure level so your tools and
#     business logic don’t need try/catch around every call.

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRetryMiddleware, ToolRetryMiddleware
from langchain.tools import tool


@tool
def search(query: str) -> str:
    """Search for a query and return a short summary."""
    return f"Search results for: {query}"


agent = create_agent(
    model="openai:gpt-5.5",
    tools=[search],
    middleware=[
        ModelRetryMiddleware(max_retries=3),
        ToolRetryMiddleware(max_retries=2),
    ],
)