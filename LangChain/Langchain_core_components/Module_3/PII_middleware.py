# PIIMiddleware : 
#     Detect and handle Personally Identifiable Information (PII) in conversations.
    
# Type : email, credit_card, ip , url

# Strategy : 
#     block : Raise an exception when PII is detected . best for : Avoid PII completely
#     redact : Replace PII with [REDACTED_TYPE] placeholders,  best for : Log senitization, general compliance
#     mask : use for credit card  e.g.:  : **** **** **** 3232 . 
#     hash : Replace PII with deterministic hash (e.g., <email_hash:a1b2c3d4>)
    
    
from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware
from langchain.tools import tool


@tool
def search(query: str) -> str:
    """Search for a query and return a short summary."""
    return f"Search results for: {query}"


# Redact all emails in user input
agent = create_agent(
    "openai:gpt-5.5",
    middleware=[
        PIIMiddleware("email", strategy="redact"),
    ],
)
# Use different strategies for different PII types
agent = create_agent(
    "openai:gpt-5.5",
    middleware=[
        PIIMiddleware("credit_card", strategy="mask"),
        PIIMiddleware("url", strategy="redact"),
        PIIMiddleware("ip", strategy="hash"),
    ],
)

# Custom PII type with regex
agent = create_agent(
    "openai:gpt-5.5",
    middleware=[
        PIIMiddleware("api_key", detector=r"sk-[a-zA-Z0-9]{32}", strategy="block"),
    ],
)