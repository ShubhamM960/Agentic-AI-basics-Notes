###########*********************** PROBLEM STATEMENT **************************###########
# Build a multi-agent system using LangGraph that acts as a smart content assistant. The system should have a router that reads the user's request and sends it to the right agent:

# SEO Blog Writer — writes long-form blog posts, uses research & keyword tools autonomously
# X/Twitter Writer — writes short tweets (<280 chars), uses trending topic tools autonomously
# General Handler — answers everything else (greetings, questions, etc.) using conversation memory
# The system must support tool-calling loops (agent calls a tool → gets result → decides to call another tool or finish) and
#   persistence (remembers past conversations using a checkpointer so follow-up questions like "what was my last request?" work).

#                  ┌→ SEO Blog Writer ↔ tools (loop)
# User → Router ───┼→ X/Twitter Writer ↔ tools (loop)
#                  └→ General Handler → END

# research_tool() → Use a Deep Research agent (Tavily Deep Search, Perplexity API) to fetch real articles, papers, and references. These calls are heavier and costlier, so design your agent to call this once or twice for in-depth content gathering — not repeatedly.

# internet_search_tool() → Use SerpAPI, Google Custom Search API, or Tavily basic search for quick lookups like SEO keywords, trending topics, and hashtags. These are lighter and cheaper, so it's okay if the agent calls this multiple times.

#Notes to remember :
    # Think about cost-efficiency: In your agent's system prompt, guide it on when to use which tool — e.g., "Use research_tool first to gather deep content, 
    #     then use internet_search_tool for SEO keywords and trends. Avoid calling research_tool always." 
    #     This is how real-world agents are designed — you control tool usage through smart prompting, not just by giving access.

########################################################################################################################################


#Answer :
########################################################################################################################################
# SMART CONTENT ASSISTANT — Multi-Agent System (LangGraph)
#
#                  ┌→ SEO Blog Writer ↔ seo_tools (loop)
# User → Router ───┼→ X/Twitter Writer ↔ twitter_tools (loop)
#                  └→ General Handler → END
#
# Memory: a checkpointer (MemorySaver) saves the conversation for each thread_id,
#         so follow-up questions like "what was my last request?" work.
########################################################################################################################################

from typing import Literal
from dotenv import load_dotenv
from langchain.agents import create_agent
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_tavily import TavilySearch

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# LLM shared by all agents. temperature=0 makes routing and tool use more predictable.
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


########################################################################################################################################
#                                                   TOOLS
########################################################################################################################################

# Two Tavily clients with different costs:
#   - "advanced" depth = deep research (slower, more expensive)  -> research_tool
#   - "basic" depth    = quick lookup  (faster, cheaper)        -> internet_search_tool
deep_search_client = TavilySearch(max_results=5, search_depth="advanced")
quick_search_client = TavilySearch(max_results=3, search_depth="basic")


@tool
def research_tool(query: str) -> str:
    """
    DEEP RESEARCH tool (expensive). Fetches detailed articles, papers and references on a topic.

    When to use:
      - Only for long-form content (blog posts) that needs facts, data and credible sources.
      - Call it ONCE (at most TWICE) per blog with a broad, well-phrased query.

    When NOT to use:
      - Not for keywords, hashtags or trending topics. Use internet_search_tool for those.
      - Don't call it again for the same topic.

    Args:
        query: A clear research question, e.g. "benefits and risks of intermittent fasting".
    """
    return str(deep_search_client.invoke({"query": query}))


@tool
def internet_search_tool(query: str) -> str:
    """
    QUICK SEARCH tool (cheap). Fast web lookup for short, specific information.

    When to use:
      - SEO keywords, related search terms, trending topics, hashtags, quick facts.
      - It's fine to call it several times with different small queries.

    When NOT to use:
      - Not for in-depth research. Use research_tool for that (blogs only).

    Args:
        query: A short lookup query, e.g. "trending hashtags AI agents" or "SEO keywords for remote work".
    """
    return str(quick_search_client.invoke({"query": query}))

########################################################################################################################################
#                                                   SYSTEM PROMPTS
#  Tool usage is controlled here through prompting, not just by giving the agent access to tools.
########################################################################################################################################

ROUTER_PROMPT = """You are a request router for a content assistant.
Read the user's latest message and pick exactly one destination:
- "seo_writer"      -> the user wants a blog post, article, or long-form SEO content.
- "twitter_writer"  -> the user wants a tweet, X post, or thread.
- "general_handler" -> anything else (greetings, questions, small talk, questions about past requests)."""

SEO_WRITER_PROMPT = """You are an expert SEO Blog Writer.

Tool usage rules (follow strictly, to keep costs low):
1. Call `research_tool` FIRST, ONCE, to gather deep content on the topic. Only call it a second time if the first result was clearly not enough.
2. Then call `internet_search_tool` (as many times as needed) to find SEO keywords and related search terms.
3. Never call `research_tool` for keywords or trends.
4. When you have enough information, STOP calling tools and write the final blog.

Blog format:
- SEO-friendly title (H1), short intro, H2/H3 sections, conclusion.
- Use the keywords naturally (no keyword stuffing).
- Add a "References" section with the sources you used."""

TWITTER_WRITER_PROMPT = """You are an expert X (Twitter) content writer.

Tool usage rules:
1. Use `internet_search_tool` to find trending angles and relevant hashtags for the topic (1-2 calls is usually enough).
2. When you have enough information, STOP calling tools and write the tweet.

Tweet rules:
- STRICTLY under 280 characters (including hashtags and emojis).
- Catchy hook, clear message, 1-3 relevant hashtags.
- Return only the tweet text."""

GENERAL_HANDLER_PROMPT = """You are a friendly, helpful assistant.
Answer greetings and general questions.
You can see the full conversation history. Use it to answer questions about past requests
(e.g. "what was my last request?")."""

#####################*****************Test the tools and Prompts using Langchain agents : *****************#####################

# seo_agent= create_agent(llm=llm,system_prompt=SEO_WRITER_PROMPT, tools=[research_tool, internet_search_tool])
# seo_response = seo_agent.invoke({"input": "Write a blog post on the benefits of remote work"})
# print(seo_response)

# twitter_agent= create_agent(llm=llm,system_prompt=TWITTER_WRITER_PROMPT, tools=[internet_search_tool])
# twitter_response = twitter_agent.invoke({"input": "write a tweet about Tesla car"})
# print(twitter_response)

# general_agent= create_agent(llm=llm,system_prompt=GENERAL_HANDLER_PROMPT, tools=[])
# general_response = general_agent.invoke({"input": "Hi, How are you?"})
# print(general_response)

#####################***************** #####################*****************#####################*****************#####################*****************#####################*****************


# Tool sets per agent. Each agent only gets the tools it needs (least privilege + lower cost).
seo_tools = [research_tool, internet_search_tool]   # Blog writer: deep research + keywords
twitter_tools = [internet_search_tool]              # Tweet writer: trends/hashtags only (no expensive research)

# Bind tools to the LLM so the model can decide on its own when to call them.
seo_llm = llm.bind_tools(seo_tools)
twitter_llm = llm.bind_tools(twitter_tools)


########################################################################################################################################
#                                                   STATE
########################################################################################################################################

class ContentState(MessagesState):
    """
    Graph state shared by all nodes.
      - messages (inherited): the full chat history (user, AI and tool messages). Saved by the checkpointer.
      - route: which agent the router picked for the current request.
    """
    route: str




########################################################################################################################################
#                                                   NODES (AGENTS)
########################################################################################################################################

class RouteDecision(BaseModel):
    """Structured output for the router, so the LLM can only return one of the 3 allowed routes."""
    destination: Literal["seo_writer", "twitter_writer", "general_handler"] = Field(
        description="The agent that should handle the user's latest request."
    )


# Structured-output LLM used only by the router (returns a RouteDecision object, not free text).
router_llm = llm.with_structured_output(RouteDecision)


def router(state: ContentState) -> dict:
    """
    ROUTER node.
    Purpose : Reads the user's latest message and decides which agent should handle it.
    Why     : Each agent is specialized. Routing keeps prompts focused and stops tools from being used where they don't belong.
    Returns : {"route": "<agent_name>"}. Doesn't add any message to the chat.
    """
    last_user_message = state["messages"][-1]
    decision = router_llm.invoke([SystemMessage(content=ROUTER_PROMPT), last_user_message])
    return {"route": decision.destination}


def seo_writer(state: ContentState) -> dict:
    """
    SEO BLOG WRITER agent.
    Purpose : Writes long-form, SEO-optimized blog posts.
    Tools   : research_tool (deep, max 1-2 calls) + internet_search_tool (keywords, multiple calls OK).
    Loop    : If the LLM returns tool calls -> go to seo_tools -> results come back here -> LLM decides again.
              If there are no tool calls -> the final blog is ready -> END.
    """
    response = seo_llm.invoke([SystemMessage(content=SEO_WRITER_PROMPT)] + state["messages"])
    return {"messages": [response]}


def twitter_writer(state: ContentState) -> dict:
    """
    X/TWITTER WRITER agent.
    Purpose : Writes short tweets (< 280 characters).
    Tools   : internet_search_tool only (trending topics + hashtags). No expensive research needed.
    Loop    : Same tool loop as the SEO writer (agent -> tools -> agent ... -> END).
    """
    response = twitter_llm.invoke([SystemMessage(content=TWITTER_WRITER_PROMPT)] + state["messages"])
    return {"messages": [response]}


def general_handler(state: ContentState) -> dict:
    """
    GENERAL HANDLER agent.
    Purpose : Handles greetings, general questions, and questions about past requests.
    Tools   : None. It answers using the conversation memory (state["messages"] restored by the checkpointer).
    Flow    : Answers once -> END.
    """
    response = llm.invoke([SystemMessage(content=GENERAL_HANDLER_PROMPT)] + state["messages"])
    return {"messages": [response]}


########################################################################################################################################
#                                                   GRAPH
########################################################################################################################################

builder = StateGraph(ContentState)

# Agent nodes
builder.add_node("router", router)
builder.add_node("seo_writer", seo_writer)
builder.add_node("twitter_writer", twitter_writer)
builder.add_node("general_handler", general_handler)

# Tool nodes. Each writer gets its OWN ToolNode, so results always go back to the agent that asked for them.
builder.add_node("seo_tools", ToolNode(seo_tools))
builder.add_node("twitter_tools", ToolNode(twitter_tools))

# Entry: every request goes to the router first
builder.add_edge(START, "router")

# Router -> the agent it picked (read from state["route"])
builder.add_conditional_edges(
    "router",
    lambda state: state["route"],
    {
        "seo_writer": "seo_writer",
        "twitter_writer": "twitter_writer",
        "general_handler": "general_handler",
    },
)

# SEO tool loop: tools_condition sends to "tools" if the LLM asked for a tool, otherwise END
builder.add_conditional_edges("seo_writer", tools_condition, {"tools": "seo_tools", END: END})
builder.add_edge("seo_tools", "seo_writer")

# Twitter tool loop
builder.add_conditional_edges("twitter_writer", tools_condition, {"tools": "twitter_tools", END: END})
builder.add_edge("twitter_tools", "twitter_writer")

# General handler answers once and finishes
builder.add_edge("general_handler", END)

# Persistence: MemorySaver keeps the conversation for each thread_id (in memory)
memory = MemorySaver()
graph = builder.compile(checkpointer=memory)


########################################################################################################################################
#                                                   RUN / DEMO
########################################################################################################################################

def ask(question: str, thread_id: str = "user-1") -> str:
    """
    Helper to send a message to the assistant.
    thread_id : Identifies the conversation. Reusing the same id = same memory (follow-ups work).
    Returns   : The final AI answer text.
    """
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [HumanMessage(content=question)]}, config=config)
    return result["messages"][-1].content


if __name__ == "__main__":
    print("GENERAL:\n", ask("Hi! What can you do?"), "\n")
    print("TWITTER:\n", ask("Write a tweet about AI agents in healthcare"), "\n")
    print("SEO BLOG:\n", ask("Write an SEO blog post on the benefits of remote work"), "\n")
    print("MEMORY:\n", ask("What was my last request?"), "\n")   # answered from checkpointer memory



