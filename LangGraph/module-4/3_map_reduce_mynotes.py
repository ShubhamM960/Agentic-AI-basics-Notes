# =============================================================================
# MAP-REDUCE IN LANGGRAPH (MY NOTES)
# =============================================================================

# Step 1: Break the big task into small sub-tasks
#   - Each sub-task should be independent (it doesn't need the others).
#   - Example: 10 reviews -> 10 small tasks (one task per review).

# Step 2: Call multiple instances of the next node(i.e. - fan-out) , once for each sub-task
#   - To do this, use:  Send("node_name", input_for_this_call)
#   - Each call gets its OWN input (a different input each time).
#   - All the calls run AT THE SAME TIME (in parallel).
#   - Return a list of Send() .

# Step 3: Collect (aggregate) the results from all the calls
#   - Every call writes its result to the SAME state key.
#   - Add a reducer to that key so the results get JOINED, not overwritten:
#         results: Annotated[list, operator.add]

# Step 4: Give one final response
#   - The last node reads all the collected results and builds one answer.

# Simple flow:
#   START -> split task -> [node x N, running in parallel] -> combine -> END
# =============================================================================




"""
Map-Reduce in LangGraph: Customer Review Analyzer
=================================================
Scenario
--------
A product team has a batch of customer reviews. They want each review
analyzed (sentiment, main issue, severity), then all the results combined
into a single report for leadership.

Doing this in one big LLM call doesn't scale well: the context gets long,
quality drops, and nothing runs in parallel. Map-reduce fixes that:

    START
      │
      ▼
  [split_reviews]          clean the input, prepare the work items
      │
      │  route_to_workers()  ── returns one Send(...) per review  (FAN-OUT)
      ▼
  [analyze_review] x N     MAP: runs in parallel, one review per call
      │
      │  results are merged into `analyses` by operator.add      (FAN-IN)
      ▼
  [build_report]           REDUCE: aggregate stats + LLM executive summary
      │
      ▼
     END

Key LangGraph pieces
--------------------
1. `Send(node_name, payload)`: starts one run of a node with its OWN
   private input. Returning a list of Sends from a conditional edge creates
   a dynamic number of parallel branches.
2. A reducer on a state key (`Annotated[list, operator.add]`): lets the
   parallel branches write to the same key without overwriting each other.
3. A separate input schema for the map node (`ReviewTask`): each worker
   only sees what it needs, not the whole graph state.

Run
---
    pip install langgraph langchain-openai
    export OPENAI_API_KEY=...
    python 3_map_reduce_mynotes.py
"""

from __future__ import annotations

import operator
from collections import Counter
from typing import Annotated, Literal

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ---------------------------------------------------------------------------
# Structured outputs (pydantic gives the LLM a strict schema to fill in)
# ---------------------------------------------------------------------------
class ReviewAnalysis(BaseModel):
    """What the MAP step returns for a single review."""

    review_id: int = Field(description="Index of the review in the batch")
    sentiment: Literal["positive", "neutral", "negative"]
    main_topic: str = Field(
        description="Short label for the main subject, e.g. 'battery', 'shipping', 'price'"
    )
    severity: int = Field(
        ge=1, le=5, description="1 = minor/praise, 5 = critical problem needing action"
    )
    summary: str = Field(description="One-sentence summary of the review")


class ExecutiveSummary(BaseModel):
    """What the REDUCE step's LLM call returns."""

    headline: str = Field(description="One-line overall takeaway")
    top_issues: list[str] = Field(description="Up to 3 most important problems")
    recommendations: list[str] = Field(description="Up to 3 concrete next actions")


# ---------------------------------------------------------------------------
# State definitions
# ---------------------------------------------------------------------------
class OverallState(TypedDict):
    """Shared state for the whole graph."""

    product: str
    reviews: list[str]
    # REDUCER: every parallel `analyze_review` call returns a 1-item list,
    # and `operator.add` joins them together. Without it, parallel writes
    # to the same key would raise an InvalidUpdateError.
    analyses: Annotated[list[ReviewAnalysis], operator.add]
    report: str


class ReviewTask(TypedDict):
    """Private input for ONE map worker, delivered through Send()."""

    product: str
    review_id: int
    review: str


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def split_reviews(state: OverallState) -> dict:
    """Prep step: strip whitespace and drop empty reviews before fan-out."""
    cleaned = [r.strip() for r in state["reviews"] if r and r.strip()]
    return {"reviews": cleaned}


def route_to_workers(state: OverallState) -> list[Send]:
    """FAN-OUT: send one task per review to `analyze_review`.

    How many branches run is decided at runtime by len(reviews). That is
    the main thing Send gives you over static edges.
    """
    return [
        Send(
            "analyze_review",
            ReviewTask(product=state["product"], review_id=i, review=review),
        )
        for i, review in enumerate(state["reviews"])
    ]


def analyze_review(task: ReviewTask) -> dict:
    """MAP: analyze a single review. Many of these run in parallel.

    Returns a 1-item list so the `operator.add` reducer can append it to
    `OverallState.analyses`.
    """
    prompt = (
        f"You are analyzing a customer review for the product '{task['product']}'.\n"
        f"Review #{task['review_id']}:\n\"\"\"{task['review']}\"\"\"\n\n"
        "Classify the sentiment, name the main topic, rate severity, and summarize."
    )
    result = llm.with_structured_output(ReviewAnalysis).invoke(prompt)
    result.review_id = task["review_id"]  # don't rely on the LLM for the ID
    return {"analyses": [result]}


def build_report(state: OverallState) -> dict:
    """REDUCE: combine all per-review analyses into one report.

    Plain Python handles the exact numbers (counts, averages), and the LLM
    writes the summary. Don't ask an LLM to do arithmetic.
    """
    # Parallel branches can finish in any order, so sort for stable output.
    analyses = sorted(state["analyses"], key=lambda a: a.review_id)

    sentiment_counts = Counter(a.sentiment for a in analyses)
    topic_counts = Counter(a.main_topic.lower() for a in analyses)
    avg_severity = sum(a.severity for a in analyses) / len(analyses)
    critical = [a for a in analyses if a.severity >= 4]

    digest = "\n".join(
        f"- #{a.review_id} [{a.sentiment}, sev {a.severity}, {a.main_topic}] {a.summary}"
        for a in analyses
    )
    exec_summary = llm.with_structured_output(ExecutiveSummary).invoke(
        f"Product: {state['product']}\n"
        f"Here are analyzed customer reviews:\n{digest}\n\n"
        "Write an executive summary for the product team."
    )

    lines = [
        f"REVIEW REPORT: {state['product']}",
        "=" * 50,
        f"Reviews analyzed : {len(analyses)}",
        f"Sentiment        : {dict(sentiment_counts)}",
        f"Top topics       : {topic_counts.most_common(3)}",
        f"Avg severity     : {avg_severity:.1f} / 5",
        f"Critical reviews : {[a.review_id for a in critical]}",
        "",
        f"Headline: {exec_summary.headline}",
        "",
        "Top issues:",
        *[f"  • {i}" for i in exec_summary.top_issues],
        "",
        "Recommendations:",
        *[f"  • {r}" for r in exec_summary.recommendations],
    ]
    return {"report": "\n".join(lines)}


# ---------------------------------------------------------------------------
# Graph wiring
# ---------------------------------------------------------------------------
def build_graph():
    builder = StateGraph(OverallState)

    builder.add_node("split_reviews", split_reviews)
    builder.add_node("analyze_review", analyze_review)
    builder.add_node("build_report", build_report)

    builder.add_edge(START, "split_reviews")
    # Conditional edge that returns Send objects means dynamic fan-out.
    # The list tells LangGraph (and the graph diagram) which nodes it may target.
    builder.add_conditional_edges("split_reviews", route_to_workers, ["analyze_review"])
    # LangGraph waits for ALL parallel analyze_review runs before going on.
    builder.add_edge("analyze_review", "build_report")
    builder.add_edge("build_report", END)

    return builder.compile()


graph = build_graph()


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sample_reviews = [
        "Battery lasts barely 4 hours, advertised 12. Very disappointed.",
        "Sound quality is amazing, best headphones I've owned!",
        "Arrived two weeks late and the box was crushed.",
        "Comfortable for long flights, noise cancelling works well.",
        "Left earbud stopped charging after a month. Support never replied.",
        "Decent for the price, nothing special.",
        "   ",  # empty review, removed by split_reviews
    ]

    result = graph.invoke(
        {"product": "AcmeSound Pro Earbuds", "reviews": sample_reviews}
    )
    print(result["report"])

    # Optional: stream to see the map steps finish one by one
    # for step in graph.stream({"product": "AcmeSound Pro Earbuds",
    #                           "reviews": sample_reviews}):
    #     print(list(step.keys()))

    # Optional: limit how many map workers run at the same time (rate limits)
    # graph.invoke({...}, config={"max_concurrency": 3})
