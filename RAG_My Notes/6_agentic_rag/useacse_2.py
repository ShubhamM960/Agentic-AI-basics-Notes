# agentic_rag.py
import json, os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# ---------------------------------------------------------------------------
# 1. Knowledge base (swap with json.load(open("synthetic_tickets.json")))
# ---------------------------------------------------------------------------
TICKETS = [
    {"ticket_id": "TICK-001", "title": "Login fails after password reset",
     "description": "Users get 'invalid token' after resetting password.",
     "resolution": "Cleared stale session cache and re-issued JWT signing key.",
     "category": "Authentication", "priority": "High"},
    {"ticket_id": "TICK-002", "title": "Payment gateway timeout",
     "description": "Checkout hangs for 30s then fails on Stripe calls.",
     "resolution": "Increased HTTP timeout and added retry with exponential backoff.",
     "category": "Payment", "priority": "Critical"},
    {"ticket_id": "TICK-003", "title": "DB connection pool exhausted",
     "description": "API returns 500 under load; 'too many connections' in logs.",
     "resolution": "Raised pool size to 50 and fixed leaked connections in report job.",
     "category": "Database", "priority": "Critical"},
    {"ticket_id": "TICK-004", "title": "Mobile app crashes on launch (iOS 17)",
     "description": "App crashes immediately after splash screen.",
     "resolution": "Updated deprecated keychain API call; shipped hotfix 2.3.1.",
     "category": "Mobile", "priority": "High"},
    {"ticket_id": "TICK-005", "title": "SSO users can't sign in",
     "description": "SAML assertion rejected: clock skew error.",
     "resolution": "Synced server NTP and allowed 2-minute skew tolerance.",
     "category": "Authentication", "priority": "Medium"},
]

def ticket_text(t):
    return (f"Ticket ID: {t['ticket_id']}\nTitle: {t['title']}\n"
            f"Description: {t['description']}\nResolution: {t['resolution']}\n"
            f"Category: {t['category']}\nPriority: {t['priority']}")

# ---------------------------------------------------------------------------
# 2. Minimal vector store (cosine similarity)
# ---------------------------------------------------------------------------
def embed(texts):
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    vecs = np.array([d.embedding for d in resp.data])
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

DOC_TEXTS = [ticket_text(t) for t in TICKETS]
DOC_VECS = embed(DOC_TEXTS)

def vector_search(query, k=3, priority=None):
    q = embed([query])[0]
    scores = DOC_VECS @ q
    idx = np.argsort(-scores)
    hits = [(TICKETS[i], float(scores[i])) for i in idx
            if priority is None or TICKETS[i]["priority"].lower() == priority.lower()]
    return hits[:k]

# ---------------------------------------------------------------------------
# 3. Self-correction: grade retrieved docs; rewrite query if irrelevant
# ---------------------------------------------------------------------------
def grade_relevance(query, doc):
    prompt = (f"Question: {query}\n\nDocument:\n{doc}\n\n"
              "Is this document relevant to answering the question? Reply only 'yes' or 'no'.")
    r = client.chat.completions.create(model=CHAT_MODEL, temperature=0,
                                       messages=[{"role": "user", "content": prompt}])
    return r.choices[0].message.content.strip().lower().startswith("y")

def rewrite_query(query):
    r = client.chat.completions.create(
        model=CHAT_MODEL, temperature=0,
        messages=[{"role": "user", "content":
                   f"Rewrite this support question as a concise search query using "
                   f"technical keywords. Return only the query.\n\n{query}"}])
    return r.choices[0].message.content.strip()

# ---------------------------------------------------------------------------
# 4. Tools
# ---------------------------------------------------------------------------
def search_similar_tickets(query: str, priority: str | None = None) -> str:
    """Semantic search with corrective retry (CRAG-style)."""
    for attempt in range(2):
        hits = vector_search(query, k=3, priority=priority)
        relevant = [t for t, _ in hits if grade_relevance(query, ticket_text(t))]
        if relevant:
            return "\n\n".join(ticket_text(t) for t in relevant)
        query = rewrite_query(query)          # retry with a better query
        print(f"   ↻ No relevant docs; rewritten query: {query!r}")
    return "No relevant tickets found."

def get_ticket_by_id(ticket_id: str) -> str:
    tid = (ticket_id or "").upper().strip()
    if not tid.startswith("TICK-"):
        return "Error: ticket IDs look like TICK-001."
    for t in TICKETS:
        if t["ticket_id"] == tid:
            return ticket_text(t)
    return f"Ticket {tid} not found."

def search_by_category(category: str) -> str:
    matches = [t for t in TICKETS if t["category"].lower() == category.lower().strip()]
    if not matches:
        cats = sorted({t["category"] for t in TICKETS})
        return f"No tickets in '{category}'. Available: {', '.join(cats)}"
    return "\n".join(f"[{t['ticket_id']}] {t['title']} ({t['priority']})" for t in matches)

def get_ticket_statistics() -> str:
    from collections import Counter
    c = Counter(t["category"] for t in TICKETS)
    p = Counter(t["priority"] for t in TICKETS)
    return json.dumps({"total": len(TICKETS), "by_category": c, "by_priority": p}, indent=2)

TOOL_REGISTRY = {
    "search_similar_tickets": search_similar_tickets,
    "get_ticket_by_id": get_ticket_by_id,
    "search_by_category": search_by_category,
    "get_ticket_statistics": get_ticket_statistics,
}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "search_similar_tickets",
        "description": "Semantic search over past tickets. Use for troubleshooting / "
                       "'how to fix' / 'why is X happening' questions.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Problem description"},
            "priority": {"type": "string", "enum": ["Low", "Medium", "High", "Critical"],
                         "description": "Optional priority filter"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_ticket_by_id",
        "description": "Fetch one ticket when the user mentions an ID like TICK-001.",
        "parameters": {"type": "object", "properties": {
            "ticket_id": {"type": "string"}}, "required": ["ticket_id"]}}},
    {"type": "function", "function": {
        "name": "search_by_category",
        "description": "List all tickets in a category (Authentication, Payment, Database, Mobile).",
        "parameters": {"type": "object", "properties": {
            "category": {"type": "string"}}, "required": ["category"]}}},
    {"type": "function", "function": {
        "name": "get_ticket_statistics",
        "description": "Counts / overview of tickets by category and priority.",
        "parameters": {"type": "object", "properties": {}}}},
]

SYSTEM_PROMPT = """You are a support-desk assistant with tools over a ticket database.
- Decide which tool(s) to call; you may call several, across multiple steps.
- Break complex questions into sub-steps.
- Ground every claim in tool output and cite ticket IDs.
- If tools return nothing useful, say so instead of guessing."""

# ---------------------------------------------------------------------------
# 5. The agent loop (ReAct via native tool-calling) + memory
# ---------------------------------------------------------------------------
class AgenticRAG:
    def __init__(self, max_steps=6, memory_turns=4):
        self.max_steps = max_steps
        self.memory_turns = memory_turns
        self.history = []                      # [{"role":..., "content":...}]

    def ask(self, query: str) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    *self.history[-2 * self.memory_turns:],
                    {"role": "user", "content": query}]

        for step in range(1, self.max_steps + 1):
            resp = client.chat.completions.create(
                model=CHAT_MODEL, temperature=0,
                messages=messages, tools=TOOL_SCHEMAS, tool_choice="auto")
            msg = resp.choices[0].message
            messages.append(msg)

            if not msg.tool_calls:             # agent decided it's done
                answer = msg.content
                self.history += [{"role": "user", "content": query},
                                 {"role": "assistant", "content": answer}]
                return answer

            for call in msg.tool_calls:        # Act → Observe
                name = call.function.name
                args = json.loads(call.function.arguments or "{}")
                print(f"[step {step}] 🔧 {name}({args})")
                try:
                    result = TOOL_REGISTRY[name](**args)
                except Exception as e:
                    result = f"Tool error: {e}"
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": result})

        return "Stopped: reached max reasoning steps without a final answer."


if __name__ == "__main__":
    agent = AgenticRAG()
    for q in [
        "How do I fix users not being able to log in?",           # semantic search
        "Show me ticket TICK-003",                                 # ID lookup
        "How many tickets per category, and what's the fix for the critical payment one?",  # multi-step
        "What was the resolution of the first one you mentioned?", # uses memory
    ]:
        print("\n" + "=" * 70 + f"\n❓ {q}")
        print("\n💬", agent.ask(q))