from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from graph.state import ResearchState
from agents.planner import generate_queries
from agents.researcher import search_queries
from agents.writer import generate_summary
from agents.judge import check_completion


def dispatch_researchers(state: ResearchState):
    queries = list(dict.fromkeys(state["queries"]))[:3]

    if not queries:
        return "generate_summary"

    return [Send("search_queries", {"query": query}) for query in queries]


def route_after_reflection(state: ResearchState) -> str:
    if state.get("is_complete", False) or state.get("iteration", 0) >= state.get("max_iterations", 3):
        return "complete"
    else:
        return "continue"


builder = StateGraph(ResearchState)

builder.add_node("generate_queries", generate_queries)
builder.add_node("search_queries", search_queries)
builder.add_node("generate_summary", generate_summary)
builder.add_node("check_completion", check_completion)

builder.add_edge(START, "generate_queries")
builder.add_conditional_edges(
    "generate_queries",
    dispatch_researchers,
    ["search_queries", "generate_summary"]
)
builder.add_edge("search_queries", "generate_summary")
builder.add_edge("generate_summary", "check_completion")

builder.add_conditional_edges("check_completion",
                              route_after_reflection,
                              {"complete": END, "continue": "generate_queries"})

graph = builder.compile(name="Agentic AI Researcher")
