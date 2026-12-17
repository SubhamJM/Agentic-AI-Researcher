from typing import TypedDict

class ResearchState(TypedDict):
    topic: str
    missing_aspects: list[str]
    queries: list[str]
    results: dict[str, str]
    citations: dict[str, str]
    summary: str
    iteration: int
    is_complete: bool

def create_initial_state(topic: str) -> ResearchState:
    return {
        "topic": topic,
        "missing_aspects": [],
        "queries": [],
        "results": {},
        "citations": {},
        "summary": "",
        "iteration": 0,
        "is_complete": False
    }
