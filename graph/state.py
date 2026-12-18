from typing import Annotated, TypedDict


def merge_dicts(left: dict, right: dict) -> dict:
    return {**left, **right}

class ResearchState(TypedDict):
    topic: str
    missing_aspects: list[str]
    queries: list[str]
    results: Annotated[dict[str, str], merge_dicts]
    citations: Annotated[dict[str, str], merge_dicts]
    summary: str
    iteration: int
    is_complete: bool


class ResearcherState(TypedDict):
    query: str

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
