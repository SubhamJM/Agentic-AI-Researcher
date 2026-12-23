from typing import Annotated, TypedDict
from graph.schemas import Source, Evidence, ReportOutput


def merge_dicts(left: dict, right: dict) -> dict:
    return {**left, **right}

class ResearchState(TypedDict):
    topic: str
    missing_aspects: list[str]
    queries: list[str]
    results: Annotated[dict[str, str], merge_dicts]
    sources: Annotated[dict[str, Source], merge_dicts]
    evidence: Annotated[dict[str, Evidence], merge_dicts]
    report: ReportOutput | None
    summary: str
    iteration: int
    max_iterations: int
    is_complete: bool


class ResearcherState(TypedDict):
    query: str

def create_initial_state(topic: str, max_iterations: int = 3) -> ResearchState:
    return {
        "topic": topic,
        "missing_aspects": [],
        "queries": [],
        "results": {},
        "sources": {},
        "evidence": {},
        "report": None,
        "summary": "",
        "iteration": 0,
        "max_iterations": max_iterations,
        "is_complete": False
    }
