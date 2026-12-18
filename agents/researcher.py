from graph.state import ResearcherState
from utils.search import tc
from utils.citations import format_search_results


def search_queries(state: ResearcherState) -> dict:
    query = state["query"]

    try:
        response = tc.search(query=query, max_results=3)
        formatted_results, citations = format_search_results(response)
        return {"results": {query: formatted_results}, "citations": citations}
    except Exception as e:
        return {"results": {query: f"[Search failed: {e}]"}}
