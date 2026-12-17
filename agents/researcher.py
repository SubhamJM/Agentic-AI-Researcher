from graph.state import ResearchState
from utils.search import tc
from utils.citations import format_search_results


def search_queries(state: ResearchState) -> ResearchState:
    queries = state.get("queries", [])
    results = dict(state["results"])  # Copy existing results to avoid overwriting
    citations = dict(state["citations"])  # Copy existing citations to avoid overwriting

    for query in queries:
        try:
            response = tc.search(query=query, max_results=3)
            formatted_results, query_citations = format_search_results(response)
            results[query] = formatted_results
            citations.update(query_citations)
        except Exception as e:
            results[query] = f"[Search failed: {e}]"

    return {**state, "results": results, "citations": citations}
