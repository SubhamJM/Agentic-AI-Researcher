from graph.state import ResearcherState
from graph.schemas import Source, Evidence
from utils.search import search_web, extract_content
from utils.citations import normalize_url, generate_evidence_id


def search_queries(state: ResearcherState) -> dict:
    query = state["query"]

    try:
        response = search_web(query)
    except Exception as e:
        return {"results": {query: f"[Search failed: {e}]"}}

    pages = {}
    for result in response.get("results", []):
        url = normalize_url(result.get("url") or "")
        if url:
            pages[url] = result

    extracted = {}
    if pages:
        try:
            response = extract_content([page["url"] for page in pages.values()], query)
            extracted = {
                normalize_url(page["url"]): page.get("raw_content") or ""
                for page in response.get("results", [])
            }
        except Exception:
            pass

    sources = {}
    evidence = {}
    for url, page in pages.items():
        text = extracted.get(url, "").strip()
        method = "extract"
        if not text:
            text = (page.get("content") or "").strip()
            method = "search_snippet"
        if not text:
            continue

        text = text[:3000]
        source = Source(url=url, title=page.get("title") or url)
        evidence_id = generate_evidence_id(url, text)
        sources[url] = source
        evidence[evidence_id] = Evidence(
            id=evidence_id,
            source_url=url,
            text=text,
            query=query,
            retrieval_method=method
        )

    return {
        "results": {query: f"Collected {len(evidence)} evidence excerpts"},
        "sources": sources,
        "evidence": evidence
    }
