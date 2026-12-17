from typing import Dict, Any


def format_search_results(response: Dict[str, Any]):
    formatted_results = []
    citations = {}
    for result in response.get("results", []):
        title = result.get("title", "No title")
        content = result.get("content", "No content")
        url = result.get("url", "No URL")
        formatted_results.append(f"Title: {title}\nContent: {content}\nURL: {url}\n")
        citations[title] = url  # Store the citation with title as key and URL as value
    return ["\n".join(formatted_results), citations]
