from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import List, Dict, Any, TypedDict, Annotated
from pydantic import BaseModel, Field
from tavily import TavilyClient
import os

load_dotenv()  # Load environment variables from .env file

# defining the state of the graph
class ResearchState(TypedDict):
    topic: Annotated[str, Field(..., description="The research topic to be explored")]
    missing_aspects: Annotated[List[str], Field(..., description="List of missing aspects or questions to be addressed in the research")]
    queries: Annotated[List[str], Field(..., description="List of queries generated from the topic and summary")]
    results: Annotated[Dict[str, str], Field(..., description="Dictionary to store the results of the queries")]
    citations: Annotated[Dict[str, str], Field(..., description="Dictionary to store the citations or references found during the research process")]
    summary: Annotated[str, Field("", description="Summary of the research findings till now")]
    iteration: Annotated[int, Field(0, description="The current iteration of the research process")]
    is_complete: Annotated[bool, Field(False, description="Flag to indicate if the research process is complete")]



# defining the llm to generate queries from the topic and the summary till now
llm1 = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.8)

# defining the structured output for llm1
class QueryOutput(BaseModel):
    queries: List[str] = Field(..., description="List of queries generated from the topic and summary")

llm1_with_structured_output = llm1.with_structured_output(QueryOutput)

# defining the 2nd llm to generate summary from the results of the queries
llm2 = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

class SummaryOutput(BaseModel):
    summary: str = Field(..., description="Summary generated from the results of the queries")

llm2_with_structured_output = llm2.with_structured_output(SummaryOutput)

# defining a 3rd llm to determine if the research process is complete based on the summary and results
llm3 = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

class CompletionOutput(BaseModel):
    is_complete: bool = Field(..., description="Flag to indicate if the research process is complete")
    missing_aspects: List[str] = Field(..., description="List of all the aspects that are missing in the research if the reserach is incomplete")

llm3_with_structured_output = llm3.with_structured_output(CompletionOutput)



# defining all of the node functionalities for the graph

tc = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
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

def generate_queries(state: ResearchState) -> ResearchState:
    topic = state.get("topic", "There was an error in getting the topic")
    summary = state.get("summary", "")

    prompt = f"""Topic: {topic}
    Summary so far: {summary}
    Already searched: {list(state.get('results', {}).keys())}
    Missing aspects: '{state.get('missing_aspects', [])}', if empty then it is the first iteration of the research process.
    Generate 1-3 NEW queries that address gaps not yet covered."""
    response = llm1_with_structured_output.invoke(prompt)

    return {**state, "queries": response.queries}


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

def generate_summary(state: ResearchState) -> ResearchState:
    results = state.get("results", {})
    prev_summary = state.get("summary", "")
    combined_results = "\n".join([f"Query: {query}\nResults:\n{result}" for query, result in results.items()])

    prompt = f"Generate a accumulation of the research findings based on the following results:\n{combined_results}, and the previous accumulation: {prev_summary}. Ensure that the accumulation is coherent, and captures the key insights from the results."
    response = llm2_with_structured_output.invoke(prompt)

    return {**state, "summary": response.summary}

def check_completion(state: ResearchState) -> ResearchState:
    summary = state.get("summary", "")
    topic = state.get("topic", "There was an error in getting the topic")

    prompt = f"Based on the following topic given by the user: '{topic}' and the current summary generated to now: '{summary}', determine if the research process is complete. If it is complete, return True; otherwise, return False."
    response = llm3_with_structured_output.invoke(prompt)

    return {**state, "is_complete": response.is_complete, "iteration": state.get("iteration", 0) + 1, "missing_aspects": response.missing_aspects}

def route_after_reflection(state: ResearchState) -> str:
    if state.get("is_complete", False) or state.get("iteration", 0) >= 3:
        return "complete"
    else:
        return "continue"
    


builder = StateGraph(ResearchState)

builder.add_node("generate_queries", generate_queries)
builder.add_node("search_queries", search_queries)
builder.add_node("generate_summary", generate_summary)
builder.add_node("check_completion", check_completion)

builder.add_edge(START, "generate_queries")
builder.add_edge("generate_queries", "search_queries")
builder.add_edge("search_queries", "generate_summary")
builder.add_edge("generate_summary", "check_completion")

builder.add_conditional_edges("check_completion",
                              route_after_reflection,
                              {"complete": END, "continue": "generate_queries"})

graph = builder.compile()