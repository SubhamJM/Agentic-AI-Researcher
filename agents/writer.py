from graph.state import ResearchState
from utils.llms import llm2_with_structured_output


def generate_summary(state: ResearchState) -> ResearchState:
    results = state.get("results", {})
    prev_summary = state.get("summary", "")
    combined_results = "\n".join([f"Query: {query}\nResults:\n{result}" for query, result in results.items()])

    prompt = f"Generate a accumulation of the research findings based on the following results:\n{combined_results}, and the previous accumulation: {prev_summary}. Ensure that the accumulation is coherent, and captures the key insights from the results."
    response = llm2_with_structured_output.invoke(prompt)

    return {**state, "summary": response.summary}
