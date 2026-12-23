from graph.state import ResearchState
from utils.llms import llm1_with_structured_output


def generate_queries(state: ResearchState) -> dict:
    topic = state.get("topic", "There was an error in getting the topic")
    summary = state.get("summary", "")

    prompt = f"""Topic: {topic}
    Summary so far: {summary}
    Already searched: {list(state.get('results', {}).keys())}
    Missing aspects: '{state.get('missing_aspects', [])}', if empty then it is the first iteration of the research process.
    Generate 1-3 NEW queries that address gaps not yet covered.
    Prioritize targeted follow-up queries and evidence gaps identified by the reviewer."""
    response = llm1_with_structured_output.invoke(prompt)

    return {"queries": response.queries}
