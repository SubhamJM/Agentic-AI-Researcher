from graph.state import ResearchState
from utils.llms import llm3_with_structured_output


def check_completion(state: ResearchState) -> dict:
    summary = state.get("summary", "")
    topic = state.get("topic", "There was an error in getting the topic")

    prompt = f"Based on the following topic given by the user: '{topic}' and the current summary generated to now: '{summary}', determine if the research process is complete. If it is complete, return True; otherwise, return False."
    response = llm3_with_structured_output.invoke(prompt)

    return {
        "is_complete": response.is_complete,
        "iteration": state.get("iteration", 0) + 1,
        "missing_aspects": response.missing_aspects
    }
