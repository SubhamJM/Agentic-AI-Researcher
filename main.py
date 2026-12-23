import logging
import streamlit as st
from graph.graph import graph
from graph.state import create_initial_state
from utils.reporting import citation_numbers, citation_link, format_report, plain_markdown


def run_research(topic, max_iterations):
    status = st.status("Planning research...", expanded=True)
    response = None

    try:
        for mode, chunk in graph.stream(
            create_initial_state(topic, max_iterations),
            config={"max_concurrency": 3},
            stream_mode=["updates", "values"]
        ):
            if mode == "values":
                response = chunk
                continue

            for node, update in chunk.items():
                if node == "generate_queries":
                    status.update(label="Researchers searching in parallel...")
                    status.write("Research plan generated")
                    for query in update["queries"]:
                        status.text(query)
                elif node == "search_queries":
                    for query, result in update["results"].items():
                        status.text(f"{query}: {result}")
                elif node == "generate_summary":
                    status.write("Draft report generated. Evaluating claims...")
                    status.update(label="Reviewing evidence...")
                elif node == "check_completion":
                    iteration = update["iteration"]
                    status.write(f"Research round {iteration} of {max_iterations} reviewed.")
                    if not update["is_complete"] and iteration < max_iterations:
                        status.update(label="Planning follow-up research...")

        if response is None or response["report"] is None:
            raise RuntimeError("Research did not produce a report.")
    except Exception:
        logging.exception("Research workflow failed")
        status.update(label="Research failed", state="error")
        st.error("Research stopped. Check the model configuration, API credentials and terminal logs.")
        return None

    status.update(label="Research report ready", state="complete", expanded=False)
    return response


def display_report(response):
    report = response["report"]
    evidence = response["evidence"]
    sources = response["sources"]
    cited_ids = citation_numbers(response)

    st.header("Research Report")
    st.markdown(plain_markdown(response["topic"]))
    columns = st.columns(3)
    columns[0].metric("Research rounds", response["iteration"])
    columns[1].metric("Sources collected", len(sources))
    columns[2].metric("Reviewed claims", len(report.executive_summary) + len(report.findings))

    if not response["is_complete"]:
        st.warning("The research iteration limit was reached. Some questions remain unresolved.")

    st.download_button(
        "Download Markdown report",
        data=format_report(response),
        file_name="research-report.md",
        mime="text/markdown",
        on_click="ignore"
    )

    for heading, claims in [("Executive Summary", report.executive_summary), ("Findings", report.findings)]:
        st.subheader(heading)
        if not claims:
            st.write("No claims passed evidence review in this section.")
        for claim in claims:
            st.markdown(plain_markdown(claim.text))
            links = [citation_link(response, evidence_id, cited_ids[evidence_id]) for evidence_id in claim.evidence_ids]
            st.markdown(" · ".join(links))

    if report.open_questions:
        st.subheader("Open Questions")
        for question in report.open_questions:
            st.markdown(f"- {plain_markdown(question)}")

    if cited_ids:
        st.subheader("Cited Evidence")
        for evidence_id, number in cited_ids.items():
            item = evidence[evidence_id]
            source = sources[item.source_url]
            with st.expander(f"{number}. {plain_markdown(source.title)}"):
                st.link_button("Original source", source.url)
                st.caption(item.retrieval_method.replace("_", " "))
                st.markdown(plain_markdown(item.text))

st.set_page_config(page_title="Agentic AI Researcher", layout="wide")
st.title("Agentic AI Researcher")
st.caption("Research a question with parallel web searches, evidence review and cited findings.")

with st.form("research_form"):
    topic = st.text_area("Research question", placeholder="How could quantum computing impact cybersecurity?")
    max_iterations = st.slider("Maximum research rounds", min_value=1, max_value=3, value=3)
    submitted = st.form_submit_button("Start Research", type="primary")

if submitted:
    if topic.strip():
        response = run_research(topic.strip(), max_iterations)
        if response is not None:
            st.session_state["research_result"] = response
        elif "research_result" in st.session_state:
            st.info("Showing your previous completed report.")
    else:
        st.error("Please enter a research topic to start.")

if "research_result" in st.session_state:
    display_report(st.session_state["research_result"])
