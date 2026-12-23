import streamlit as st
from urllib.parse import quote
from graph.graph import graph
from graph.state import create_initial_state


def display_report(response):
    report = response["report"]
    evidence = response["evidence"]
    sources = response["sources"]
    cited_ids = {}

    if not response["is_complete"]:
        st.warning("The research iteration limit was reached. Some questions remain unresolved.")

    for heading, claims in [("Executive Summary", report.executive_summary), ("Findings", report.findings)]:
        st.subheader(heading)
        if not claims:
            st.write("No claims passed evidence review in this section.")
        for claim in claims:
            st.text(claim.text)
            links = []
            for evidence_id in claim.evidence_ids:
                number = cited_ids.setdefault(evidence_id, len(cited_ids) + 1)
                url = quote(sources[evidence[evidence_id].source_url].url, safe=":/?&=%#[]@!$'()*+,;~")
                links.append(f"[Source {number}](<{url}>)")
            st.markdown(" · ".join(links))

    if report.open_questions:
        st.subheader("Open Questions")
        for question in report.open_questions:
            st.text(question)

    if cited_ids:
        st.subheader("Cited Evidence")
        for evidence_id, number in cited_ids.items():
            item = evidence[evidence_id]
            source = sources[item.source_url]
            with st.expander(f"{number}. {source.title}"):
                st.link_button("Original source", source.url)
                st.caption(item.retrieval_method.replace("_", " "))
                st.text(item.text)

st.title("Research Assistant")
st.write("Welcome to the Research Assistant! This tool helps you explore research topics by generating queries, summarizing findings, and giving citations to the findings.")

topic = st.text_input("Enter the research topic:")
if st.button("Start Research"):
    if topic:
        research_state = create_initial_state(topic)
        st.write(f"Starting research on: {topic}")
        response = graph.invoke(research_state, config={"max_concurrency": 3})
        display_report(response)
    else:
        st.error("Please enter a research topic to start.")
