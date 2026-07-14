import streamlit as st
from graph.graph import graph
from pprint import pprint

st.title("Research Assistant")
st.write("Welcome to the Research Assistant! This tool helps you explore research topics by generating queries, summarizing findings, and giving citations to the findings.")

topic = st.text_input("Enter the research topic:")
if st.button("Start Research"):
    if topic:
        research_state = {
            "topic": topic,
            "missing_aspects": [],
            "queries": [],
            "results": {},
            "citations": {},
            "summary": "",
            "iteration": 0,
            "is_complete": False
        }
        st.write(f"Starting research on: {topic}")
        response = graph.invoke(research_state)
        st.write("Final Summary:")
        st.write(response.get("summary", "No summary generated."))
        st.write("Citations:")
        citations = response.get("citations", {})
        if citations:
            for query, citation in citations.items():
                st.write(f"Query: {query} - Citation: {citation}")
        pprint(response)
    else:
        st.error("Please enter a research topic to start.")

    