import streamlit as st
from graph.graph import graph
from graph.state import create_initial_state
from pprint import pprint

st.title("Research Assistant")
st.write("Welcome to the Research Assistant! This tool helps you explore research topics by generating queries, summarizing findings, and giving citations to the findings.")

topic = st.text_input("Enter the research topic:")
if st.button("Start Research"):
    if topic:
        research_state = create_initial_state(topic)
        st.write(f"Starting research on: {topic}")
        response = graph.invoke(research_state, config={"max_concurrency": 3})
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
