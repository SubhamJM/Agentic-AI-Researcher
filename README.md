# Agentic AI Researcher

An autonomous, multi-agent deep research assistant that transforms natural-language questions into structured, evidence-grounded reports with verifiable citations. Built with Python, LangGraph, Tavily and Streamlit, the project combines parallel web research, retrieval-augmented generation (RAG), LLM-as-a-Judge evaluation and iterative refinement.

> **Development status:** The core research workflow, parallel web search and extraction, structured reports, claim-level citation validation, LLM-as-a-Judge, feedback-driven refinement, configurable local inference, LangSmith tracing, live research progress and Markdown export are implemented. Research quality evaluation is the remaining planned feature.

## Features

- **Autonomous research planning** — decomposes broad questions into focused research tasks.
- **Parallel research agents** — dynamically dispatches independent web research workers using LangGraph's `Send` API.
- **Web-based RAG** — retrieves relevant information through Tavily Search and extracts supporting evidence from webpages.
- **Structured research reports** — synthesizes evidence into executive summaries, key findings, source references and open questions.
- **Claim-level citations** — links factual claims to evidence excerpts and their original URLs.
- **LLM-as-a-Judge** — evaluates claims against cited evidence and identifies unsupported or contradictory findings.
- **Agentic feedback loop** — performs targeted follow-up research and refines findings within a bounded number of iterations.
- **Local LLM inference** — supports Qwen models through Ollama, with configurable model selection.
- **LangSmith observability** — traces agent execution, parallel branches, token usage, latency and evaluation outcomes.
- **Interactive Streamlit interface** — displays research progress, findings, citations and downloadable Markdown reports.

## Architecture

```mermaid
flowchart TD
    A[User Research Question] --> B[Planner Agent]
    B --> C1[Researcher 1]
    B --> C2[Researcher 2]
    B --> C3[Researcher 3]
    C1 --> D[Aggregate and Deduplicate Evidence]
    C2 --> D
    C3 --> D
    D --> E[Writer Agent]
    E --> F[Judge Agent]
    F -->|Further Research Needed| G[Targeted Research and Revision]
    G --> F
    F -->|Review Complete or Iteration Limit| H[Final Report with Citations]
    H --> I[Streamlit Dashboard]
```

### Research workflow

1. **Plan** — The Planner Agent identifies research subtopics and generates targeted search queries.
2. **Retrieve** — Parallel researchers use Tavily to discover relevant sources and collect evidence.
3. **Aggregate** — LangGraph reducers merge branch results. Retrieved sources and excerpts are deduplicated and assigned identifiers.
4. **Synthesize** — The Writer Agent generates a structured report with references to collected evidence.
5. **Evaluate** — The Judge Agent checks research coverage and classifies claims according to the support provided by their cited evidence.
6. **Refine** — Conditional routing sends judge feedback to the planner and writer for focused follow-up research and revision. The workflow reviews each new draft and stops after at most three research iterations.
7. **Publish** — The final report presents supported findings, original source links and unresolved research gaps.

LangSmith provides visibility into the orchestration throughout these stages. LangGraph maintains the shared research state in memory, and Streamlit invokes the workflow directly.

## Technology stack

| Technology | Purpose |
| --- | --- |
| Python | Application and agent logic |
| LangGraph | Stateful orchestration, parallel execution and conditional routing |
| LangChain | LLM integrations and structured output handling |
| Google Gemini / Qwen | Language models for planning, synthesis and evaluation |
| Ollama | Local Qwen inference |
| Tavily | Web search and content extraction |
| Pydantic | Structured output schemas and data validation |
| LangSmith | Tracing, observability and evaluation |
| Streamlit | Interactive research interface |
| uv | Python dependency and environment management |

## Project structure

```text
Agentic-AI-Researcher/
├── main.py              # Streamlit application
├── agents/
│   ├── planner.py       # Research planning and query generation
│   ├── researcher.py    # Independent research workers
│   ├── writer.py        # Research synthesis
│   └── judge.py         # Research evaluation and feedback
├── graph/
│   ├── graph.py         # LangGraph workflow and routing
│   ├── state.py         # Shared state and reducers
│   └── schemas.py       # Pydantic output models
├── utils/
│   ├── llms.py          # LLM configuration
│   ├── search.py        # Tavily integration
│   └── citations.py     # Source and citation handling
├── prototype/          # Initial research workflow experiments
├── pyproject.toml
├── requirements.txt
├── uv.lock
└── README.md
```

## Getting started

### Prerequisites

- Python 3.14 or later, as specified in `pyproject.toml`.
- uv installed.
- Tavily API credentials.
- Ollama for local Qwen inference, or a Google API key for Gemini.

### Installation

```bash
git clone https://github.com/SubhamJM/Agentic-AI-Researcher.git
cd Agentic-AI-Researcher
uv sync
```

Copy the example configuration and fill in your Tavily API key.

```bash
cp .env.example .env
```

### Local Qwen inference

Install Ollama and download the configured model.

```bash
ollama pull qwen3.5:4b
```

Start `ollama serve` if the Ollama service is not already running. The relevant `.env` values are:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen3.5:4b
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CONTEXT_SIZE=32768
TAVILY_API_KEY=your_tavily_api_key
```

Set `OLLAMA_MODEL` to any installed model that supports structured outputs. To override a particular agent's model, set `PLANNER_MODEL`, `WRITER_MODEL` or `JUDGE_MODEL`.

### Gemini alternative

```dotenv
LLM_PROVIDER=gemini
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
```

### LangSmith observability (optional)

Create a LangSmith API key and configure the following values in `.env`.

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=agentic-ai-researcher
```

After a research run, open the corresponding [LangSmith](https://smith.langchain.com/) project to inspect the graph, parallel branches, LLM calls and structured judge responses. Tavily Search and Extract appear as individual tool spans, with latency and errors available for debugging. Model token usage is reported when provided by the inference provider.

Tracing is disabled in the example configuration. Enabling it sends research questions, retrieved evidence, prompts and outputs to LangSmith.

### Run the application

```bash
uv run streamlit run main.py
```

Open the Streamlit URL printed in the terminal, enter a research topic, choose a maximum of one to three research rounds and select **Start Research**. The dashboard shows live planning, search and review progress. The final report includes findings with clickable citations, open questions and cited evidence excerpts. Use **Download Markdown report** to save it locally. The completed report remains available while the browser session is active.

## Example research question

> How could quantum computing impact cybersecurity over the next decade?

The intended workflow investigates cryptographic vulnerabilities, post-quantum alternatives and adoption challenges in parallel. The writer combines the evidence into a report, and the judge checks the support for its claims before publication.

## Evaluation

The planned evaluation framework compares research runs with and without claim-level review using citation validity, claim support, research coverage, execution latency and token consumption. LangSmith traces will help inspect agent behavior and diagnose failures.

## Development roadmap

- [x] Modular agent architecture and structured LLM responses
- [x] LangGraph workflow with iterative research and conditional routing
- [x] Parallel web research with dynamic dispatch and state reducers
- [x] Basic Streamlit interface and source collection
- [x] Webpage extraction, source deduplication and claim-level citations
- [x] Structured report generation and citation reference validation
- [x] Claim-level LLM-as-a-Judge evaluation
- [x] Targeted follow-up research and claim refinement
- [x] Configurable Qwen and Ollama integration
- [x] LangSmith tracing and observability
- [x] Research progress display and Markdown report export
- [ ] Research quality evaluation and automated tests

## Project goals

This project explores practical agentic AI engineering through a lightweight Python application. Its focus is multi-agent task decomposition, parallel orchestration, evidence-grounded generation, LLM evaluation and feedback-driven research using an architecture that is easy to understand and extend.
