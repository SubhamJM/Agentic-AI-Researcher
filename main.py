{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "5f9ef70a",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "True"
      ]
     },
     "execution_count": 1,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "from langgraph.graph import StateGraph, START, END\n",
    "from langchain_google_genai import ChatGoogleGenerativeAI\n",
    "from dotenv import load_dotenv\n",
    "from typing import List, Dict, Any, TypedDict, Annotated\n",
    "from pydantic import BaseModel, Field\n",
    "from tavily import TavilyClient\n",
    "import os\n",
    "\n",
    "load_dotenv()  # Load environment variables from .env file"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "7111ce5c",
   "metadata": {},
   "outputs": [],
   "source": [
    "# defining the state of the graph\n",
    "class ResearchState(TypedDict):\n",
    "    topic: Annotated[str, Field(..., description=\"The research topic to be explored\")]\n",
    "    queries: Annotated[List[str], Field(..., description=\"List of queries generated from the topic and summary\")]\n",
    "    results: Annotated[Dict[str, str], Field(..., description=\"Dictionary to store the results of the queries\")]\n",
    "    summary: Annotated[str, Field(\"\", description=\"Summary of the research findings till now\")]\n",
    "    iteration: Annotated[int, Field(0, description=\"The current iteration of the research process\")]\n",
    "    is_complete: Annotated[bool, Field(False, description=\"Flag to indicate if the research process is complete\")]"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "a4fcdeaa",
   "metadata": {},
   "outputs": [],
   "source": [
    "# defining the llm to generate queries from the topic and the summary till now\n",
    "llm1 = ChatGoogleGenerativeAI(model=\"gemini-2.5-flash\", temperature=0.8, max_output_tokens=1024)\n",
    "\n",
    "# defining the structured output for llm1\n",
    "class QueryOutput(BaseModel):\n",
    "    queries: List[str] = Field(..., description=\"List of queries generated from the topic and summary\")\n",
    "\n",
    "llm1_with_structured_output = llm1.with_structured_output(QueryOutput)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "id": "945e10fb",
   "metadata": {},
   "outputs": [],
   "source": [
    "# defining the 2nd llm to generate summary from the results of the queries\n",
    "llm2 = ChatGoogleGenerativeAI(model=\"gemini-3.1-flash-lite\")\n",
    "\n",
    "class SummaryOutput(BaseModel):\n",
    "    summary: str = Field(..., description=\"Summary generated from the results of the queries\")\n",
    "\n",
    "llm2_with_structured_output = llm2.with_structured_output(SummaryOutput)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "4f9bad51",
   "metadata": {},
   "outputs": [],
   "source": [
    "# defining a 3rd llm to determine if the research process is complete based on the summary and results\n",
    "llm3 = ChatGoogleGenerativeAI(model=\"gemini-3.1-flash-lite\")\n",
    "\n",
    "class CompletionOutput(BaseModel):\n",
    "    is_complete: bool = Field(..., description=\"Flag to indicate if the research process is complete\")\n",
    "    missing_aspects: List[str] = Field(..., description=\"List of all the aspects that are missing in the research if the reserach is incomplete\")\n",
    "llm3_with_structured_output = llm3.with_structured_output(CompletionOutput)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 6,
   "id": "ebdd432c",
   "metadata": {},
   "outputs": [],
   "source": [
    "# defining all of the node functionalities for the graph\n",
    "\n",
    "tc = TavilyClient(api_key=os.getenv(\"TAVILY_API_KEY\"))\n",
    "def format_search_results(response: Dict[str, Any]) -> str:\n",
    "    formatted_results = []\n",
    "    for i, result in enumerate(response[\"results\"], start=1):\n",
    "        formatted_results.append(f\"[{i}]: {result['title']}\\nURL: {result['url']}\\nContent: {result['content']}\\nScore: {result['score']}\\n\")\n",
    "\n",
    "    return \"\\n\".join(formatted_results)\n",
    "\n",
    "def generate_queries(state: ResearchState) -> ResearchState:\n",
    "    topic = state.get(\"topic\", \"There was an error in getting the topic\")\n",
    "    summary = state.get(\"summary\", \"\")\n",
    "\n",
    "    prompt = f\"\"\"Topic: {topic}\n",
    "    Summary so far: {summary}\n",
    "    Already searched: {list(state.get('results', {}).keys())}\n",
    "    Generate 1-3 NEW queries that address gaps not yet covered.\"\"\"\n",
    "    response = llm1_with_structured_output.invoke(prompt)\n",
    "\n",
    "    return {**state, \"queries\": response.queries}\n",
    "\n",
    "\n",
    "def search_queries(state: ResearchState) -> ResearchState:\n",
    "    queries = state.get(\"queries\", [])\n",
    "    results = dict(state[\"results\"])  # Copy existing results to avoid overwriting\n",
    "\n",
    "    for query in queries:\n",
    "        try:\n",
    "            response = tc.search(query=query, max_results=3)\n",
    "            results[query] = format_search_results(response)\n",
    "        except Exception as e:\n",
    "            results[query] = f\"[Search failed: {e}]\"\n",
    "        \n",
    "    return {**state, \"results\": results}\n",
    "\n",
    "def generate_summary(state: ResearchState) -> ResearchState:\n",
    "    results = state.get(\"results\", {})\n",
    "    prev_summary = state.get(\"summary\", \"\")\n",
    "    combined_results = \"\\n\".join([f\"Query: {query}\\nResults:\\n{result}\" for query, result in results.items()])\n",
    "\n",
    "    prompt = f\"Generate a summary of the research findings based on the following results:\\n{combined_results}, and the previous summary: {prev_summary}. Ensure that the summary is concise, coherent, and captures the key insights from the results.\"\n",
    "    response = llm2_with_structured_output.invoke(prompt)\n",
    "\n",
    "    return {**state, \"summary\": response.summary}\n",
    "\n",
    "def check_completion(state: ResearchState) -> ResearchState:\n",
    "    summary = state.get(\"summary\", \"\")\n",
    "    topic = state.get(\"topic\", \"There was an error in getting the topic\")\n",
    "\n",
    "    prompt = f\"Based on the following topic given by the user: '{topic}' and the current summary generated to now: '{summary}', determine if the research process is complete. If it is complete, return True; otherwise, return False.\"\n",
    "    response = llm3_with_structured_output.invoke(prompt)\n",
    "\n",
    "    return {**state, \"is_complete\": response.is_complete, \"iteration\": state.get(\"iteration\", 0) + 1}\n",
    "\n",
    "def route_after_reflection(state: ResearchState) -> str:\n",
    "    if state.get(\"is_complete\", False) or state.get(\"iteration\", 0) >= 3:\n",
    "        return \"complete\"\n",
    "    else:\n",
    "        return \"continue\""
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 7,
   "id": "c7acddd9",
   "metadata": {},
   "outputs": [],
   "source": [
    "builder = StateGraph(ResearchState)\n",
    "\n",
    "builder.add_node(\"generate_queries\", generate_queries)\n",
    "builder.add_node(\"search_queries\", search_queries)\n",
    "builder.add_node(\"generate_summary\", generate_summary)\n",
    "builder.add_node(\"check_completion\", check_completion)\n",
    "\n",
    "builder.add_edge(START, \"generate_queries\")\n",
    "builder.add_edge(\"generate_queries\", \"search_queries\")\n",
    "builder.add_edge(\"search_queries\", \"generate_summary\")\n",
    "builder.add_edge(\"generate_summary\", \"check_completion\")\n",
    "\n",
    "builder.add_conditional_edges(\"check_completion\",\n",
    "                              route_after_reflection,\n",
    "                              {\"complete\": END, \"continue\": \"generate_queries\"})\n",
    "\n",
    "graph = builder.compile()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 8,
   "id": "c0e1aedb",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "image/png": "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",
      "text/plain": [
       "<langgraph.graph.state.CompiledStateGraph object at 0x7f8a8bf3e7b0>"
      ]
     },
     "execution_count": 8,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "graph"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 9,
   "id": "538bfc86",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "'response = graph.invoke({\\n    \"topic\": \"What is a bell curve? how is it related to statistics and probability? Who proposed the bell curve? What are the applications of bell curve in real life?\",\\n    \"queries\": [],\\n    \"results\": {},\\n    \"summary\": \"\",\\n    \"iteration\": 0,\\n    \"is_complete\": False\\n})'"
      ]
     },
     "execution_count": 9,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "'''response = graph.invoke({\n",
    "    \"topic\": \"What is a bell curve? how is it related to statistics and probability? Who proposed the bell curve? What are the applications of bell curve in real life?\",\n",
    "    \"queries\": [],\n",
    "    \"results\": {},\n",
    "    \"summary\": \"\",\n",
    "    \"iteration\": 0,\n",
    "    \"is_complete\": False\n",
    "})'''"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 10,
   "id": "cacbc3bf",
   "metadata": {},
   "outputs": [
    {
     "ename": "NameError",
     "evalue": "name 'response' is not defined",
     "output_type": "error",
     "traceback": [
      "\u001b[31m---------------------------------------------------------------------------\u001b[39m",
      "\u001b[31mNameError\u001b[39m                                 Traceback (most recent call last)",
      "\u001b[36mCell\u001b[39m\u001b[36m \u001b[39m\u001b[32mIn[10]\u001b[39m\u001b[32m, line 1\u001b[39m\n\u001b[32m----> \u001b[39m\u001b[32m1\u001b[39m response\n",
      "\u001b[31mNameError\u001b[39m: name 'response' is not defined"
     ]
    }
   ],
   "source": [
    "response"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "1b8cdfc6",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "('A bell curve, or normal distribution, is a symmetric statistical graph where '\n",
      " 'data points cluster around a central mean, with frequency tapering off '\n",
      " 'toward the tails. Originally developed by mathematicians like Abraham De '\n",
      " 'Moivre and Carl Friedrich Gauss, the distribution is foundational to '\n",
      " 'statistics because it represents the natural tendency of many continuous '\n",
      " 'variables to follow a predictable pattern. It underpins key concepts such as '\n",
      " 'the Central Limit Theorem, hypothesis testing, and standard deviation. '\n",
      " 'Practically, the bell curve is used across various fields, including '\n",
      " 'medicine for tracking health vitals, finance for market analysis, and '\n",
      " 'education for grading or assessment, though its application in intelligence '\n",
      " 'testing remains a subject of significant social and academic debate.')\n"
     ]
    }
   ],
   "source": [
    "from pprint import pprint\n",
    "pprint(response[\"summary\"])"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Langgraph_Researcher (3.14.6)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.14.6"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
