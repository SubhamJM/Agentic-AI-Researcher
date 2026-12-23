import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

tc = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


def search_web(query: str):
    return tc.search(query=query, max_results=3)


def extract_content(urls: list[str], query: str):
    return tc.extract(urls=urls, query=query, chunks_per_source=2)
