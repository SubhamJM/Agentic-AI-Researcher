import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

tc = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
