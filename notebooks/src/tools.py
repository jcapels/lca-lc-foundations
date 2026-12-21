from langchain.tools import tool
from typing import Dict, Any
from tavily import TavilyClient

@tool
def web_search(query: str) -> Dict[str, Any]:

    """Search the web for information"""

    tavily_client = TavilyClient()
    return tavily_client.search(query)