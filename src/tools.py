# src/tools.py
import sys
from langchain_community.tools import DuckDuckGoSearchResults
from src.exception import CustomException
from src.logger import logger

ddg_search = DuckDuckGoSearchResults(num_results=5)


def web_search(query: str) -> str:
    """Executes a live DuckDuckGo search with step-by-step logging and fault tolerance."""
    logger.info(f"[Tools] Starting DuckDuckGo search for query: '{query}'")
    try:
        results = ddg_search.invoke(query)
        logger.info(f"[Tools] DuckDuckGo search completed (chars={len(str(results))})")
        return results if results else "No search results found."
    except Exception as e:
        err = CustomException(e, sys)
        logger.warning(f"[Tools] Falling back to model knowledge due to search error: {err}")
        return "Search unavailable. Relying on internal model knowledge."