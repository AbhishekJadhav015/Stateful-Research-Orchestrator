# src/nodes.py
import os
import sys
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from src.exception import CustomException
from src.logger import logger
from src.state import ResearchState
from src.tools import web_search

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    logger.error("[Nodes] GEMINI_API_KEY is missing from environment variables.")

# src/nodes.py (lines 16-38)
primary_llm = ChatGoogleGenerativeAI(
    model="gemma-4-26b-a4b-it",
    temperature=0.2,
    api_key=api_key,
    timeout=60,
    max_retries=1,
)

fallback_flash = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0.2,
    api_key=api_key,
    timeout=60,
    max_retries=1,
)

fallback_gemma_31b = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    temperature=0.2,
    api_key=api_key,
    timeout=90,
    max_retries=1,
)

# Automatically fails over on 503 UNAVAILABLE or 429 rate-limit spikes
llm = primary_llm.with_fallbacks([fallback_flash, fallback_gemma_31b])
logger.info("[Nodes] Initialized LLM fallback chain: gemma-4-26b-a4b-it -> gemini-2.5-flash-lite -> gemma-4-31b-it")



def _extract_text(response) -> str:
    """Extracts plain text from AIMessage, handling Gemma 4 structured content block lists."""
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts).strip()
    return str(content)


def research_node(state: ResearchState) -> dict:
    """Fetches live web search results and synthesizes grounded research notes."""
    try:
        topic = state["topic"]
        logger.info(f"[Node: Researcher] Entered node for topic: '{topic}'")

        raw_search_results = web_search(f"{topic} architecture benefits use cases")

        prompt = f"""You are an expert technical researcher.
Analyze the live web search results below for the topic: '{topic}'.
Synthesize 4-5 detailed bullet points covering core architectural concepts,
benefits, and real-world industry use cases. Include source URLs where available.

Live Web Search Results:
{raw_search_results}
"""

        logger.info("[Node: Researcher] Invoking Gemma 4 for research synthesis...")
        response = llm.invoke([HumanMessage(content=prompt)])
        extracted = _extract_text(response)
        logger.info(f"[Node: Researcher] Completed synthesis (chars={len(extracted)})")

        return {"research_notes": [extracted]}
    except Exception as e:
        raise CustomException(e, sys)


def draft_node(state: ResearchState) -> dict:
    """Synthesizes accumulated research notes into a structured Markdown document."""
    try:
        topic = state["topic"]
        notes_list = state.get("research_notes", [])
        combined_notes = "\n\n".join(notes_list)
        revision_count = state.get("revision_count", 0)

        logger.info(f"[Node: Drafter] Entered node (notes_count={len(notes_list)})")

        prompt = f"""Write a professional, structured technical markdown document about '{topic}'.
Use the following research notes as your absolute foundation. Do not hallucinate outside these notes.
Preserve any source URLs from the notes in a References section at the end.

Research Notes:
{combined_notes}
"""

        logger.info("[Node: Drafter] Invoking Gemma 4 for draft generation...")
        response = llm.invoke([
            SystemMessage(content="You are a Senior Technical Writer."),
            HumanMessage(content=prompt),
        ])
        extracted = _extract_text(response)
        logger.info(f"[Node: Drafter] Draft generated successfully (chars={len(extracted)})")

        return {
            "draft": extracted,
            "revision_count": revision_count + 1,
        }
    except Exception as e:
        raise CustomException(e, sys)


def revise_node(state: ResearchState) -> dict:
    """Rewrites the current draft based on human review feedback."""
    try:
        draft = state.get("draft", "")
        feedback = state.get("feedback", "")
        revision_count = state.get("revision_count", 0)

        logger.info(f"[Node: Reviser] Entered node (revision={revision_count})")

        prompt = f"""You are a Senior Technical Writer revising a document.
Update the current draft strictly based on the provided user feedback.

Current Draft:
{draft}

User Feedback (Mandatory to implement):
{feedback}
"""

        logger.info("[Node: Reviser] Invoking Gemma 4 for draft revision...")
        response = llm.invoke([HumanMessage(content=prompt)])
        extracted = _extract_text(response)
        logger.info(f"[Node: Reviser] Revision completed (chars={len(extracted)})")

        return {
            "draft": extracted,
            "revision_count": revision_count + 1,
            "feedback": "",
        }
    except Exception as e:
        raise CustomException(e, sys)