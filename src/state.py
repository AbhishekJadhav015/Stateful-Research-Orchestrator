# src/state.py
import operator
from typing import Annotated, List, TypedDict


class ResearchState(TypedDict):
    """Shared state passed across all nodes in the LangGraph workflow."""
    topic: str
    research_notes: Annotated[List[str], operator.add]
    draft: str
    feedback: str
    revision_count: int