# src/graph.py
import sys
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from src.exception import CustomException
from src.logger import logger
from src.nodes import draft_node, research_node, revise_node
from src.state import ResearchState


def human_review_node(state: ResearchState) -> None:
    """Breakpoint target where execution pauses for human feedback."""
    logger.info("[Node: HumanReview] Resumed after human_review breakpoint.")
    pass


def route_after_review(state: ResearchState) -> str:
    """Ends workflow if approved; otherwise routes back to the reviser node."""
    try:
        feedback = state.get("feedback", "").strip().lower()

        if feedback == "approve":
            logger.info("[Router] Human approved draft. Routing to END.")
            return END

        logger.info(f"[Router] Feedback received: '{feedback}'. Routing to 'reviser'.")
        return "reviser"
    except Exception as e:
        raise CustomException(e, sys)


try:
    builder = StateGraph(ResearchState)

    builder.add_node("researcher", research_node)
    builder.add_node("drafter", draft_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("reviser", revise_node)

    builder.add_edge(START, "researcher")
    builder.add_edge("researcher", "drafter")
    builder.add_edge("drafter", "human_review")
    builder.add_edge("reviser", "human_review")

    builder.add_conditional_edges("human_review", route_after_review)

    memory = MemorySaver()

    graph = builder.compile(
        checkpointer=memory,
        interrupt_before=["human_review"],
    )
    logger.info("[Graph] StateGraph compiled successfully with MemorySaver.")
except Exception as e:
    raise CustomException(e, sys)