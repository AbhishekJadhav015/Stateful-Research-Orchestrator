# app.py
from dotenv import load_dotenv
load_dotenv()  # Must execute before importing src.graph

import sys
import uuid
import streamlit as st
from src.exception import CustomException
from src.logger import logger
from src.graph import graph

st.set_page_config(page_title="Stateful Research Orchestrator", layout="wide")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "draft" not in st.session_state:
    st.session_state.draft = ""
if "is_paused" not in st.session_state:
    st.session_state.is_paused = False

st.title("🧠 Stateful Research Orchestrator (HitL)")
st.markdown("Autonomous research workflow with live DuckDuckGo grounding and Human-in-the-Loop review.")

with st.sidebar:
    st.header("Start Research")
    topic = st.text_input("Enter a technical topic:")
    start_btn = st.button("Generate Draft")

if start_btn and topic:
    st.session_state.thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    logger.info(f"[UI] Generate Draft clicked | topic='{topic}' | thread_id={st.session_state.thread_id}")

    with st.spinner("Researching live web sources and drafting..."):
        try:
            result = graph.invoke({"topic": topic}, config)
            st.session_state.draft = result.get("draft", "")
            st.session_state.is_paused = True
            logger.info("[UI] Initial graph run paused at human_review breakpoint.")
        except Exception as e:
            ce = CustomException(e, sys)
            st.error(f"Workflow failed: {ce}")

if st.session_state.is_paused and st.session_state.draft:
    st.subheader("Current Draft")
    st.markdown(st.session_state.draft)

    st.divider()

    st.subheader("Human Review Breakpoint")
    feedback = st.text_area("Provide revision feedback, or type 'approve' to finalize:")

    if st.button("Submit Feedback") and feedback:
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        logger.info(f"[UI] Submit Feedback clicked | feedback='{feedback}' | thread_id={st.session_state.thread_id}")

        with st.spinner("Processing feedback..."):
            try:
                graph.update_state(config, {"feedback": feedback})
                new_result = graph.invoke(None, config)

                if feedback.strip().lower() == "approve":
                    logger.info("[UI] Workflow finalized by user.")
                    st.success("Document Approved and Finalized!")
                    st.session_state.is_paused = False
                    st.balloons()
                else:
                    st.session_state.draft = new_result.get("draft", "")
                    logger.info("[UI] Revised draft ready; rerunning Streamlit UI.")
                    st.rerun()
            except Exception as e:
                ce = CustomException(e, sys)
                err_text = str(e)
                if "503" in err_text or "UNAVAILABLE" in err_text or "429" in err_text:
                    st.warning(
                        "The free AI endpoint is experiencing a temporary traffic spike (503). "
                        "Please wait a few seconds and click the button again."
                    )
                else:
                    st.error(f"Workflow failed: {ce}")