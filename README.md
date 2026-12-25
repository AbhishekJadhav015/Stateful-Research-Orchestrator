# 🧠 Stateful Research Orchestrator

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-streamlit-app-url.streamlit.app)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Stateful_Agents-orange.svg)](https://python.langchain.com/v0.1/docs/langgraph/)
[![Gemma 4](https://img.shields.io/badge/Google_AI-Gemma_4_MoE-4285F4.svg)](https://ai.google.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## Overview
Live App: https://stateful-research-orchestrator-arxw47umfavhyimhfzrcxv.streamlit.app/
The **Stateful Research Orchestrator** is a production-structured Generative AI application built with **LangGraph** to orchestrate a multi-node, stateful agent workflow. It combines **live DuckDuckGo web search grounding**, a **multi-model LLM fallback chain** (`Gemma 4` + `Gemini 2.5 Flash-Lite`), **structured file/console observability**, and a **Human-in-the-Loop (HitL)** review cycle so specialized agents (Researcher, Drafter, and Reviser) can gather real-time citations, draft technical documents, pause for user critique, and iteratively refine outputs.

## 🏗️ Architecture & Agentic Workflow
The system uses a directed cyclic graph (`StateGraph`) to route execution across specialized LLM nodes sharing a persistent state (`ResearchState`).

```mermaid
graph LR
    A[START] --> B(Researcher Node + DuckDuckGo)
    B --> C(Drafter Node)
    C --> D{Human Review Breakpoint}
    D -- "Feedback" --> E(Reviser Node)
    E --> D
    D -- "Approve" --> F[END]
```

* **Researcher Node (`src/nodes.py` + `src/tools.py`):** Queries live web results via DuckDuckGo (`DuckDuckGoSearchResults`), extracts source URLs, and synthesizes grounded research notes into the state list.
* **Drafter Node (`src/nodes.py`):** Compiles accumulated research notes into a structured Markdown report with a preserved References section.
* **HitL Breakpoint (`src/graph.py`):** A conditional interrupt (`interrupt_before=["human_review"]`) managed by `MemorySaver` that suspends execution and yields control to the Streamlit UI.
* **Reviser Node (`src/nodes.py`):** Applies user feedback to the current draft and loops back to the review breakpoint until explicitly approved.
* **Multi-Model Fallback Chain (`src/nodes.py`):** Routes inference through `gemma-4-26b-a4b-it` (primary fast MoE) with automatic failover to `gemini-2.5-flash-lite` and `gemma-4-31b-it` on transient `503` demand spikes or rate limits.

## 📁 Project Structure
```text
Stateful-Research-Orchestrator/
├── src/
│   ├── __init__.py       # Package initializer for absolute imports
│   ├── state.py          # TypedDict ResearchState schema with operator.add reducer
│   ├── tools.py          # Fault-tolerant DuckDuckGo live web search wrapper
│   ├── nodes.py          # Agent nodes, multi-model fallback chain, and response parser
│   ├── graph.py          # StateGraph wiring, conditional routing, and MemorySaver
│   ├── logger.py         # Dual UTF-8 file and console structured logging
│   └── exception.py      # CustomException wrapper capturing file and line tracebacks
├── logs/                 # Timestamped runtime logs (excluded from version control)
├── app.py                # Streamlit frontend and session thread_id management
├── requirements.txt      # Exported dependencies for Streamlit Cloud deployment
├── pyproject.toml        # uv project configuration
├── .env                  # Local API keys (excluded from version control)
├── .gitignore            # Git ignore rules (.env, .venv/, __pycache__/, logs/)
└── README.md             # Project documentation
```

## 🛠️ Technology Stack
| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Orchestration** | LangGraph, LangChain | Cyclic graph routing, state reducers, breakpoints, and `.with_fallbacks()` |
| **LLM Inference** | Gemma 4 (`26B-A4B` / `31B`) & Gemini 2.5 Flash-Lite | Low-latency MoE research/drafting with automatic multi-model failover |
| **Web Search** | DuckDuckGo (`langchain-community`) | Live, zero-API-key web retrieval for grounded citations |
| **Observability** | Python `logging` & `CustomException` | Timestamped UTF-8 log files and script/line-level error diagnostics |
| **Frontend UI** | Streamlit | Interactive dashboard for triggering runs and submitting review feedback |
| **Persistence** | LangGraph `MemorySaver` | Thread-level checkpointing for pausing and resuming graph execution |
| **Environment** | `uv`, Python 3.10+ | Fast dependency resolution and virtual environment management |

## 🚀 Local Installation & Execution

**1. Clone the repository:**
```bash
git clone [https://github.com/AbhishekJadhav015/Stateful-Research-Orchestrator.git](https://github.com/AbhishekJadhav015/Stateful-Research-Orchestrator.git)
cd Stateful-Research-Orchestrator
```

**2. Set up the environment with `uv`:**
```bash
uv venv
uv pip install -r requirements.txt
```

**3. Configure environment variables:**
Create a `.env` file in the project root:
```env
GOOGLE_API_KEY=your_api_key_here
```

**4. Launch the application:**
```bash
uv run streamlit run app.py
```

## ⚙️ Engineering Decisions & Trade-offs
* **Resilient Multi-Model Fallback Chain:** Free-tier LLM endpoints can experience temporary `503 UNAVAILABLE` demand spikes. Chaining `gemma-4-26b-a4b-it` -> `gemini-2.5-flash-lite` -> `gemma-4-31b-it` via LangChain's `.with_fallbacks()` with bounded timeouts prevents single-model outages from aborting multi-step agent runs, while a custom `_extract_text()` parser normalizes Gemma 4 structured content blocks (`thinking` vs. `text`) alongside standard string responses.
* **Fault-Tolerant Live Web Grounding:** Wrapped `DuckDuckGoSearchResults` in `try/except` + `CustomException` inside `src/tools.py` so network timeouts degrade gracefully to model knowledge without crashing the Streamlit session.
* **Production Observability & Diagnostics:** Implemented dual UTF-8 file and stream logging (`src/logger.py`) alongside `CustomException` (`src/exception.py`) to capture exact script paths, line numbers, and per-node latency across every graph transition.
* **Non-Destructive State & Thread Isolation:** Used `Annotated[List[str], operator.add]` for `research_notes` to append findings across cycles, paired with a fresh `uuid4` `thread_id` per run in `MemorySaver` to prevent cross-session state bleed.

## 🗺️ Future Roadmap
* Add one-click Markdown and PDF export for approved research documents in `app.py`.
* Upgrade checkpointer from `MemorySaver` to persistent SQLite or PostgreSQL storage for durable multi-session recovery.
* Expand `src/tools.py` with domain-specific research tools (e.g., arXiv API for academic papers).

## 👤 Author
**Abhishek Jadhav**
* GitHub: [@AbhishekJadhav015](https://github.com/AbhishekJadhav015) 