# Chatbot using LangGraph, Streamlit & Gemini

A stateful, asynchronous conversational chatbot built with [LangGraph](https://github.com/langchain-ai/langgraph), [Streamlit](https://streamlit.io/), and Google Gemini (`ChatGoogleGenerativeAI` with `gemini-3.5-flash-lite`), featuring persistent async SQLite conversation memory (`AsyncSqliteSaver`), local tools + **MCP (Model Context Protocol)** client integration (`MultiServerMCPClient`), real-time token-by-token response streaming, and a ChatGPT-style multi-thread Resume Chat sidebar with topic titles.

## Memory Architecture

- **Short-Term Memory (Thread-Scoped)**
  - Persists per-thread state with `AsyncPostgresSaver` in PostgreSQL (`POSTGRES_URI`).
  - Trims prompt context safely with `trim_messages` + `count_tokens_approximately`.
  - Automatically summarizes older messages via `summarize_node` when a thread exceeds 10 messages, removing summarized messages with `RemoveMessage` while keeping recent turns intact (never splitting tool-call/tool-result pairs).
- **Long-Term Memory (Cross-Thread)**
  - Uses LangGraph's `AsyncPostgresStore` (`BaseStore`) backed by PostgreSQL.
  - `remember_node` extracts durable, deduplicated user facts (`MemoryItem` / `MemoryDecision` structured output) from each user message.
  - `chat_node` recalls saved facts across all threads and injects them into the system prompt.
  - Manage saved memories (view, delete individual, or clear all) from the **Long-Term Memory** expander in the Streamlit sidebar.

## Tools & MCP Servers

### Local Tools
- **`search_tool`** (`DuckDuckGoSearchRun`) — Performs live DuckDuckGo web searches.
- **`get_stock_price`** — Fetches live stock prices for a ticker symbol (uses Alpha Vantage when `ALPHAVANTAGE_API_KEY` is set, with a Yahoo Finance fallback).
- **`rag_tool`** (`FAISS` + `GoogleGenerativeAIEmbeddings` + `PyMuPDFLoader`) — Retrieves relevant chunks from the PDF uploaded for the active chat thread (`thread_id`), enabling document-grounded Q&A per conversation.

### MCP Servers (`MultiServerMCPClient`)
- **`arith`** (`stdio`) — Local FastMCP arithmetic server (`../arith_mcp_server/main.py`) providing `add`, `subtract`, `multiply`, `divide`, `power`, and `modulus`.
- **`expense`** (`streamable_http`) — Remote FastMCP Expense Tracker server (`https://splendid-gold-dingo.fastmcp.app/mcp`).
- **`DSA-tracker`** (`streamable_http`) — Remote FastMCP DSA Tracker server (`https://convinced-cyan-harrier.fastmcp.app/mcp`).
- **`manim-server`** (`stdio`) — Local Manim MCP server (`C:\Users\sujal\manim-mcp-server\src\manim_server.py`).

## Project Structure

- `langgraph_backend.py` — Async LangGraph backend defining `ChatState`, `chat_node` (with `llm.bind_tools` and thread-aware system instructions), per-thread PDF ingestion (`ingest_pdf` with `PyMuPDFLoader`, `RecursiveCharacterTextSplitter`, `GoogleGenerativeAIEmbeddings`, and `FAISS`), `rag_tool`, `MultiServerMCPClient`, `ToolNode`, `tools_condition`, `StateGraph`, `AsyncSqliteSaver` checkpointer (`chatbot.db`), and async thread/title persistence helpers.
- `streamlit_frontend.py` — Streamlit chat UI using `st.session_state`, `st.chat_message`, `st.chat_input`, `st.write_stream` (`chatbot.astream(..., stream_mode="messages")`), sidebar PDF upload & indexing status per thread, live `st.status` tool-execution indicators, and newest-first sidebar thread management (`New Chat` + conversation switching).
- `requirements.txt` — Python package dependencies for the chatbot, async SQLite checkpointer, and MCP client/server.
- `.env.example` — Environment variable template (`GEMINI_API_KEY`, `ALPHAVANTAGE_API_KEY`).
- `.gitignore` — Excludes `.env`, SQLite database files, and local Python artifacts from version control.

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/sky-033/chatbot_langGraph.git
   cd chatbot_langGraph
   ```

2. Create a `.env` file from `.env.example` and add your Gemini API key (and optional Alpha Vantage API key for `get_stock_price`):
   ```bash
   cp .env.example .env
   ```
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ALPHAVANTAGE_API_KEY=your_alphavantage_api_key_here
   ```

3. Start PostgreSQL with Docker Compose (for short-term & long-term memory):
   ```bash
   docker compose up -d
   ```

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

5. Run the Streamlit app:
   ```bash
   streamlit run streamlit_frontend.py
   ```
