# Chatbot using LangGraph, Streamlit & Gemini

A stateful conversational chatbot built with [LangGraph](https://github.com/langchain-ai/langgraph), [Streamlit](https://streamlit.io/), and Google Gemini (`ChatGoogleGenerativeAI` with `gemini-3.5-flash-lite`), featuring persistent SQLite conversation memory via `SqliteSaver`, tool-calling support (`ToolNode` & `tools_condition`), real-time token-by-token response streaming, and a ChatGPT-style multi-thread Resume Chat sidebar with topic titles.

## Tools

- **`search_tool`** (`DuckDuckGoSearchRun`) — Performs live DuckDuckGo web searches.
- **`calculator`** — Executes basic arithmetic operations (`add`, `sub`, `mul`, `div`) with division-by-zero handling.
- **`get_stock_price`** — Fetches live stock prices for a ticker symbol (uses Alpha Vantage when `ALPHAVANTAGE_API_KEY` is set, with a Yahoo Finance fallback).

## Project Structure

- `langgraph_backend.py` — LangGraph backend defining `ChatState`, `chat_node` (with `llm.bind_tools`), `ToolNode`, `tools_condition`, `StateGraph`, `SqliteSaver` checkpointer (`chatbot.db`), and thread/title persistence helpers.
- `streamlit_frontend.py` — Streamlit chat UI using `st.session_state`, `st.chat_message`, `st.chat_input`, `st.write_stream` (`stream_mode="messages"`), live `st.status` tool-execution indicators, and newest-first sidebar thread management (`New Chat` + conversation switching).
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

3. Install dependencies (if not already installed):
   ```bash
   pip install langgraph langgraph-checkpoint-sqlite langchain-google-genai langchain-core langchain-community ddgs requests python-dotenv streamlit
   ```

4. Run the Streamlit app:
   ```bash
   streamlit run streamlit_frontend.py
   ```
