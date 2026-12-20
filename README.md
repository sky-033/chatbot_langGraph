# Chatbot using LangGraph, Streamlit & Gemini

A stateful conversational chatbot built with [LangGraph](https://github.com/langchain-ai/langgraph), [Streamlit](https://streamlit.io/), and Google Gemini (`ChatGoogleGenerativeAI` with `gemini-3.5-flash-lite`), featuring persistent conversation memory via `MemorySaver` and real-time token-by-token response streaming.

## Project Structure

- `langgraph_backend.py` — LangGraph backend defining `ChatState`, `chat_node`, `StateGraph`, and `MemorySaver` checkpointer.
- `streamlit_frontend.py` — Streamlit chat UI using `st.session_state`, `st.chat_message`, `st.chat_input`, and `st.write_stream` with LangGraph `stream_mode="messages"`.
- `.env.example` — Environment variable template (`GEMINI_API_KEY`).
- `.gitignore` — Excludes `.env` and local Python artifacts from version control.

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/sky-033/chatbot_langGraph.git
   cd chatbot_langGraph
   ```

2. Create a `.env` file from `.env.example` and add your Gemini API key:
   ```bash
   cp .env.example .env
   ```
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

3. Install dependencies (if not already installed):
   ```bash
   pip install langgraph langchain-google-genai langchain-core python-dotenv streamlit
   ```

4. Run the Streamlit app:
   ```bash
   streamlit run streamlit_frontend.py
   ```
