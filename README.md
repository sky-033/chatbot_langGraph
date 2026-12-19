# Chatbot using LangGraph & Gemini

A stateful conversational chatbot built in a Jupyter Notebook using [LangGraph](https://github.com/langchain-ai/langgraph) and Google Gemini (`ChatGoogleGenerativeAI` with `gemini-3.5-flash-lite`), featuring persistent conversation memory via `MemorySaver`.

## Project Structure

- `chatbot_langgraph.ipynb` — Complete Jupyter Notebook implementing `ChatState`, `chat_node`, `StateGraph`, `MemorySaver` checkpointer, single/multi-turn tests, state inspection, and an interactive chat loop.
- `.env.example` — Environment variable template (`GEMINI_API_KEY`).
- `.gitignore` — Excludes `.env` and local Jupyter/Python artifacts from version control.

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

3. Open `chatbot_langgraph.ipynb` in Jupyter / VS Code and run the cells from top to bottom. Missing packages (`langgraph`, `langchain-google-genai`, `python-dotenv`) are installed automatically into the active kernel if needed.
