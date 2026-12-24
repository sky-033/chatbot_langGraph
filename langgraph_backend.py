import asyncio
import os
import sys
import tempfile
import threading
from concurrent.futures import Future
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Optional, TypedDict

import aiosqlite
import requests
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=GEMINI_API_KEY,
)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=GEMINI_API_KEY,
)

# **************************************** PDF Retriever Store (per thread) ************************

_THREAD_RETRIEVERS: dict[str, Any] = {}
_THREAD_METADATA: dict[str, dict[str, Any]] = {}


def _get_retriever(thread_id: Optional[str]):
    """Fetch the retriever for a thread if available."""
    if thread_id and str(thread_id) in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[str(thread_id)]
    return None


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict[str, Any]:
    """
    Build a FAISS retriever for the uploaded PDF and store it for the given thread.
    Returns a summary dict that can be surfaced in the UI.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyMuPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = splitter.split_documents(docs)
        if not chunks:
            raise ValueError("No extractable text found in the uploaded PDF.")

        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4},
        )

        key = str(thread_id)
        _THREAD_RETRIEVERS[key] = retriever
        _THREAD_METADATA[key] = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

        return _THREAD_METADATA[key]
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


def thread_has_document(thread_id: str) -> bool:
    return str(thread_id) in _THREAD_RETRIEVERS


def thread_document_metadata(thread_id: str) -> dict[str, Any]:
    return _THREAD_METADATA.get(str(thread_id), {})

# **************************************** Dedicated Async Loop ************************************

_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()


def submit_async_task(coro) -> Future:
    """Schedule a coroutine on the persistent background event loop."""
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)


def run_async(coro):
    """Run an async coroutine on the background event loop and wait for its result."""
    return submit_async_task(coro).result()


# **************************************** Local Tools *********************************************

_ddg_runner = DuckDuckGoSearchRun(region="us-en")


@tool
def search_tool(query: str) -> str:
    """Search the web using DuckDuckGo for recent information."""
    try:
        return _ddg_runner.run(query)
    except Exception as exc:
        return f"Search failed: {exc}"


@tool
def get_stock_price(symbol: str) -> dict:
    """Fetch the latest stock price for a given ticker symbol (e.g. 'AAPL', 'TSLA')."""
    alpha_vantage_key = os.getenv("ALPHAVANTAGE_API_KEY")
    if alpha_vantage_key:
        url = (
            "https://www.alphavantage.co/query"
            f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey={alpha_vantage_key}"
        )
        r = requests.get(url, timeout=10)
        return r.json()

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range=1d"
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
    data = r.json()
    meta = data.get("chart", {}).get("result", [{}])[0].get("meta", {})
    if not meta:
        return {"error": f"Could not fetch stock price for '{symbol}'"}
    return {
        "symbol": meta.get("symbol", symbol),
        "price": meta.get("regularMarketPrice"),
        "currency": meta.get("currency"),
        "exchange": meta.get("exchangeName"),
    }


# **************************************** MCP Servers & Client ************************************

ARITH_SERVER_PATH = str(
    Path(__file__).resolve().parent.parent / "arith_mcp_server" / "main.py"
)

SERVERS = {
    "arith": {
        "transport": "stdio",
        "command": sys.executable,
        "args": [ARITH_SERVER_PATH],
    },
    "expense": {
        "transport": "streamable_http",
        "url": "https://splendid-gold-dingo.fastmcp.app/mcp",
    },
    "DSA-tracker": {
        "transport": "streamable_http",
        "url": "https://convinced-cyan-harrier.fastmcp.app/mcp",
    },
    "manim-server": {
        "transport": "stdio",
        "command": r"C:\Users\sujal\manim-mcp-server\.venv\Scripts\python.exe",
        "args": [r"C:\Users\sujal\manim-mcp-server\src\manim_server.py"],
        "env": {
            "MANIM_EXECUTABLE": r"C:\Users\sujal\manim-mcp-server\.venv\Scripts\manim.exe",
        },
    },
}

mcp_client = MultiServerMCPClient(SERVERS)


async def _load_mcp_tools() -> list:
    """Load tools from all configured MCP servers, skipping any unreachable server."""
    loaded_tools: list = []
    for server_name in SERVERS:
        try:
            server_tools = await mcp_client.get_tools(server_name=server_name)
            loaded_tools.extend(server_tools)
        except Exception as exc:
            print(f"[MCP] Warning: failed to load tools from '{server_name}': {exc}")
    return loaded_tools


@tool
def rag_tool(query: str, thread_id: Optional[str] = None) -> dict:
    """
    Retrieve relevant information from the uploaded PDF for this chat thread.
    Always include the thread_id when calling this tool.
    """
    retriever = _get_retriever(thread_id)
    if retriever is None:
        return {
            "error": "No document indexed for this chat. Upload a PDF first.",
            "query": query,
        }

    result = retriever.invoke(query)
    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    return {
        "query": query,
        "context": context,
        "metadata": metadata,
        "source_file": _THREAD_METADATA.get(str(thread_id), {}).get("filename"),
    }


mcp_tools = run_async(_load_mcp_tools())
tools = [search_tool, get_stock_price, rag_tool, *mcp_tools]
llm_with_tools = llm.bind_tools(tools)


# **************************************** Graph & State *******************************************


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


async def chat_node(state: ChatState, config: RunnableConfig = None):
    """Async LLM node that may answer directly or request a tool call."""
    today = date.today().isoformat()
    thread_id = None
    if config and isinstance(config, dict):
        thread_id = config.get("configurable", {}).get("thread_id")

    doc_meta = _THREAD_METADATA.get(str(thread_id)) if thread_id else None
    if doc_meta:
        rag_instruction = (
            f"A PDF document '{doc_meta['filename']}' ({doc_meta['chunks']} chunks across "
            f"{doc_meta['documents']} pages) is indexed for this chat (thread_id='{thread_id}'). "
            "For questions about the uploaded document, call the `rag_tool` and ALWAYS pass "
            f"`thread_id='{thread_id}'`."
        )
    else:
        rag_instruction = (
            f"Current thread_id is '{thread_id}'. If the user asks about an uploaded PDF "
            "and none is indexed yet, tell them to upload a PDF using the sidebar."
        )

    system_msg = SystemMessage(
        content=(
            f"Today's date is {today}. "
            f"{rag_instruction} "
            "When calling expense tools (add_expense, list_expenses, summarize), "
            "always use YYYY-MM-DD dates. If the user asks to add an expense without "
            f"specifying a date, use date='{today}'. If the user asks to list or "
            "summarize expenses without specifying a date range, use "
            f"start_date='2000-01-01' and end_date='{today}'."
        )
    )
    messages = [system_msg, *state["messages"]]
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            response = await llm_with_tools.ainvoke(messages)
            return {"messages": [response]}
        except Exception as exc:
            last_exc = exc
            if "503" in str(exc) or "UNAVAILABLE" in str(exc):
                if attempt < 2:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                return {
                    "messages": [
                        AIMessage(
                            content="⚠️ The Gemini model is temporarily overloaded (503 UNAVAILABLE). Please try again in a moment."
                        )
                    ]
                }
            raise
    raise last_exc  # pragma: no cover


tool_node = ToolNode(
    tools,
    handle_tool_errors=lambda exc: f"Tool execution error: {exc}",
)


async def _init_db_and_checkpointer():
    conn = await aiosqlite.connect(database="chatbot.db")
    await conn.execute(
        """
        CREATE TABLE IF NOT EXISTS thread_titles (
            thread_id TEXT PRIMARY KEY,
            title TEXT NOT NULL
        )
        """
    )
    await conn.commit()
    saver = AsyncSqliteSaver(conn=conn)
    await saver.setup()
    return conn, saver


_db_conn, checkpointer = run_async(_init_db_and_checkpointer())

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


# **************************************** Thread & Title Helpers **********************************


async def generate_chat_title(first_message: str) -> str:
    """Generate a concise 3-5 word topic title from the first user message."""
    prompt = (
        "Summarize the following message into a short 3 to 5 word chat title. "
        "Return only the title text without quotes or trailing punctuation:\n\n"
        f"{first_message}"
    )
    try:
        response = await llm.ainvoke(prompt)
        title = response.text.strip().strip('"\'.')
        if title:
            return title[:50]
    except Exception:
        pass
    return first_message[:35] + ("..." if len(first_message) > 35 else "")


async def retrieve_all_threads() -> list[str]:
    """Return all unique thread IDs stored in the async SQLite checkpointer."""
    all_threads: list[str] = []
    async for checkpoint in checkpointer.alist(None):
        thread_id = checkpoint.config["configurable"]["thread_id"]
        if thread_id not in all_threads:
            all_threads.append(thread_id)
    return all_threads


async def save_thread_title(thread_id: str, title: str) -> None:
    """Persist a thread's topic title in SQLite."""
    await _db_conn.execute(
        """
        INSERT INTO thread_titles (thread_id, title)
        VALUES (?, ?)
        ON CONFLICT(thread_id) DO UPDATE SET title = excluded.title
        """,
        (thread_id, title),
    )
    await _db_conn.commit()


async def load_all_thread_titles() -> dict[str, str]:
    """Load all persisted thread topic titles from SQLite."""
    cursor = await _db_conn.execute("SELECT thread_id, title FROM thread_titles")
    rows = await cursor.fetchall()
    return {row[0]: row[1] for row in rows}
