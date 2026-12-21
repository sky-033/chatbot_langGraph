import os
import sqlite3
from typing import Annotated, TypedDict

import requests
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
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

# **************************************** Tools ****************************************************

search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div.
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }
    except Exception as e:
        return {"error": str(e)}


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


tools = [search_tool, calculator, get_stock_price]
llm_with_tools = llm.bind_tools(tools)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    """LLM node that may answer directly or request a tool call."""
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools)


def generate_chat_title(first_message: str) -> str:
    """Generate a concise 3-5 word topic title from the first user message."""
    prompt = (
        "Summarize the following message into a short 3 to 5 word chat title. "
        "Return only the title text without quotes or trailing punctuation:\n\n"
        f"{first_message}"
    )
    try:
        title = llm.invoke(prompt).text.strip().strip('"\'.')
        if title:
            return title[:50]
    except Exception:
        pass
    return first_message[:35] + ("..." if len(first_message) > 35 else "")


conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
conn.execute(
    """
    CREATE TABLE IF NOT EXISTS thread_titles (
        thread_id TEXT PRIMARY KEY,
        title TEXT NOT NULL
    )
    """
)
conn.commit()

checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


def retrieve_all_threads() -> list[str]:
    """Return all unique thread IDs stored in the SQLite checkpointer."""
    all_threads: list[str] = []
    for checkpoint in checkpointer.list(None):
        thread_id = checkpoint.config["configurable"]["thread_id"]
        if thread_id not in all_threads:
            all_threads.append(thread_id)
    return all_threads


def save_thread_title(thread_id: str, title: str) -> None:
    """Persist a thread's topic title in SQLite."""
    conn.execute(
        """
        INSERT INTO thread_titles (thread_id, title)
        VALUES (?, ?)
        ON CONFLICT(thread_id) DO UPDATE SET title = excluded.title
        """,
        (thread_id, title),
    )
    conn.commit()


def load_all_thread_titles() -> dict[str, str]:
    """Load all persisted thread topic titles from SQLite."""
    cursor = conn.execute("SELECT thread_id, title FROM thread_titles")
    return {row[0]: row[1] for row in cursor.fetchall()}
