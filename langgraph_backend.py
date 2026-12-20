import os
import sqlite3
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=GEMINI_API_KEY,
)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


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
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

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
