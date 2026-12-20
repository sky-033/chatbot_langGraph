import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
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


checkpointer = MemorySaver()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)
