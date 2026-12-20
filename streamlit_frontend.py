import uuid

import streamlit as st
from langchain_core.messages import HumanMessage

from langgraph_backend import (
    chatbot,
    generate_chat_title,
    load_all_thread_titles,
    retrieve_all_threads,
    save_thread_title,
)


# **************************************** Utility Functions ****************************************

def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)
    st.session_state["thread_titles"].setdefault(thread_id, "New Chat")


def reset_chat() -> None:
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def load_conversation(thread_id: str):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])


# **************************************** Session Setup *******************************************

st.set_page_config(page_title="LangGraph Gemini Chatbot", page_icon="🤖")

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = load_all_thread_titles()

add_thread(st.session_state["thread_id"])


# **************************************** Sidebar UI **********************************************

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")

for thread_id in st.session_state["chat_threads"][::-1]:
    title = st.session_state["thread_titles"].get(thread_id, "New Chat")
    if st.sidebar.button(title, key=f"thread_{thread_id}"):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []
        for msg in messages:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            temp_messages.append({"role": role, "content": msg.text})

        st.session_state["message_history"] = temp_messages


# **************************************** Main UI *************************************************

st.title("LangGraph Gemini Chatbot")

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type here...")

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {"configurable": {"thread_id": st.session_state["thread_id"]}}

    with st.chat_message("assistant"):
        ai_message = st.write_stream(
            message_chunk.text
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            )
            if getattr(message_chunk, "text", None)
        )

    st.session_state["message_history"].append({"role": "assistant", "content": ai_message})

    current_thread = st.session_state["thread_id"]
    if st.session_state["thread_titles"].get(current_thread) == "New Chat":
        title = generate_chat_title(user_input)
        st.session_state["thread_titles"][current_thread] = title
        save_thread_title(current_thread, title)
        st.rerun()
