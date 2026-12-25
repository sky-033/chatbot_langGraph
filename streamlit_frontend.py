import queue
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langgraph_backend import (
    DEFAULT_USER_ID,
    chatbot,
    clear_user_memories,
    delete_user_memory,
    generate_chat_title,
    ingest_pdf,
    list_user_memories,
    load_all_thread_titles,
    retrieve_all_threads,
    run_async,
    save_thread_title,
    submit_async_task,
    thread_document_metadata,
)


# **************************************** Utility Functions ****************************************


def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].insert(0, thread_id)
    st.session_state["thread_titles"].setdefault(thread_id, "New Chat")


def reset_chat() -> None:
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []
    st.session_state["conversation_summary"] = ""


def load_conversation(thread_id: str) -> tuple[list, str]:
    state = run_async(
        chatbot.aget_state(config={"configurable": {"thread_id": thread_id}})
    )
    return state.values.get("messages", []), state.values.get("summary", "") or ""


# **************************************** Session Setup *******************************************

st.set_page_config(page_title="LangGraph Gemini Chatbot", page_icon="🤖")

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = run_async(retrieve_all_threads())

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = run_async(load_all_thread_titles())

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

if "user_id" not in st.session_state:
    st.session_state["user_id"] = DEFAULT_USER_ID

if "conversation_summary" not in st.session_state:
    st.session_state["conversation_summary"] = ""

add_thread(st.session_state["thread_id"])

thread_key = str(st.session_state["thread_id"])
thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})


# **************************************** Sidebar UI **********************************************

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New Chat"):
    reset_chat()
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("Document (RAG)")

doc_meta = thread_document_metadata(thread_key)
if doc_meta:
    st.sidebar.success(
        f"Using `{doc_meta['filename']}` "
        f"({doc_meta['chunks']} chunks · {doc_meta['documents']} pages)"
    )
else:
    st.sidebar.info("No PDF indexed for this chat yet.")

uploaded_pdf = st.sidebar.file_uploader(
    "Upload a PDF for this chat",
    type=["pdf"],
    key=f"pdf_uploader_{thread_key}",
)
if uploaded_pdf is not None:
    if uploaded_pdf.name in thread_docs:
        st.sidebar.info(f"`{uploaded_pdf.name}` already indexed for this chat.")
    else:
        with st.sidebar.status("Indexing PDF...", expanded=True) as status_box:
            try:
                summary = ingest_pdf(
                    uploaded_pdf.getvalue(),
                    thread_id=thread_key,
                    filename=uploaded_pdf.name,
                )
                thread_docs[uploaded_pdf.name] = summary
                status_box.update(
                    label=f"✅ Indexed `{summary['filename']}`",
                    state="complete",
                    expanded=False,
                )
                st.rerun()
            except Exception as exc:
                status_box.update(
                    label=f"❌ Failed to index PDF: {exc}",
                    state="error",
                    expanded=True,
                )

st.sidebar.divider()
with st.sidebar.expander("Long-Term Memory", expanded=False):
    memories = run_async(list_user_memories(st.session_state["user_id"]))
    if memories:
        for mem in memories:
            col_text, col_del = st.columns([5, 1])
            col_text.markdown(f"- {mem['text']}")
            if col_del.button("✕", key=f"del_mem_{mem['key']}", help="Forget this memory"):
                run_async(delete_user_memory(mem["key"], st.session_state["user_id"]))
                st.rerun()
        if st.button("Clear All Memories", key="clear_all_memories"):
            run_async(clear_user_memories(st.session_state["user_id"]))
            st.rerun()
    else:
        st.caption("No saved facts yet. Share preferences or details in chat to build memory.")

st.sidebar.divider()
st.sidebar.header("My Conversations")

for thread_id in st.session_state["chat_threads"]:
    title = st.session_state["thread_titles"].get(thread_id, "New Chat")
    if st.sidebar.button(title, key=f"thread_{thread_id}"):
        st.session_state["thread_id"] = thread_id
        messages, summary = load_conversation(thread_id)

        temp_messages = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                temp_messages.append({"role": "user", "content": msg.text})
            elif isinstance(msg, AIMessage) and msg.text:
                temp_messages.append({"role": "assistant", "content": msg.text})

        st.session_state["message_history"] = temp_messages
        st.session_state["conversation_summary"] = summary
        st.rerun()


# **************************************** Main UI *************************************************

st.title("LangGraph Gemini Chatbot")

if st.session_state["conversation_summary"]:
    with st.expander("Earlier Conversation Summary (Short-Term Memory)", expanded=False):
        st.markdown(st.session_state["conversation_summary"])

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type here...")

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {
            "thread_id": st.session_state["thread_id"],
            "user_id": st.session_state["user_id"],
        }
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None}
        event_queue: queue.Queue = queue.Queue()

        async def _stream_to_queue():
            try:
                async for message_chunk, metadata in chatbot.astream(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=CONFIG,
                    stream_mode="messages",
                ):
                    event_queue.put(("chunk", (message_chunk, metadata)))
            except Exception as exc:
                event_queue.put(("error", exc))
            finally:
                event_queue.put(("done", None))

        submit_async_task(_stream_to_queue())

        def ai_only_stream():
            while True:
                kind, payload = event_queue.get()
                if kind == "done":
                    break
                if kind == "error":
                    raise payload

                message_chunk, metadata = payload
                node_name = metadata.get("langgraph_node") if isinstance(metadata, dict) else None
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` ...", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` ...",
                            state="running",
                            expanded=True,
                        )
                elif (
                    node_name == "chat_node"
                    and isinstance(message_chunk, AIMessage)
                    and getattr(message_chunk, "text", None)
                ):
                    yield message_chunk.text

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

    st.session_state["message_history"].append({"role": "assistant", "content": ai_message})

    current_thread = st.session_state["thread_id"]
    _, latest_summary = load_conversation(current_thread)
    st.session_state["conversation_summary"] = latest_summary

    if st.session_state["chat_threads"] and st.session_state["chat_threads"][0] != current_thread:
        st.session_state["chat_threads"].remove(current_thread)
        st.session_state["chat_threads"].insert(0, current_thread)

    if st.session_state["thread_titles"].get(current_thread) == "New Chat":
        title = run_async(generate_chat_title(user_input))
        st.session_state["thread_titles"][current_thread] = title
        run_async(save_thread_title(current_thread, title))
        st.rerun()
