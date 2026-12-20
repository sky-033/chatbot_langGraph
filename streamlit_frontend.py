import streamlit as st
from langchain_core.messages import HumanMessage

from langgraph_backend import chatbot

CONFIG = {"configurable": {"thread_id": "thread-1"}}

st.set_page_config(page_title="LangGraph Gemini Chatbot", page_icon="🤖")
st.title("LangGraph Gemini Chatbot")

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

# Render conversation history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type here...")

if user_input:
    # Show and store user message
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Stream LangGraph chatbot response token-by-token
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
