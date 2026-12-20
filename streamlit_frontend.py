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

    # Invoke LangGraph chatbot and extract response text
    response = chatbot.invoke(
        {"messages": [HumanMessage(content=user_input)]},
        config=CONFIG,
    )
    ai_message = response["messages"][-1].text

    # Show and store assistant response
    st.session_state["message_history"].append({"role": "assistant", "content": ai_message})
    with st.chat_message("assistant"):
        st.markdown(ai_message)
