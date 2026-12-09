import os

import requests
import streamlit as st

API_URL = os.getenv("CV_RAG_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="CV RAG", page_icon="📄")
st.title("📄 Ask about a CV")

if "cv_id" not in st.session_state:
    st.session_state.cv_id = None
    st.session_state.cv_name = None
    st.session_state.messages = []


def api_error(response):
    try:
        return response.json().get("detail", response.text)
    except ValueError:
        return response.text


# ---------- رفع الـ CV ----------
with st.sidebar:
    st.header("Upload CV")
    file = st.file_uploader("PDF only", type="pdf")

    if file and st.button("Process CV", type="primary"):
        with st.spinner("Processing the CV..."):
            try:
                response = requests.post(
                    f"{API_URL}/upload",
                    files={"file": (file.name, file.getvalue(), "application/pdf")},
                    timeout=300,
                )
            except requests.exceptions.RequestException:
                st.error("Cannot reach the API. Is the server running?")
            else:
                if response.ok:
                    st.session_state.cv_id = response.json()["cv_id"]
                    st.session_state.cv_name = file.name
                    st.session_state.messages = []
                    st.success("CV is ready. Ask your questions.")
                else:
                    st.error(api_error(response))

    if st.session_state.cv_id:
        st.caption(f"Current CV: {st.session_state.cv_name}")

# ---------- المحادثة ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                st.write(message["sources"])

if not st.session_state.cv_id:
    st.info("Upload a CV from the sidebar to start.")

question = st.chat_input(
    "Ask about the CV...", disabled=not st.session_state.cv_id
)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={"cv_id": st.session_state.cv_id, "question": question},
                    timeout=120,
                )
            except requests.exceptions.RequestException:
                text, sources = "Cannot reach the API. Is the server running?", []
            else:
                if response.ok:
                    data = response.json()
                    text, sources = data["answer"], data["sources"]
                elif response.status_code == 404:
                    # السيرفر اتعاد تشغيله وفقد الـ CV
                    st.session_state.cv_id = None
                    text, sources = "The server no longer has this CV. Please upload it again.", []
                else:
                    text, sources = api_error(response), []

        st.markdown(text)
        if sources:
            with st.expander("Sources"):
                st.write(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": text, "sources": sources}
    )