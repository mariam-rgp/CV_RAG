
import os

import requests
import streamlit as st

API_URL = os.getenv("CV_RAG_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="CV RAG", page_icon="📄")
st.title("📄 CV RAG Assistant")
st.caption("Upload CVs and ask questions about their content.")

# ---------- Session State ----------
if "cvs" not in st.session_state:
    st.session_state.cvs = {}

if "selected_cv_ids" not in st.session_state:
    st.session_state.selected_cv_ids = []

if "messages" not in st.session_state:
    st.session_state.messages = []


def api_error(response):
    try:
        return response.json().get("detail", response.text)
    except ValueError:
        return response.text


# ---------- Upload CVs ----------
with st.sidebar:
    st.header("Upload CVs")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process CVs", type="primary"):
        with st.spinner("Processing CVs..."):
            try:
                files = [
                    (
                        "files",
                        (file.name, file.getvalue(), "application/pdf"),
                    )
                    for file in uploaded_files
                ]

                response = requests.post(
                    f"{API_URL}/upload",
                    files=files,
                    timeout=300,
                )

                if response.ok:
                    results = response.json()["results"]

                    for result in results:
                        if result["status"] in ("added", "duplicate"):
                            cv_id = result["cv_id"]
                            st.session_state.cvs[cv_id] = result["name"]

                            st.success(f"{result['name']} is ready.")

                        else:
                            st.error(
                                f"{result['filename']}: {result['detail']}"
                            )

                    st.session_state.messages = []

                else:
                    st.error(api_error(response))

            except requests.exceptions.RequestException:
                st.error("Cannot reach the API. Is the server running?")

    # ---------- CV Selection ----------
    if st.session_state.cvs:
        st.divider()
        st.subheader("Select CVs")

        cv_options = {
            name: cv_id
            for cv_id, name in st.session_state.cvs.items()
        }

        selected_names = st.multiselect(
            "Choose CVs to ask about",
            options=list(cv_options.keys()),
        )

        st.session_state.selected_cv_ids = [
            cv_options[name] for name in selected_names
        ]


# ---------- Chat History ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("Sources"):
                st.json(message["sources"])


# ---------- Ask Questions ----------
if not st.session_state.selected_cv_ids:
    st.info("Upload and select at least one CV to start.")

question = st.chat_input(
    "Ask something about the selected CVs...",
    disabled=not st.session_state.selected_cv_ids,
)

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "cv_ids": st.session_state.selected_cv_ids,
                        "question": question,
                    },
                    timeout=120,
                )

                if response.ok:
                    data = response.json()
                    answer = data["answer"]
                    sources = data["sources"]

                elif response.status_code == 404:
                    answer = (
                        "The server no longer has one or more selected CVs. "
                        "Please upload them again."
                    )
                    sources = []

                else:
                    answer = api_error(response)
                    sources = []

            except requests.exceptions.RequestException:
                answer = "Cannot reach the API. Is the server running?"
                sources = []

        st.markdown(answer)

        if sources:
            with st.expander("Sources"):
                st.json(sources)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )
