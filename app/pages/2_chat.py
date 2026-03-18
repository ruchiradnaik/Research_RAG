from __future__ import annotations

import streamlit as st

from app.components.chat_ui import render_chat_history, render_message_sources
from app.components.sidebar import render_document_filter, render_session_selector
from app.services import ResearchRAGAppService


service = ResearchRAGAppService()


st.title("Research Chat")
st.write("Ask grounded questions about the ingested research papers and figures.")

documents = service.list_documents()
ready_documents = [document for document in documents if document["status"] == "ready"]
sessions = service.list_chat_sessions()

if not ready_documents:
    st.warning("No ready documents are available yet. Upload and ingest a PDF first.")
    st.stop()

if "active_session_id" not in st.session_state:
    if sessions:
        st.session_state.active_session_id = sessions[0]["id"]
    else:
        created = service.create_chat_session()
        st.session_state.active_session_id = created["id"]
        sessions = service.list_chat_sessions()

st.sidebar.subheader("Chat Controls")
if st.sidebar.button("New chat", use_container_width=True):
    created = service.create_chat_session()
    st.session_state.active_session_id = created["id"]
    st.rerun()

selected_document_ids = render_document_filter(ready_documents)
selected_session_id = render_session_selector(sessions, st.session_state.active_session_id)

if selected_session_id and selected_session_id != st.session_state.active_session_id:
    st.session_state.active_session_id = selected_session_id
    st.rerun()

messages = service.get_chat_messages(st.session_state.active_session_id)
render_chat_history(messages)

query = st.chat_input("Ask a question about the uploaded research papers")
if query:
    with st.chat_message("user"):
        st.markdown(query)

    prepared = service.prepare_question(
        session_id=st.session_state.active_session_id,
        query=query,
        document_ids=selected_document_ids,
    )

    with st.chat_message("assistant"):
        if prepared["results"]:
            answer_text = st.write_stream(
                service.answer_generator.stream_answer(
                    prepared["query"],
                    prepared["results"],
                    conversation_history=prepared["conversation_history"],
                )
            )
        else:
            answer_text = prepared["fallback_answer"]
            st.markdown(answer_text)

        render_message_sources(
            {
                "metadata": {
                    "sources": service.serialize_results(prepared["results"]),
                }
            }
        )

    service.save_assistant_answer(
        session_id=st.session_state.active_session_id,
        query=prepared["query"],
        retrieval_query=prepared["retrieval_query"],
        document_ids=selected_document_ids,
        results=prepared["results"],
        answer_text=answer_text,
    )
