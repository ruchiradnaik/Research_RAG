from __future__ import annotations

from typing import Any

import streamlit as st


def render_document_filter(documents: list[dict[str, Any]]) -> list[str]:
    ready_documents = [document for document in documents if document["status"] == "ready"]
    document_options = {document["file_name"]: document["id"] for document in ready_documents}

    selected_labels = st.sidebar.multiselect(
        "Limit chat to documents",
        options=list(document_options.keys()),
        default=list(document_options.keys()),
    )
    return [document_options[label] for label in selected_labels]


def render_session_selector(
    sessions: list[dict[str, Any]],
    active_session_id: str | None,
) -> str | None:
    if not sessions:
        return None

    session_lookup = {session["id"]: session for session in sessions}
    session_ids = list(session_lookup.keys())
    default_index = session_ids.index(active_session_id) if active_session_id in session_lookup else 0

    selected_session_id = st.sidebar.selectbox(
        "Chat sessions",
        options=session_ids,
        index=default_index,
        format_func=lambda session_id: session_lookup[session_id]["title"],
    )
    return selected_session_id
