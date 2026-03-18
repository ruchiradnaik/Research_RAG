from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st


def render_chat_history(messages: list[dict[str, Any]]) -> None:
    if not messages:
        st.info("Ask a question to start the conversation.")
        return

    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_message_sources(message)


def render_message_sources(message: dict[str, Any]) -> None:
    metadata = message.get("metadata") or {}
    sources = metadata.get("sources") or []
    if not sources:
        return

    with st.expander("Sources", expanded=False):
        for index, source in enumerate(sources, start=1):
            label = f"{index}. {source['source_type'].title()} | page {source['page_number']}"
            st.markdown(f"**{label}**")
            st.caption(source["content"][:500])

            if source["source_type"] == "figure":
                figure_metadata = source.get("metadata") or {}
                image_path = figure_metadata.get("image_path")
                if image_path and Path(image_path).exists():
                    st.image(image_path, caption=figure_metadata.get("figure_caption") or "Figure")
