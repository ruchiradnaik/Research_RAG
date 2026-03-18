from __future__ import annotations

import runpy
from pathlib import Path

import streamlit as st

from config.settings import get_settings


PROJECT_ROOT = Path(__file__).resolve().parent
PAGES = {
    "Upload": PROJECT_ROOT / "app" / "pages" / "1_upload.py",
    "Chat": PROJECT_ROOT / "app" / "pages" / "2_chat.py",
}


def main() -> None:
    settings = get_settings()
    st.set_page_config(
        page_title=settings.app_name,
        layout="wide",
    )

    st.sidebar.title(settings.app_name)
    st.sidebar.caption("Multimodal Advanced RAG for research PDFs")
    selected_page = st.sidebar.radio("Navigate", list(PAGES.keys()))

    runpy.run_path(str(PAGES[selected_page]), run_name="__main__")


if __name__ == "__main__":
    main()
