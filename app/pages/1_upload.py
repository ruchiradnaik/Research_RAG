from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from app.services import ResearchRAGAppService


service = ResearchRAGAppService()


st.title("Upload Research PDFs")
st.write("Upload one or more PDFs and ingest them into PostgreSQL with text chunks and extracted figures.")

uploaded_files = st.file_uploader(
    "Choose research PDFs",
    type=["pdf"],
    accept_multiple_files=True,
)
force_reprocess = st.checkbox("Force reprocess if the same file was already ingested", value=False)

if st.button("Ingest uploaded PDFs", type="primary", disabled=not uploaded_files):
    with TemporaryDirectory() as temp_dir:
        temp_paths: list[Path] = []
        for uploaded_file in uploaded_files:
            temp_path = Path(temp_dir) / uploaded_file.name
            temp_path.write_bytes(uploaded_file.getbuffer())
            temp_paths.append(temp_path)

        with st.spinner("Ingesting PDFs into the research corpus..."):
            results = service.ingest_files(temp_paths, force_reprocess=force_reprocess)

    for result in results:
        st.success(
            f"{result.file_name}: status={result.status}, pages={result.page_count}, "
            f"chunks={result.chunk_count}, figures={result.figure_count}"
        )

st.subheader("Document Inventory")
documents = service.list_documents()
if documents:
    st.dataframe(
        documents,
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("No documents have been ingested yet.")
