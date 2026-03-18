# Research RAG Workflow

## Goal

Build an Advanced RAG system in Streamlit that:

- ingests one long research PDF or multiple PDFs together, including documents with 50+ pages,
- extracts both text and graph or figure images from research papers,
- creates text and image embeddings and stores them in PostgreSQL with `pgvector`,
- answers questions only from those papers,
- supports efficient batch processing,
- uses caching to reduce repeated work,
- preserves uploads and chat history across Streamlit reruns.

## Recommended End-to-End Workflow

### 1. Project startup

1. Start PostgreSQL and Redis from `docker-compose.yml`.
2. Load configuration from `config/settings.py`.
3. Initialize database extensions, tables, and indexes from `db/schema.sql`.
4. Open Streamlit through `main.py`.

### 2. Paper upload and registration

1. User uploads one PDF or multiple PDFs from the Streamlit upload page.
2. Store the original file in `papers/`.
3. Compute a file hash to prevent duplicate ingestion.
4. Extract basic metadata such as file size and page count.
5. Insert a `documents` record with status `pending`.
6. Create an ingestion job record so progress can be tracked in the UI.

### 3. Batch ingestion pipeline

1. `core/ingestion/pdf_loader.py` extracts page-level text, layout metadata, and image references.
2. Process the PDF in page windows so 50+ page files do not need to be held fully in memory.
3. `core/ingestion/chunker.py` creates semantic chunks with overlap.
4. `core/vision/figure_extractor.py` extracts graphs, charts, and other embedded figures page by page.
5. `core/vision/ocr.py` runs OCR on extracted figures to capture labels, legends, axes, and annotations.
6. Create a figure summary by combining OCR output, nearby paragraph text, and figure captions from the PDF.
7. Chunk text is normalized and assigned chunk hashes.
8. Figure assets are assigned image hashes so duplicate visuals can be skipped.
9. Existing chunks and figures are skipped when the same content was already processed.
10. Text chunks and figure items are sent to their embedding pipelines in batches for faster throughput.
11. After every page window or chunk batch, persist ingestion progress in PostgreSQL.
12. If ingestion fails mid-run, restart from the last completed checkpoint instead of reprocessing the full PDF.

### 4. Embedding and storage

1. `core/embeddings/embedder.py` sends text chunk batches to the text embedding model.
2. `core/vision/image_embedder.py` sends extracted figures to the image embedding model.
3. Embeddings are written into PostgreSQL in bulk.
4. Each stored text chunk includes:
   - `document_id`
   - `page_number`
   - `chunk_index`
   - `chunk_text`
   - `embedding`
   - retrieval metadata
5. Each stored figure includes:
   - `document_id`
   - `page_number`
   - `figure_index`
   - `image_path`
   - `ocr_text`
   - `figure_caption`
   - `figure_summary`
   - `image_embedding`
6. Use configurable batch sizes so large PDFs can be processed without timeout or memory spikes.
7. Create vector and text-search indexes after ingestion for fast retrieval.

### 5. Retrieval pipeline for chat

1. User submits a question in the chat page.
2. Normalize the query and check Redis for a cached answer or cached query embedding.
3. Classify whether the question is text-heavy, figure-heavy, or mixed.
4. Run hybrid retrieval:
   - vector search in `core/retrieval/vector_search.py`
   - keyword search in `core/retrieval/bm25_search.py`
   - figure search using OCR text, figure summaries, and image embeddings
5. Fuse the result sets with Reciprocal Rank Fusion in `core/retrieval/hybrid.py`.
6. Re-rank the top candidates in `core/retrieval/reranker.py`.
7. Send the best passages and figure context to `core/generation/llm.py`.
8. Return a cited answer to the user, including figure references when relevant.

### 6. Chat persistence

1. Save each conversation in PostgreSQL, not only in `st.session_state`.
2. Store:
   - chat session metadata
   - user messages
   - assistant responses
   - retrieved chunk references
3. On every Streamlit rerun, reload the active session from the database.
4. Use `st.session_state` only for temporary UI state such as selected session ID.

### 7. Cache workflow

Use Redis for the expensive repeated steps:

- query embedding cache
- retrieval result cache
- final answer cache for repeated identical queries
- document hash cache to skip duplicate ingestion
- ingestion progress cache for live UI updates
- OCR and figure-summary cache
- image embedding cache

This keeps the system responsive and avoids unnecessary embedding or retrieval calls.

## Efficient Processing Strategy

Because the system must handle 50+ page PDFs efficiently, the fastest practical design is:

1. Precompute embeddings once during upload or through a background ingestion job.
2. Read and chunk the PDF incrementally instead of loading the entire file at once.
3. Extract figures in the same page window pass instead of scanning the PDF twice.
4. Batch text and image embeddings instead of sending one item at a time.
5. Bulk insert chunk rows, figure rows, and embeddings into PostgreSQL.
6. Skip duplicate files, duplicate chunks, and duplicate figures using hashes.
7. Cache OCR output, image embeddings, query embeddings, and repeated retrieval results in Redis.
8. Use hybrid retrieval plus reranking only on a small candidate set.
9. Save chat history in PostgreSQL so Streamlit reruns do not reset the app state.
10. Persist ingestion checkpoints so long-running jobs can resume safely.

## Suggested Runtime Flow

### Upload flow

`Upload PDF(s) -> hash check -> page count -> create job -> extract page windows -> chunk text + extract figures -> OCR/caption -> batch embed -> bulk store vectors -> mark document ready`

### Chat flow

`Question -> cache lookup -> multimodal retrieval -> rerank -> generate answer -> save response -> display citations`

## Long PDF Handling

For PDFs with 50+ pages, use this ingestion pattern:

1. Read pages in small windows such as 5 to 15 pages at a time.
2. Extract text chunks and figure images immediately for each window.
3. Run OCR and caption enrichment for extracted figures.
4. Send text and image batches to the embedding models in configurable batch sizes.
5. Commit results after each completed batch.
6. Update job progress with:
   - total pages
   - processed pages
   - total chunks
   - embedded chunks
   - extracted figures
   - embedded figures
7. Resume from the last successful batch if the process stops unexpectedly.

## Multimodal Handling

For research papers with graphs and diagrams, the retrieval pipeline should not depend on raw image embeddings alone. The better approach is:

1. Extract the figure image from the PDF.
2. Capture OCR text from labels, legends, and axes.
3. Capture the nearby paragraph and figure caption.
4. Build a structured figure summary.
5. Store both the image embedding and the text representation.

This gives the chatbot a better chance of answering questions like:

- "What does the accuracy graph show?"
- "How does Figure 3 compare training and validation loss?"
- "Which chart reports the highest recall?"

## Folder Responsibility Mapping

- `config/`: environment variables, model names, batch sizes, retrieval thresholds
- `db/`: PostgreSQL connection handling, schema, session persistence
- `core/ingestion/`: PDF parsing and chunk generation
- `core/embeddings/`: embedding creation and bulk vector writes
- `core/vision/`: figure extraction, OCR, figure summaries, image embeddings
- `core/retrieval/`: vector search, BM25, fusion, reranking
- `core/generation/`: final answer generation with citations
- `core/cache/`: Redis caching helpers
- `app/pages/`: upload page and chatbot page
- `app/components/`: reusable Streamlit UI blocks
- `papers/`: raw uploaded research papers

## Recommended Milestones

1. Create schema and database connections.
2. Build upload plus long-PDF ingestion pipeline with progress tracking.
3. Add figure extraction, OCR, and figure-summary generation.
4. Store text and image vectors in PostgreSQL and verify retrieval on 50+ page sample PDFs.
5. Add multimodal hybrid retrieval and reranking.
6. Add Streamlit chat UI with persistent sessions.
7. Add Redis caching and ingestion deduplication.
8. Add checkpoint recovery for interrupted ingestion jobs.
9. Add citations, source display, and failure handling.
