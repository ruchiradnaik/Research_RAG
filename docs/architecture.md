# Research RAG Architecture

## Architecture Goal

Design an Advanced multimodal RAG system that is efficient for one or more research PDFs, including long documents with 50+ pages, and supports both textual content and graph or figure images.

## High-Level Architecture

```mermaid
flowchart TD
    A["Streamlit UI"] --> B["Upload Page"]
    A --> C["Chat Page"]

    B --> D["Ingestion Job Manager"]
    D --> E["Background Ingestion Worker"]
    E --> F["PDF Loader"]
    F --> G["Text Chunker"]
    F --> H["Figure Extractor"]
    H --> I["OCR + Caption Builder"]
    G --> J["Text Batch Embedder"]
    I --> K["Image Batch Embedder"]
    J --> L["PostgreSQL + pgvector"]
    K --> L
    D --> RC["Redis Cache"]
    E --> L
    E --> RC

    C --> M["Query Processor"]
    M --> RC
    M --> N["Text Vector Search"]
    M --> O["BM25 Search"]
    M --> P["Figure Search"]
    N --> L
    O --> L
    P --> L
    N --> Q["Hybrid Fusion"]
    O --> Q
    P --> Q
    Q --> R["Reranker"]
    R --> S["LLM or VLM Answer Generator"]
    S --> T["Answer with Citations"]

    C --> U["Chat Session Store"]
    U --> L
    S --> U
```

## Core Components

### 1. Streamlit application

Responsible for:

- document upload,
- ingestion progress display,
- chat interaction,
- session switching,
- citation display,
- figure preview display when an answer references a graph or chart.

Suggested files:

- `main.py`
- `app/pages/1_upload.py`
- `app/pages/2_chat.py`
- `app/components/chat_ui.py`
- `app/components/sidebar.py`

### 2. Ingestion layer

Responsible for converting PDFs into searchable text chunks and extracting figure assets.

Pipeline:

1. Read PDF text page by page.
2. Clean headers, footers, and whitespace.
3. Split into overlapping chunks.
4. Attach document and page metadata.
5. Extract figure images and their page metadata.
6. Batch text and figure items for embedding.
7. Commit progress incrementally for long PDFs.

Suggested files:

- `core/ingestion/pdf_loader.py`
- `core/ingestion/chunker.py`

For 50+ page PDFs, this layer should work in a streaming or windowed fashion rather than loading the full document into memory at once.

### 3. Vision layer

Responsible for turning graphs and images into retrievable knowledge.

Recommended flow:

1. Extract the figure image from the PDF.
2. Run OCR to capture labels, legends, axes, and annotations.
3. Read the nearby paragraph and figure caption from the PDF text.
4. Build a structured figure summary.
5. Generate an image embedding for the extracted figure.

Suggested files:

- `core/vision/figure_extractor.py`
- `core/vision/ocr.py`
- `core/vision/image_embedder.py`

This is important because research-paper questions often refer to charts and graphs that are not fully explained by text chunks alone.

### 4. Embedding layer

Responsible for efficient text and image vector generation and storage.

Key design choices:

- batch requests to reduce latency,
- tune batch size for long documents,
- support retry logic,
- store embedding metadata with each text chunk and figure,
- skip already embedded chunks using hashes,
- skip already embedded figures using hashes,
- commit inserts incrementally so a failure does not lose the full run.

Suggested file:

- `core/embeddings/embedder.py`

### 5. Retrieval layer

Responsible for multimodal Advanced RAG retrieval quality.

Recommended approach:

- `vector_search.py`: semantic similarity search over text chunks through `pgvector`
- `bm25_search.py`: keyword retrieval for exact terminology
- figure retrieval: search over figure summaries, OCR text, and image embeddings
- `hybrid.py`: combine results with Reciprocal Rank Fusion
- `reranker.py`: improve final passage ordering before generation

This is a strong Advanced RAG pattern without making the system unnecessarily complex.

For larger PDFs, retrieve a moderately wide candidate set first, then rerank only the top subset to keep latency predictable.

### 6. Generation layer

Responsible for answer synthesis.

Responsibilities:

- build a grounded prompt,
- pass only top-ranked passages and figure summaries,
- generate answers with citations,
- avoid unsupported claims outside the documents.

Suggested file:

- `core/generation/llm.py`

If a vision-capable model is available, the answer generator can also consume the raw extracted figure image for figure-specific questions. If not, figure summaries plus OCR text are still a strong fallback.

### 7. Cache layer

Responsible for speed and repeatability.

Use Redis to cache:

- query embeddings,
- retrieval outputs,
- final answers for repeated queries,
- ingestion deduplication metadata,
- upload or ingestion progress for the UI,
- OCR outputs,
- image embeddings,
- figure summaries.

Suggested file:

- `core/cache/redis_cache.py`

### 8. Database layer

PostgreSQL is the system of record.

Use it for:

- document metadata,
- chunk storage,
- vector embeddings,
- figure storage,
- image embeddings,
- chat sessions,
- chat messages,
- ingestion jobs,
- ingestion checkpoints.

Suggested files:

- `db/schema.sql`
- `db/database.py`

## Recommended Data Model

### `documents`

- `id`
- `file_name`
- `file_path`
- `file_hash`
- `page_count`
- `status`
- `uploaded_at`
- `processed_at`

### `chunks`

- `id`
- `document_id`
- `page_number`
- `chunk_index`
- `chunk_text`
- `chunk_hash`
- `embedding`
- `token_count`
- `created_at`

### `figures`

- `id`
- `document_id`
- `page_number`
- `figure_index`
- `image_path`
- `image_hash`
- `ocr_text`
- `figure_caption`
- `figure_summary`
- `image_embedding`
- `created_at`

### `chat_sessions`

- `id`
- `title`
- `created_at`
- `updated_at`

### `chat_messages`

- `id`
- `session_id`
- `role`
- `content`
- `source_chunk_ids`
- `source_figure_ids`
- `created_at`

### `ingestion_jobs`

- `id`
- `document_id`
- `status`
- `total_pages`
- `processed_pages`
- `processed_chunks`
- `processed_figures`
- `last_completed_page`
- `started_at`
- `finished_at`
- `error_message`

## Retrieval Architecture

The retrieval stack should follow this order:

1. Generate or fetch cached query embedding.
2. Run text vector retrieval in PostgreSQL.
3. Run BM25 or full-text retrieval in PostgreSQL.
4. Run figure retrieval against OCR text, figure summaries, and image embeddings.
5. Merge candidates with RRF.
6. Re-rank the top results.
7. Send only the best chunks and figures to the answer model.

This improves answer quality over plain vector search and fits the "Advanced RAG" requirement.

## Persistence Strategy

To prevent Streamlit reruns from clearing the app:

- store uploaded document records in PostgreSQL,
- store every chat session and message in PostgreSQL,
- reload the active session during page render,
- use Streamlit state only for current UI selections.

That gives persistent chats even when the app reruns.

## Performance Strategy

### Keep ingestion fast

- process PDFs only once,
- parse large PDFs page by page or in small windows,
- hash files and chunks,
- hash figures,
- embed text and images in batches,
- bulk insert chunk and figure rows,
- save checkpoints after each batch,
- index vectors after data load.

### Keep chat fast

- cache query embeddings in Redis,
- cache repeated retrieval results,
- keep reranking to a small top-N candidate set,
- limit context window to the highest-value chunks and figures.

## Long PDF Design Notes

For 50+ page PDFs, the architecture should assume ingestion is a job, not a single UI action. The Streamlit page should trigger the job and poll for progress, while PostgreSQL and Redis hold the durable and fast-changing state respectively. This keeps the interface responsive even when extraction and embedding take time.

## Multi-PDF Design Notes

The same pipeline should work for a single long PDF or several PDFs together. Each document should keep its own metadata and embeddings, while retrieval can search across the whole uploaded corpus or a user-selected subset of documents.

## Recommended Deployment Shape

For local development:

- Streamlit app
- PostgreSQL with `pgvector`
- Redis

For this project, `docker-compose.yml` is enough to run PostgreSQL and Redis while Streamlit runs from Python.
