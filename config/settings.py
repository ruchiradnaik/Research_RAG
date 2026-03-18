from functools import lru_cache
from pathlib import Path

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Research RAG"
    environment: str = "development"
    debug: bool = True

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "research_rag"
    postgres_user: str = "research_rag"
    postgres_password: str = "research_rag"
    database_pool_min_size: int = 1
    database_pool_max_size: int = 10

    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    enable_cache: bool = True
    retrieval_cache_ttl_seconds: int = 900
    generation_cache_ttl_seconds: int = 900
    embedding_cache_ttl_seconds: int = 86400
    figure_summary_cache_ttl_seconds: int = 604800

    papers_dir: Path = Field(default=PROJECT_ROOT / "papers")
    figures_dir: Path = Field(default=PROJECT_ROOT / "papers" / "figures")

    text_embedding_dimensions: int = 1536
    image_embedding_dimensions: int = 1024
    ingestion_page_window: int = 10
    embedding_batch_size: int = 32
    chunk_size_chars: int = 1800
    chunk_overlap_chars: int = 250
    min_figure_width: int = 120
    min_figure_height: int = 120
    enable_ocr: bool = True
    tesseract_cmd: str | None = None
    tessdata_prefix: str | None = None

    openai_api_key: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"
    openai_generation_model: str = "gpt-5-mini"
    openai_vision_model: str = "gpt-4.1-mini"
    use_openai_embeddings: bool = True
    use_openai_generation: bool = True
    use_openai_vision_summaries: bool = True
    conversation_history_messages: int = 6
    generation_max_output_tokens: int = 450
    generation_reasoning_effort: str = "minimal"
    generation_verbosity: str = "medium"
    grounded_score_threshold: float = 0.18

    @computed_field
    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @computed_field
    @property
    def redis_url(self) -> str:
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.papers_dir.mkdir(parents=True, exist_ok=True)
    settings.figures_dir.mkdir(parents=True, exist_ok=True)
    return settings
