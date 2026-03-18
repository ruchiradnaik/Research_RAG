from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from config.settings import get_settings


SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class Database:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.pool = ConnectionPool(
            conninfo=self.settings.postgres_dsn,
            min_size=self.settings.database_pool_min_size,
            max_size=self.settings.database_pool_max_size,
            kwargs={"row_factory": dict_row},
            open=False,
        )

    def open(self) -> None:
        if self.pool.closed:
            self.pool.open(wait=True)

    def close(self) -> None:
        if not self.pool.closed:
            self.pool.close()

    @contextmanager
    def connection(self) -> Iterator:
        self.open()
        with self.pool.connection() as connection:
            yield connection

    def bootstrap(self) -> None:
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        schema_sql = schema_sql.replace(
            "__TEXT_EMBEDDING_DIMENSION__",
            str(self.settings.text_embedding_dimensions),
        )
        schema_sql = schema_sql.replace(
            "__IMAGE_EMBEDDING_DIMENSION__",
            str(self.settings.image_embedding_dimensions),
        )

        with self.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(schema_sql)
            connection.commit()

    def fetch_one(self, query: str, params: Sequence[Any] | None = None) -> dict[str, Any] | None:
        with self.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, params or ())
                return cursor.fetchone()

    def fetch_all(self, query: str, params: Sequence[Any] | None = None) -> list[dict[str, Any]]:
        with self.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, params or ())
                return cursor.fetchall()

    def execute(self, query: str, params: Sequence[Any] | None = None) -> None:
        with self.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, params or ())
            connection.commit()

    def executemany(self, query: str, params_seq: Sequence[Sequence[Any]]) -> None:
        if not params_seq:
            return

        with self.connection() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(query, params_seq)
            connection.commit()


def bootstrap_database() -> None:
    database = Database()
    try:
        database.bootstrap()
    finally:
        database.close()


if __name__ == "__main__":
    bootstrap_database()
