"""Lightweight SQLite migrations for schema upgrades."""

from __future__ import annotations

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine


def _table_exists(engine: Engine, name: str) -> bool:
    return name in inspect(engine).get_table_names()


def _column_exists(engine: Engine, table: str, column: str) -> bool:
    if not _table_exists(engine, table):
        return False
    return column in {c["name"] for c in inspect(engine).get_columns(table)}


def migrate_schema(engine: Engine) -> None:
    """Upgrade legacy single-file / single-source schema if present."""
    if not _table_exists(engine, "data_sources"):
        return

    with engine.begin() as conn:
        conn.execute(text("PRAGMA foreign_keys=OFF"))

        # --- Migrate single-file rows into data_source_files ---
        if _column_exists(engine, "data_sources", "file_path"):
            if not _table_exists(engine, "data_source_files"):
                conn.execute(
                    text(
                        """
                        CREATE TABLE data_source_files (
                            id INTEGER PRIMARY KEY,
                            data_source_id INTEGER NOT NULL REFERENCES data_sources(id) ON DELETE CASCADE,
                            filename VARCHAR(255) NOT NULL,
                            file_path VARCHAR(500) NOT NULL,
                            file_type VARCHAR(50) NOT NULL,
                            size_bytes INTEGER DEFAULT 0,
                            created_at DATETIME
                        )
                        """
                    )
                )
            conn.execute(
                text(
                    """
                    INSERT INTO data_source_files (data_source_id, filename, file_path, file_type, size_bytes, created_at)
                    SELECT id, name, file_path, file_type, COALESCE(size_bytes, 0), created_at
                    FROM data_sources
                    WHERE file_path IS NOT NULL AND file_path != ''
                      AND id NOT IN (SELECT data_source_id FROM data_source_files)
                    """
                )
            )
            _rebuild_data_sources_table(conn)

        # --- Pipeline <-> data source many-to-many ---
        if _column_exists(engine, "pipelines", "data_source_id"):
            if not _table_exists(engine, "pipeline_data_sources"):
                conn.execute(
                    text(
                        """
                        CREATE TABLE pipeline_data_sources (
                            pipeline_id INTEGER NOT NULL REFERENCES pipelines(id) ON DELETE CASCADE,
                            data_source_id INTEGER NOT NULL REFERENCES data_sources(id) ON DELETE CASCADE,
                            PRIMARY KEY (pipeline_id, data_source_id)
                        )
                        """
                    )
                )
            conn.execute(
                text(
                    """
                    INSERT OR IGNORE INTO pipeline_data_sources (pipeline_id, data_source_id)
                    SELECT id, data_source_id FROM pipelines
                    WHERE data_source_id IS NOT NULL
                    """
                )
            )
            _rebuild_pipelines_table(conn)

        conn.execute(text("PRAGMA foreign_keys=ON"))


def _rebuild_data_sources_table(conn) -> None:
    """Drop legacy per-file columns from data_sources."""
    if not _table_exists_on_conn(conn, "data_sources"):
        return
    if not _column_exists_on_conn(conn, "data_sources", "file_path"):
        return
    conn.execute(
        text(
            """
            CREATE TABLE data_sources__new (
                id INTEGER NOT NULL PRIMARY KEY,
                user_id INTEGER NOT NULL,
                name VARCHAR(255) NOT NULL,
                status VARCHAR(50),
                created_at DATETIME,
                FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE
            )
            """
        )
    )
    conn.execute(
        text(
            """
            INSERT INTO data_sources__new (id, user_id, name, status, created_at)
            SELECT id, user_id, name, COALESCE(status, 'ready'), created_at
            FROM data_sources
            """
        )
    )
    conn.execute(text("DROP TABLE data_sources"))
    conn.execute(text("ALTER TABLE data_sources__new RENAME TO data_sources"))


def _rebuild_pipelines_table(conn) -> None:
    """Drop legacy data_source_id column from pipelines."""
    if not _table_exists_on_conn(conn, "pipelines"):
        return
    if not _column_exists_on_conn(conn, "pipelines", "data_source_id"):
        return
    conn.execute(
        text(
            """
            CREATE TABLE pipelines__new (
                id INTEGER NOT NULL PRIMARY KEY,
                user_id INTEGER NOT NULL,
                name VARCHAR(255) NOT NULL,
                pipeline_type VARCHAR(50) NOT NULL,
                llm_provider VARCHAR(50) NOT NULL,
                llm_model VARCHAR(100) NOT NULL,
                embedding_provider VARCHAR(50) NOT NULL,
                embedding_model VARCHAR(100) NOT NULL,
                config JSON,
                status VARCHAR(50),
                error_message TEXT,
                created_at DATETIME,
                FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE
            )
            """
        )
    )
    conn.execute(
        text(
            """
            INSERT INTO pipelines__new (
                id, user_id, name, pipeline_type, llm_provider, llm_model,
                embedding_provider, embedding_model, config, status, error_message, created_at
            )
            SELECT
                id, user_id, name, pipeline_type, llm_provider, llm_model,
                embedding_provider, embedding_model, config, status, error_message, created_at
            FROM pipelines
            """
        )
    )
    conn.execute(text("DROP TABLE pipelines"))
    conn.execute(text("ALTER TABLE pipelines__new RENAME TO pipelines"))


def _table_exists_on_conn(conn, name: str) -> bool:
    row = conn.execute(
        text("SELECT name FROM sqlite_master WHERE type='table' AND name=:n"), {"n": name}
    ).fetchone()
    return row is not None


def _column_exists_on_conn(conn, table: str, column: str) -> bool:
    rows = conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
    return any(r[1] == column for r in rows)
