"""Shared pytest fixtures.

conftest.py is discovered automatically by pytest; fixtures defined here are available to
every test file in this directory without importing anything.

Docs: https://docs.pytest.org/en/stable/reference/fixtures.html#conftest-py
"""

from collections.abc import Iterator
from urllib.parse import urlsplit

import psycopg
import pytest
from pydantic import ValidationError

from protein_ml_pipeline.config import Settings, get_settings
from protein_ml_pipeline.db import apply_schema, resolve_dsn


@pytest.fixture
def settings() -> Settings:
    """The real settings, or skip if the environment is not configured.

    Skipping rather than failing: a checkout with no `.env` is a legitimate state (a fresh
    clone, or CI running only the non-database tests), and a hard failure there would hide
    real breakage behind noise.
    """
    try:
        return get_settings()
    except ValidationError as exc:
        pytest.skip(f"settings not configured (no .env?): {exc.error_count()} field(s) missing")


@pytest.fixture
def db_conn(settings: Settings) -> Iterator[psycopg.Connection]:
    """A connection to the *test* database, with a freshly created empty schema.

    Each test gets empty tables, so tests cannot leak rows into one another and their
    order never matters.
    """
    if settings.test_database_url is None:
        pytest.skip("TEST_DATABASE_URL is not set")

    dsn = resolve_dsn(test=True)

    # Safety rail. The next statement destroys every table in the target database, so
    # refuse to run unless the database is unmistakably the throwaway one. Without this,
    # one mistyped line in .env would drop the ingested data.
    dbname = urlsplit(dsn).path.lstrip("/")
    if not dbname.endswith("_test"):
        pytest.fail(
            f"refusing to reset database {dbname!r}: TEST_DATABASE_URL must name a "
            "database ending in '_test'"
        )

    with psycopg.connect(dsn) as conn:
        # Dropping and recreating the schema is faster and more thorough than dropping
        # tables by name, and it cannot be defeated by a leftover object from an older
        # version of schema.sql.
        conn.execute("DROP SCHEMA public CASCADE")
        conn.execute("CREATE SCHEMA public")
        apply_schema(conn)
        yield conn
