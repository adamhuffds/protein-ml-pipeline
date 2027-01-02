"""Database connections and schema management.

One place that knows how to open a connection and how to create the tables. Modules that
load or query data import from here rather than calling psycopg.connect themselves, so
the DSN is resolved in exactly one spot.

Docs: https://www.psycopg.org/psycopg3/docs/
"""

from collections.abc import Iterator
from contextlib import contextmanager
from importlib import resources

import psycopg

from .config import get_settings

# The DDL ships inside the installed package, so it is found the same way whether the
# code runs from a checkout, from a wheel or inside a Docker image.
SCHEMA_RESOURCE = "schema.sql"


def read_schema_sql() -> str:
    """Return the contents of schema.sql from the installed package.

    Modern vs legacy: the old way was os.path.join(os.path.dirname(__file__), ...), which
    assumes the package is an ordinary directory on disk. It breaks for a zipped or
    otherwise non-filesystem import. importlib.resources asks the import system instead.

    Docs: https://docs.python.org/3/library/importlib.resources.html
    """
    return resources.files(__package__).joinpath(SCHEMA_RESOURCE).read_text(encoding="utf-8")


def resolve_dsn(*, test: bool = False) -> str:
    """Return the connection string, as psycopg wants it: a plain str.

    Raises:
        RuntimeError: if the test database was asked for but is not configured.
    """
    settings = get_settings()
    if not test:
        return str(settings.database_url)

    if settings.test_database_url is None:
        raise RuntimeError(
            "TEST_DATABASE_URL is not set; add it to .env (see .env.example)."
        )
    return str(settings.test_database_url)


@contextmanager
def connect(*, test: bool = False) -> Iterator[psycopg.Connection]:
    """Open a connection, committing on success and rolling back on an exception.

    Modern vs legacy: in psycopg2, leaving a `with psycopg2.connect(...)` block committed
    the transaction but left the *connection open*, so code had to close it separately and
    leaked connections when it forgot. psycopg 3 closes it too, which is why this wrapper
    can be this thin.

    Connection pooling (psycopg_pool) is deliberately absent: a script opens one
    connection and exits, and the API only reads its example proteins once, at startup. It
    would be needed if the API ever queried the database on each request.

    Docs: https://www.psycopg.org/psycopg3/docs/basic/usage.html#connection-context
    """
    with psycopg.connect(resolve_dsn(test=test)) as conn:
        yield conn


def apply_schema(conn: psycopg.Connection) -> None:
    """Create the tables, indexes and view if they are not already there.

    Every statement in schema.sql is idempotent, so this is safe to call on every run.
    That is the deliberate alternative to a migration tool: it costs nothing while the
    schema is still being designed. Once the schema has to change *under existing data*,
    Alembic (or plain numbered SQL files) takes over, because `IF NOT EXISTS` will not
    alter a table that already exists in the wrong shape.

    Docs: https://www.psycopg.org/psycopg3/docs/basic/usage.html#passing-parameters
    """
    # execute() sends the whole script; it contains no user input, so there is nothing to
    # parameterise. Never build SQL by string-formatting values in: use %s placeholders,
    # which the loader modules do.
    conn.execute(read_schema_sql())
