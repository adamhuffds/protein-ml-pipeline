"""Load the eSOL solubility dataset into Postgres.

Source: https://dbarchive.biosciencedbc.jp/en/esol/data-1.html
eSOL (c) Hideki Taguchi (Tokyo Institute of Technology),
licensed under CC Attribution-Share Alike 2.1 Japan.

The published file is a 28-column CSV of 4,132 E. coli K-12 proteins, 3,173 of which
carry a measured solubility percentage (Niwa et al., PNAS 2009).

Run it with:

    uv run python -m protein_ml_pipeline.ingest.esol
"""

import csv
import logging
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from ..config import get_settings
from ..db import apply_schema, connect

logger = logging.getLogger(__name__)

# Published CSV header -> schema column. Written out in full on purpose: the published
# headers contain spaces, brackets and units, so there is no rule that derives one from
# the other. Being explicit also makes this dict the contract with the upstream file, and
# _check_headers below fails loudly if eSOL ever re-releases with different names.
COLUMN_MAP: dict[str, str] = {
    "JW_ID": "jw_id",
    "ECK number": "eck_number",
    "B number": "b_number",
    "Gene name K-12": "gene_name",
    "Locus name K-12": "locus_name",
    "Synonyms of locus names K-12": "locus_synonyms",
    "Solubility (%)": "solubility_pct",
    "Yield (uM)": "yield_um",
    "Yield (ug/ml)": "yield_ug_ml",
    "Minus Sol (%)": "minus_sol_pct",
    "TF Sol (%)": "tf_sol_pct",
    "GroE Sol (%)": "groe_sol_pct",
    "KJE Sol (%)": "kje_sol_pct",
    "Minus Yield (uM)": "minus_yield_um",
    "TF Yield (uM)": "tf_yield_um",
    "GroE Yield (uM)": "groe_yield_um",
    "KJE Yield (uM)": "kje_yield_um",
    "Minus Yield (ug/ml)": "minus_yield_ug_ml",
    "TF Yield (ug/ml)": "tf_yield_ug_ml",
    "GroE Yield (ug/ml)": "groe_yield_ug_ml",
    "KJE Yield (ug/ml)": "kje_yield_ug_ml",
    "Calculated MW (kDa)": "calculated_mw_kda",
    "Calculated pI": "calculated_pi",
    "Type of gene product": "gene_product_type",
    "Gene product description": "gene_product_description",
    "Cell location": "cell_location",
    "Structure (PDB) ID": "pdb_id",
    "SCOP assignment": "scop_assignment",
}

# Schema columns that are `double precision`; everything else stays text.
NUMERIC_COLUMNS: frozenset[str] = frozenset(
    {
        "solubility_pct",
        "yield_um",
        "yield_ug_ml",
        "minus_sol_pct",
        "tf_sol_pct",
        "groe_sol_pct",
        "kje_sol_pct",
        "minus_yield_um",
        "tf_yield_um",
        "groe_yield_um",
        "kje_yield_um",
        "minus_yield_ug_ml",
        "tf_yield_ug_ml",
        "groe_yield_ug_ml",
        "kje_yield_ug_ml",
        "calculated_mw_kda",
        "calculated_pi",
    }
)

# Insertion order for every statement below. dicts preserve insertion order in Python
# 3.7+, so this stays aligned with COLUMN_MAP without a second list to keep in sync.
SCHEMA_COLUMNS: tuple[str, ...] = tuple(COLUMN_MAP.values())

TABLE = "esol_measurements"
CONFLICT_KEY = "jw_id"


def _check_headers(found: list[str]) -> None:
    """Fail if the CSV's headers are not exactly the ones we know how to map.

    A silent mismatch is the dangerous case: an unmapped column would be dropped without
    comment, and a renamed one would arrive as all-NULL. Both would look like a modelling
    problem much later on.
    """
    expected = set(COLUMN_MAP)
    actual = set(found)
    if actual == expected:
        return

    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    raise ValueError(
        f"eSOL CSV headers do not match the expected 28 columns. "
        f"Missing: {missing}. Unexpected: {unexpected}. "
        "If eSOL has published a new release, update COLUMN_MAP and schema.sql together."
    )


def _convert(column: str, raw: str) -> Any:
    """Convert one published field to its database value.

    Empty becomes None, which psycopg sends as SQL NULL. Everything else is returned as
    text, or parsed as a float for the numeric columns.

    Note what is *not* happening: no clipping of solubility above 100%, no dropping of
    rows, no rounding. Those are modelling decisions for step 3.

    Raises:
        ValueError: if a numeric column holds something unparseable. Deliberately strict:
            every numeric field in the 2012 release is either blank or a plain number, so
            anything else means the file changed and we should look at it rather than
            coerce it to NULL and carry on.
    """
    value = raw.strip()
    if not value:
        return None
    if column in NUMERIC_COLUMNS:
        return float(value)
    return value


def read_rows(path: Path) -> list[tuple[Any, ...]]:
    """Read the eSOL CSV into rows ordered to match SCHEMA_COLUMNS.

    csv.DictReader rather than pandas on purpose: pandas turns blank fields into NaN, and
    NaN is not NULL. Converting back reliably is fiddly, and getting it wrong stores the
    float NaN in a `double precision` column, where it compares unequal to everything
    including itself. Explicit conversion avoids the whole class of bug. pandas earns its
    place in step 3, on feature tables that have no missing-value ambiguity.

    Docs: https://docs.python.org/3/library/csv.html#csv.DictReader
    """
    with path.open(newline="", encoding="utf-8") as handle:
        # newline="" is required by the csv module: it does its own newline handling, and
        # letting Python translate newlines first corrupts fields containing line breaks.
        reader = csv.DictReader(handle)
        _check_headers(list(reader.fieldnames or []))

        rows: list[tuple[Any, ...]] = []
        for line_number, record in enumerate(reader, start=2):  # row 1 is the header
            try:
                rows.append(
                    tuple(
                        _convert(schema_col, record[published_col])
                        for published_col, schema_col in COLUMN_MAP.items()
                    )
                )
            except ValueError as exc:
                raise ValueError(f"{path}: line {line_number}: {exc}") from exc

    return rows


def _upsert_statement() -> sql.Composed:
    """Build the INSERT ... ON CONFLICT DO UPDATE for all 28 columns.

    Composed with psycopg.sql rather than an f-string. The identifiers here are our own
    constants, so this is not an injection risk today, but sql.Identifier is the habit
    worth having: it quotes and escapes names correctly, and the day a column name comes
    from a variable the code is already safe. Values always go through %s placeholders.

    DO UPDATE rather than DO NOTHING so that re-running after a corrected eSOL release
    actually refreshes the values, instead of silently keeping the old ones.

    Docs: https://www.psycopg.org/psycopg3/docs/api/sql.html
          https://www.postgresql.org/docs/16/sql-insert.html#SQL-ON-CONFLICT
    """
    updatable = [c for c in SCHEMA_COLUMNS if c != CONFLICT_KEY]
    return sql.SQL(
        "INSERT INTO {table} ({columns}) VALUES ({placeholders}) "
        "ON CONFLICT ({key}) DO UPDATE SET {assignments}"
    ).format(
        table=sql.Identifier(TABLE),
        columns=sql.SQL(", ").join(sql.Identifier(c) for c in SCHEMA_COLUMNS),
        placeholders=sql.SQL(", ").join(sql.Placeholder() for _ in SCHEMA_COLUMNS),
        key=sql.Identifier(CONFLICT_KEY),
        # EXCLUDED is the row Postgres tried and failed to insert, so this copies the
        # incoming values over the stored ones.
        assignments=sql.SQL(", ").join(
            sql.SQL("{col} = EXCLUDED.{col}").format(col=sql.Identifier(c)) for c in updatable
        ),
    )


def upsert_rows(conn: psycopg.Connection, rows: list[tuple[Any, ...]]) -> int:
    """Insert or update every row, returning the number affected.

    executemany sends the whole batch; psycopg 3 pipelines it, which is fast enough for
    4,132 rows. For a dataset large enough that this matters, the pattern is COPY into an
    unlogged temporary table followed by one INSERT ... SELECT ... ON CONFLICT. That is
    the step-12 upgrade if a bigger source (NESG, Meltome) needs it, and it is more
    machinery than this earns today.

    Docs: https://www.psycopg.org/psycopg3/docs/basic/copy.html
    """
    if not rows:
        return 0

    with conn.cursor() as cur:
        cur.executemany(_upsert_statement(), rows)
        return cur.rowcount


def load_esol(conn: psycopg.Connection, path: Path) -> int:
    """Read the CSV at `path` and upsert it into esol_measurements."""
    rows = read_rows(path)
    affected = upsert_rows(conn, rows)
    logger.info("eSOL: read %d rows from %s, upserted %d", len(rows), path, affected)
    return affected


def main() -> None:
    """Entry point for `python -m protein_ml_pipeline.ingest.esol`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    path = settings.esol_csv
    if not path.exists():
        raise SystemExit(
            f"{path} not found. Download the eSOL release and unzip it there first; "
            "see docs/build-log.md."
        )

    with connect() as conn:
        apply_schema(conn)
        count = load_esol(conn, path)

    measured = "with a solubility value" if count else ""
    logger.info("done: %d rows in %s %s", count, TABLE, measured)


if __name__ == "__main__":
    main()
