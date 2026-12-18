"""Tests for the schema layer: the DDL ships with the package and applies cleanly."""

import psycopg
import pytest

from protein_ml_pipeline.db import apply_schema, read_schema_sql

# Everything the pipeline reads or writes. Named explicitly so that deleting an object
# from schema.sql by accident fails a test instead of surfacing later as a missing table.
EXPECTED_TABLES = {
    "esol_measurements",
    "uniprot_proteins",
    "uniprot_locus_names",
    "protparam_features",
}
EXPECTED_VIEWS = {"esol_with_sequence"}


def test_schema_sql_is_packaged() -> None:
    """schema.sql is readable through the import system, not just from the checkout.

    This is the src-layout argument applied to a data file: the DDL is only genuinely
    part of the package if the *installed* distribution carries it. If uv's build backend
    ever stops including .sql files, this fails here rather than inside a Docker image.
    """
    sql = read_schema_sql()
    assert "CREATE TABLE IF NOT EXISTS esol_measurements" in sql


def test_apply_schema_creates_expected_objects(db_conn: psycopg.Connection) -> None:
    """The fixture already applied the schema; check what it produced."""
    tables = {
        row[0]
        for row in db_conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
        )
    }
    views = {
        row[0]
        for row in db_conn.execute(
            "SELECT table_name FROM information_schema.views WHERE table_schema = 'public'"
        )
    }

    assert EXPECTED_TABLES <= tables
    assert EXPECTED_VIEWS <= views


def test_apply_schema_is_idempotent(db_conn: psycopg.Connection) -> None:
    """Applying the schema again changes nothing and raises nothing.

    This is the property that lets every ingest run start with apply_schema() instead of
    needing a migration step, so it is worth proving rather than assuming.
    """
    db_conn.execute(
        "INSERT INTO uniprot_proteins (accession, sequence) VALUES (%s, %s)",
        ("P00393", "MTTPLKK"),
    )

    apply_schema(db_conn)  # second application

    # The row survived, so no table was dropped and recreated behind our backs.
    count = db_conn.execute("SELECT count(*) FROM uniprot_proteins").fetchone()
    assert count is not None and count[0] == 1


def test_locus_names_cascade_from_proteins(db_conn: psycopg.Connection) -> None:
    """Deleting a protein takes its locus names with it.

    The ON DELETE CASCADE matters for re-ingest: a protein withdrawn from UniProt must not
    leave orphaned locus rows behind that would still satisfy the join in the view.
    """
    db_conn.execute(
        "INSERT INTO uniprot_proteins (accession, sequence) VALUES (%s, %s)",
        ("P00393", "MTTPLKK"),
    )
    db_conn.execute(
        "INSERT INTO uniprot_locus_names (accession, locus_name) VALUES (%s, %s), (%s, %s)",
        ("P00393", "b1109", "P00393", "JW1095"),
    )

    db_conn.execute("DELETE FROM uniprot_proteins WHERE accession = %s", ("P00393",))

    count = db_conn.execute("SELECT count(*) FROM uniprot_locus_names").fetchone()
    assert count is not None and count[0] == 0


def test_view_joins_measurements_to_sequences(db_conn: psycopg.Connection) -> None:
    """The view joins on b_number and drops rows with no measured solubility."""
    db_conn.execute(
        "INSERT INTO uniprot_proteins (accession, sequence, sequence_length) "
        "VALUES (%s, %s, %s)",
        ("P00393", "MTTPLKK", 7),
    )
    db_conn.execute(
        "INSERT INTO uniprot_locus_names (accession, locus_name) VALUES (%s, %s)",
        ("P00393", "b1109"),
    )
    db_conn.execute(
        "INSERT INTO esol_measurements (jw_id, eck_number, b_number, solubility_pct) "
        "VALUES (%s, %s, %s, %s), (%s, %s, %s, %s)",
        # One flat sequence of parameters, in placeholder order: the measured, joinable
        # row first, then an unmeasured row that must not reach the view.
        ("JW1095", "ECK1111", "b1109", 32.0, "JW9999", "ECK9999", "b1109", None),
    )

    rows = db_conn.execute(
        "SELECT jw_id, accession, solubility_pct, sequence FROM esol_with_sequence"
    ).fetchall()

    assert rows == [("JW1095", "P00393", 32.0, "MTTPLKK")]


def test_solubility_above_100_is_stored_unchanged(db_conn: psycopg.Connection) -> None:
    """Out-of-range measurements are kept as published.

    229 of the 3,173 eSOL measurements exceed 100%. Clipping them is a defensible
    modelling choice, but it belongs downstream in code we can point at, not silently in
    the ingest layer. This test pins that intent so a future "helpful" CHECK constraint
    has to argue with a failing test.
    """
    db_conn.execute(
        "INSERT INTO esol_measurements (jw_id, eck_number, b_number, solubility_pct) "
        "VALUES (%s, %s, %s, %s)",
        ("JW0001", "ECK0001", "b0001", 147.0),
    )

    value = db_conn.execute(
        "SELECT solubility_pct FROM esol_measurements WHERE jw_id = %s", ("JW0001",)
    ).fetchone()
    assert value is not None and value[0] == pytest.approx(147.0)
