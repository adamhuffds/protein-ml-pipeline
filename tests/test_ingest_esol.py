"""Tests for the eSOL loader.

These run against a six-row fixture in tests/data/esol_sample.csv rather than the real
4,132-row download. The fixture is committed, so the tests pass on a fresh clone with no
data directory, and it was built to contain each shape that matters: a plain measured
row, a row with the chaperone columns filled, an unmeasured row, a measurement above
100%, and two clones sharing one b-number.
"""

import csv
from pathlib import Path

import psycopg
import pytest

from protein_ml_pipeline.ingest.esol import (
    COLUMN_MAP,
    SCHEMA_COLUMNS,
    load_esol,
    read_rows,
)

SAMPLE_CSV = Path(__file__).parent / "data" / "esol_sample.csv"


def _column(rows: list[tuple], name: str) -> list:
    return [row[SCHEMA_COLUMNS.index(name)] for row in rows]


def _rewrite(path: Path, destination: Path, edit) -> Path:
    """Copy the fixture CSV, applying `edit` to each record. Returns the new path."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        records = [edit(dict(record)) for record in reader]

    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    return destination


# --------------------------------------------------------------------------- parsing


def test_reads_every_row_at_full_width() -> None:
    rows = read_rows(SAMPLE_CSV)
    assert len(rows) == 6
    assert {len(row) for row in rows} == {len(SCHEMA_COLUMNS)}


def test_blank_fields_become_none_not_zero() -> None:
    """An unmeasured protein must be NULL, so it can be excluded rather than counted as 0%.

    This is the bug the loader is shaped to avoid: 959 of the real rows are unmeasured,
    and reading them as 0% would drag the mean down and teach the model that a third of
    E. coli is insoluble.
    """
    rows = read_rows(SAMPLE_CSV)
    assert _column(rows, "solubility_pct") == [32.0, 18.0, None, 147.0, 7.0, 4.0]
    # A blank text column behaves the same way.
    assert _column(rows, "locus_synonyms") == [None] * 6


def test_measurement_above_100_is_preserved() -> None:
    """Ingest stores the published value; clipping is step 3's decision to make."""
    assert 147.0 in _column(read_rows(SAMPLE_CSV), "solubility_pct")


def test_quoted_field_containing_a_comma_survives() -> None:
    rows = read_rows(SAMPLE_CSV)
    assert _column(rows, "scop_assignment")[0] == (
        "54211; Ribosomal protein S5 domain 2-like, variant"
    )


def test_renamed_header_is_rejected(tmp_path: Path) -> None:
    """A changed upstream header fails loudly instead of loading a column of NULLs."""
    altered = tmp_path / "renamed.csv"
    with SAMPLE_CSV.open(newline="", encoding="utf-8") as handle:
        text = handle.read()
    altered.write_text(text.replace("Solubility (%)", "Solubility percent", 1), encoding="utf-8")

    with pytest.raises(ValueError, match="headers do not match"):
        read_rows(altered)


def test_unparseable_number_names_the_line(tmp_path: Path) -> None:
    """A non-numeric measurement raises, and the message says which line to look at.

    Strictness is the point: coercing it to NULL would hide a changed file behind a few
    extra missing values.
    """
    broken = _rewrite(
        SAMPLE_CSV,
        tmp_path / "broken.csv",
        lambda record: {**record, "Solubility (%)": "n.d."}
        if record["JW_ID"] == "JW0003"
        else record,
    )

    with pytest.raises(ValueError, match="line 3"):
        read_rows(broken)


def test_column_map_covers_every_schema_column() -> None:
    """COLUMN_MAP and SCHEMA_COLUMNS cannot drift apart."""
    assert tuple(COLUMN_MAP.values()) == SCHEMA_COLUMNS
    assert len(set(SCHEMA_COLUMNS)) == len(SCHEMA_COLUMNS)  # no duplicate targets


# --------------------------------------------------------------------------- loading


def test_load_inserts_all_rows(db_conn: psycopg.Connection) -> None:
    affected = load_esol(db_conn, SAMPLE_CSV)
    assert affected == 6

    stored = db_conn.execute("SELECT count(*) FROM esol_measurements").fetchone()
    assert stored is not None and stored[0] == 6


def test_load_is_idempotent(db_conn: psycopg.Connection) -> None:
    """Loading twice leaves six rows, not twelve.

    The property that lets ingest be re-run safely after an interrupted load, and the
    reason for ON CONFLICT (jw_id) rather than a plain INSERT.
    """
    load_esol(db_conn, SAMPLE_CSV)
    load_esol(db_conn, SAMPLE_CSV)

    stored = db_conn.execute("SELECT count(*) FROM esol_measurements").fetchone()
    assert stored is not None and stored[0] == 6


def test_reload_updates_changed_values(db_conn: psycopg.Connection, tmp_path: Path) -> None:
    """A corrected release overwrites the stored value.

    This is why the upsert is DO UPDATE and not DO NOTHING: with DO NOTHING, a re-ingest
    after a data correction would appear to succeed and silently keep the stale number.
    """
    load_esol(db_conn, SAMPLE_CSV)
    corrected = _rewrite(
        SAMPLE_CSV,
        tmp_path / "corrected.csv",
        lambda record: {**record, "Solubility (%)": "41"}
        if record["JW_ID"] == "JW0002"
        else record,
    )

    load_esol(db_conn, corrected)

    value = db_conn.execute(
        "SELECT solubility_pct FROM esol_measurements WHERE jw_id = %s", ("JW0002",)
    ).fetchone()
    assert value is not None and value[0] == pytest.approx(41.0)


def test_both_clones_of_a_duplicated_gene_are_kept(db_conn: psycopg.Connection) -> None:
    """b0621 appears twice with different results, and both rows survive.

    Keying on jw_id rather than b_number is what makes this work. Keying on b_number
    would have thrown one measurement away at ingest time, invisibly.
    """
    load_esol(db_conn, SAMPLE_CSV)

    rows = db_conn.execute(
        "SELECT jw_id, solubility_pct FROM esol_measurements "
        "WHERE b_number = %s ORDER BY jw_id",
        ("b0621",),
    ).fetchall()

    assert rows == [("JW0613", 7.0), ("JW0616", 4.0)]


def test_null_is_stored_as_null_not_nan(db_conn: psycopg.Connection) -> None:
    """The unmeasured row is SQL NULL, which `IS NULL` finds and arithmetic skips.

    A float NaN would also be "not a number" but would satisfy `IS NOT NULL`, be counted
    by count(), and poison avg(). Worth asserting at the database boundary rather than
    trusting the Python side.
    """
    load_esol(db_conn, SAMPLE_CSV)

    measured = db_conn.execute(
        "SELECT count(*), avg(solubility_pct) FROM esol_measurements "
        "WHERE solubility_pct IS NOT NULL"
    ).fetchone()
    assert measured is not None
    assert measured[0] == 5
    assert measured[1] == pytest.approx((32 + 18 + 147 + 7 + 4) / 5)
