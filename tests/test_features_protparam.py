"""Tests for the ProtParam feature module.

The pure-function tests check properties that must hold for any sequence (composition
sums to 1, one value per declared column) plus a few values small enough to work out by
hand. They do not re-test Biopython's arithmetic: that is Biopython's job. What they pin
is our use of it, such as the percent-to-fraction conversion.
"""

from pathlib import Path

import psycopg
import pytest

from protein_ml_pipeline.features.protparam import (
    FEATURE_COLUMNS,
    STANDARD_AMINO_ACIDS,
    build_features,
    compute_features,
)
from protein_ml_pipeline.ingest.uniprot import load_uniprot

SAMPLE_TSV = Path(__file__).parent / "data" / "uniprot_sample.tsv"

# A real N-terminal fragment (E. coli ndh, P00393), long enough to touch most residues.
SEQUENCE = "MTTPLKKIVIVGGGAGGLE"


# --------------------------------------------------------------------------- pure function


def test_returns_every_declared_column_in_order() -> None:
    """The dict keys are exactly FEATURE_COLUMNS, which the table and the model rely on."""
    assert tuple(compute_features(SEQUENCE)) == FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 10 + 20


def test_composition_is_fractions_summing_to_one() -> None:
    """Guards the unit trap: Biopython returns percentages, the table stores fractions."""
    features = compute_features(SEQUENCE)
    composition = [features[f"frac_{aa.lower()}"] for aa in STANDARD_AMINO_ACIDS]

    assert sum(composition) == pytest.approx(1.0)
    assert features["frac_g"] == pytest.approx(5 / 19)  # five glycines in 19 residues


def test_hand_checkable_values() -> None:
    features = compute_features("FWYA")
    assert features["length"] == 4
    assert features["aromaticity"] == pytest.approx(0.75)  # F, W and Y out of four


def test_charge_follows_composition() -> None:
    """A lysine-rich peptide is basic, an aspartate-rich one acidic."""
    basic = compute_features("KKKKAG")
    acidic = compute_features("DDDDAG")

    assert basic["isoelectric_point"] > 7 > acidic["isoelectric_point"]
    assert basic["charge_ph7"] > 0 > acidic["charge_ph7"]


@pytest.mark.parametrize("sequence", ["MKXL", "MKUL", ""])
def test_non_standard_or_empty_sequence_is_refused(sequence: str) -> None:
    """X and U are refused, not stripped: features for a sequence that does not exist
    would look valid and be wrong."""
    with pytest.raises(ValueError, match="non-standard"):
        compute_features(sequence)


# --------------------------------------------------------------------------- database


def _count(conn: psycopg.Connection) -> int:
    row = conn.execute("SELECT count(*) FROM protparam_features").fetchone()
    assert row is not None
    return row[0]


def test_build_writes_standard_proteins_and_skips_the_rest(db_conn: psycopg.Connection) -> None:
    load_uniprot(db_conn, SAMPLE_TSV)  # five proteins with standard sequences
    db_conn.execute(
        "INSERT INTO uniprot_proteins (accession, sequence) VALUES (%s, %s)",
        ("P0SELENO", "MKUAL"),  # a selenocysteine, like FdhF
    )

    written, skipped = build_features(db_conn)

    assert (written, skipped) == (5, 1)
    assert _count(db_conn) == 5


def test_build_is_idempotent(db_conn: psycopg.Connection) -> None:
    load_uniprot(db_conn, SAMPLE_TSV)
    build_features(db_conn)
    build_features(db_conn)
    assert _count(db_conn) == 5


def test_rebuild_follows_a_changed_sequence(db_conn: psycopg.Connection) -> None:
    """Features are recomputed from the current sequence, and a protein that gains an X
    loses its row. An upsert would have kept the stale features in both cases."""
    load_uniprot(db_conn, SAMPLE_TSV)
    build_features(db_conn)

    db_conn.execute(
        "UPDATE uniprot_proteins SET sequence = %s WHERE accession = %s", ("MKKL", "P00393")
    )
    db_conn.execute(
        "UPDATE uniprot_proteins SET sequence = %s WHERE accession = %s", ("MKXL", "P00448")
    )
    build_features(db_conn)

    length = db_conn.execute(
        "SELECT length FROM protparam_features WHERE accession = %s", ("P00393",)
    ).fetchone()
    assert length == (4,)
    gone = db_conn.execute(
        "SELECT 1 FROM protparam_features WHERE accession = %s", ("P00448",)
    ).fetchone()
    assert gone is None
