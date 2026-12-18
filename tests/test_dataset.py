"""Tests for the label-cleaning rules in dataset.py.

Most tests build a small DataFrame by hand and call clean() directly: no database, and
each rule is visible in the rows that exercise it. One test at the end runs the real
query against the test database to check the SQL and the column names.
"""

import pandas as pd
import psycopg
import pytest

from protein_ml_pipeline.dataset import (
    MAX_SEQUENCE_LENGTH,
    MW_TOLERANCE,
    SOLUBILITY_CAP,
    TARGET,
    clean,
    load_training_set,
)
from protein_ml_pipeline.features.protparam import (
    FEATURE_COLUMNS,
    build_features,
    compute_features,
)

SEQUENCE = "MTTPLKKIVIVGGGAGGLE"
FEATURES = compute_features(SEQUENCE)
TRUE_MW_KDA = FEATURES["molecular_weight"] / 1000


def _row(
    jw_id: str,
    accession: str,
    solubility: float,
    *,
    mw_kda: float | None = TRUE_MW_KDA,
    has_features: bool = True,
    length: int | None = None,
) -> dict:
    """One row shaped like read_labelled()'s output. By default it passes every check."""
    features = FEATURES if has_features else dict.fromkeys(FEATURE_COLUMNS)
    if length is not None:
        features = {**features, "length": length}
    return {
        "jw_id": jw_id,
        "accession": accession,
        "solubility_pct": solubility,
        "calculated_mw_kda": mw_kda,
        "has_features": has_features,
        **features,
    }


def _frame(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def test_clean_row_passes_through_unchanged() -> None:
    dataset, report = clean(_frame(_row("JW1", "P1", 42.0)))

    assert dataset[TARGET].tolist() == [42.0]
    assert report.final_rows == 1
    assert set(FEATURE_COLUMNS) <= set(dataset.columns)


def test_solubility_above_cap_is_clipped() -> None:
    dataset, report = clean(_frame(_row("JW1", "P1", 147.0), _row("JW2", "P2", 99.0)))

    assert dataset[TARGET].tolist() == [SOLUBILITY_CAP, 99.0]
    assert report.clipped == 1


def test_row_without_features_is_dropped() -> None:
    dataset, report = clean(
        _frame(_row("JW1", "P1", 50.0), _row("JW2", "P2", 50.0, has_features=False))
    )

    assert dataset["accession"].tolist() == ["P1"]
    assert report.dropped_no_features == 1


@pytest.mark.parametrize(
    ("relative_offset", "kept"),
    [(0.0, True), (MW_TOLERANCE * 0.8, True), (MW_TOLERANCE * 1.2, False), (-0.5, False)],
)
def test_molecular_weight_check(relative_offset: float, kept: bool) -> None:
    """A published MW within the tolerance keeps the row; outside it, in either
    direction, the label describes a different construct and is dropped."""
    published = TRUE_MW_KDA / (1 + relative_offset)  # computed MW is off by the offset
    dataset, report = clean(_frame(_row("JW1", "P1", 50.0, mw_kda=published)))

    assert (len(dataset) == 1) is kept
    assert report.dropped_mw_mismatch == (0 if kept else 1)


def test_missing_published_mw_is_dropped() -> None:
    """The join cannot be verified without it, so the row does not get the benefit of
    the doubt."""
    dataset, report = clean(_frame(_row("JW1", "P1", 50.0, mw_kda=None)))
    assert dataset.empty
    assert report.dropped_mw_mismatch == 1


@pytest.mark.parametrize(
    ("length", "kept"),
    [(MAX_SEQUENCE_LENGTH - 1, True), (MAX_SEQUENCE_LENGTH, True), (MAX_SEQUENCE_LENGTH + 1, False)],
)
def test_sequences_past_the_context_limit_are_dropped(length: int, kept: bool) -> None:
    """The boundary itself is kept: ESM-2 takes MAX_SEQUENCE_LENGTH residues plus BOS
    and EOS, so a sequence of exactly that length still fits."""
    dataset, report = clean(_frame(_row("JW1", "P1", 50.0, length=length)))

    assert (len(dataset) == 1) is kept
    assert report.dropped_too_long == (0 if kept else 1)


def test_duplicate_measurements_are_averaged() -> None:
    """Two labels for one sequence become one row, with the provenance kept."""
    dataset, report = clean(_frame(_row("JW2", "P1", 40.0), _row("JW1", "P1", 60.0)))

    assert len(dataset) == 1
    row = dataset.iloc[0]
    assert row[TARGET] == pytest.approx(50.0)
    assert row["n_measurements"] == 2
    assert row["jw_ids"] == "JW1,JW2"
    assert report.merged_duplicates == 1


def test_averaging_happens_after_clipping() -> None:
    """140% and 60% average to 80, not to (140 + 60) / 2 = 100 clipped to 100."""
    dataset, _ = clean(_frame(_row("JW1", "P1", 140.0), _row("JW2", "P1", 60.0)))
    assert dataset[TARGET].tolist() == [pytest.approx(80.0)]


def test_report_adds_up() -> None:
    """Every input row is accounted for by exactly one step or the output."""
    _, report = clean(
        _frame(
            _row("JW1", "P1", 120.0),
            _row("JW2", "P1", 30.0),
            _row("JW3", "P2", 10.0, has_features=False),
            _row("JW4", "P3", 10.0, mw_kda=TRUE_MW_KDA * 2),
            _row("JW5", "P4", 70.0),
            _row("JW6", "P5", 70.0, length=MAX_SEQUENCE_LENGTH + 1),
        )
    )

    assert report.labelled_rows == 6
    assert report.labelled_rows == (
        report.dropped_no_features
        + report.dropped_mw_mismatch
        + report.dropped_too_long
        + report.merged_duplicates
        + report.final_rows
    )
    assert (report.clipped, report.final_rows) == (1, 2)


# --------------------------------------------------------------------------- database


def test_load_training_set_end_to_end(db_conn: psycopg.Connection) -> None:
    """The query, the LEFT JOIN and the cleaning together, on rows inserted directly."""
    db_conn.execute(
        "INSERT INTO uniprot_proteins (accession, sequence) VALUES (%s, %s), (%s, %s)",
        ("P00393", SEQUENCE, "P0SELENO", "MKUAL"),
    )
    db_conn.execute(
        "INSERT INTO uniprot_locus_names (accession, locus_name) VALUES (%s, %s), (%s, %s)",
        ("P00393", "b1109", "P0SELENO", "b4079"),
    )
    db_conn.execute(
        "INSERT INTO esol_measurements "
        "(jw_id, eck_number, b_number, solubility_pct, calculated_mw_kda) "
        "VALUES (%s, %s, %s, %s, %s), (%s, %s, %s, %s, %s)",
        (
            "JW1095", "ECK1111", "b1109", 132.0, round(TRUE_MW_KDA, 1),
            "JW4040", "ECK4087", "b4079", 20.0, 0.6,
        ),
    )
    build_features(db_conn)

    dataset, report = load_training_set(db_conn)

    assert dataset["accession"].tolist() == ["P00393"]
    assert dataset[TARGET].tolist() == [SOLUBILITY_CAP]
    assert (report.dropped_no_features, report.clipped) == (1, 1)


# --------------------------------------------------------------------------- embeddings


def test_embedding_config_matches_the_module_that_writes_it() -> None:
    """dataset.py duplicates these two constants to avoid importing torch on every run.
    This test is what stops the duplication from drifting."""
    from protein_ml_pipeline.dataset import EMBEDDING_LAYER, EMBEDDING_POOLING
    from protein_ml_pipeline.features.esm import LAYER, POOLING

    assert (EMBEDDING_LAYER, EMBEDDING_POOLING) == (LAYER, POOLING)


def test_attach_embeddings_adds_one_column_per_dimension(db_conn: psycopg.Connection) -> None:
    from protein_ml_pipeline.dataset import attach_embeddings, embedding_columns

    db_conn.execute(
        "INSERT INTO uniprot_proteins (accession, sequence) VALUES (%s, %s)",
        ("P00393", SEQUENCE),
    )
    db_conn.execute(
        "INSERT INTO esm_embeddings "
        "(accession, checkpoint, layer, pooling, dim, embedding) "
        "VALUES (%s, %s, 'last', 'mean', 3, %s::real[])",
        ("P00393", "stub/ckpt", [1.0, 2.0, 3.0]),
    )
    frame = _frame(_row("JW1", "P00393", 50.0))
    cleaned, _ = clean(frame)

    attached, missing = attach_embeddings(db_conn, cleaned, "stub/ckpt")

    assert missing == 0
    assert embedding_columns(attached) == ["emb_0", "emb_1", "emb_2"]
    assert attached["emb_1"].tolist() == [2.0]
    # The ProtParam columns survive, so a combined feature set is a column selection.
    assert "gravy" in attached.columns


def test_rows_without_an_embedding_are_reported(db_conn: psycopg.Connection) -> None:
    """Should never happen, so it is counted rather than ignored: a non-zero count means
    the cleaning rules and the embedding run have drifted apart."""
    from protein_ml_pipeline.dataset import attach_embeddings

    db_conn.execute(
        "INSERT INTO uniprot_proteins (accession, sequence) VALUES (%s, %s), (%s, %s)",
        ("P00393", SEQUENCE, "P00448", SEQUENCE),
    )
    db_conn.execute(
        "INSERT INTO esm_embeddings "
        "(accession, checkpoint, layer, pooling, dim, embedding) "
        "VALUES (%s, %s, 'last', 'mean', 2, %s::real[])",
        ("P00393", "stub/ckpt", [1.0, 2.0]),
    )
    cleaned, _ = clean(_frame(_row("JW1", "P00393", 50.0), _row("JW2", "P00448", 50.0)))

    attached, missing = attach_embeddings(db_conn, cleaned, "stub/ckpt")

    assert missing == 1
    assert attached["accession"].tolist() == ["P00393"]


def test_missing_checkpoint_fails_with_a_useful_message(db_conn: psycopg.Connection) -> None:
    from protein_ml_pipeline.dataset import attach_embeddings

    cleaned, _ = clean(_frame(_row("JW1", "P00393", 50.0)))
    with pytest.raises(RuntimeError, match="no embeddings stored"):
        attach_embeddings(db_conn, cleaned, "stub/never-run")
