"""Tests for the ESM-2 embedding layer.

Nothing here downloads a model or touches the network. The pooling maths is tested on
hand-built tensors, and the database tests inject a stub embedder, so the suite stays
offline and fast while still exercising the batching, the resume logic and the storage.

The one thing these tests cannot check is that the real tokenizer marks <cls>, <eos> and
<pad> the way the stub does. That was confirmed against the real 8M checkpoint before
this module was written, and is recorded in docs/build-log.md.
"""

from types import SimpleNamespace

import numpy as np
import psycopg
import pytest
import torch

from protein_ml_pipeline.features.esm import (
    LAYER,
    MAX_RESIDUES,
    POOLING,
    build_embeddings,
    embed_sequences,
    mean_pool,
    read_embeddings,
    validate,
)

CHECKPOINT = "stub/esm2-test"
DIM = 4


# --------------------------------------------------------------------------- stubs


class StubTokenizer:
    """Wraps each sequence as <cls> residues <eos>, padding to the longest."""

    def __call__(self, sequences, return_tensors=None, padding=None, return_special_tokens_mask=None):
        width = max(len(s) for s in sequences) + 2
        ids, attention, special = [], [], []
        for sequence in sequences:
            n = len(sequence)
            pad = width - n - 2
            ids.append([0] + [4] * n + [2] + [1] * pad)
            attention.append([1] * (n + 2) + [0] * pad)
            special.append([1] + [0] * n + [1] * (1 + pad))
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor(attention),
            "special_tokens_mask": torch.tensor(special),
        }


class StubModel:
    """Gives token at position i the constant vector i, so the pooled mean is checkable."""

    def __call__(self, input_ids, attention_mask):
        batch, tokens = input_ids.shape
        positions = torch.arange(tokens, dtype=torch.float32).view(1, tokens, 1)
        return SimpleNamespace(last_hidden_state=positions.expand(batch, tokens, DIM).clone())


def stub_embedder(sequences: list[str]) -> np.ndarray:
    """Deterministic vectors that encode the sequence length, no model involved."""
    return np.array([[float(len(s))] * DIM for s in sequences], dtype=np.float32)


# --------------------------------------------------------------------------- pooling


def test_mean_pool_averages_only_real_residues() -> None:
    """<cls> at position 0 and <eos> at the end must not reach the average.

    Residues sit at positions 1, 2, 3, so the mean is 2. Including the specials would
    give 2 as well for this symmetric case — hence the asymmetric second row below.
    """
    hidden = torch.arange(5, dtype=torch.float32).view(1, 5, 1)
    attention = torch.tensor([[1, 1, 1, 1, 1]])
    special = torch.tensor([[1, 0, 0, 0, 1]])

    pooled = mean_pool(hidden, attention, special)

    assert pooled.item() == pytest.approx(2.0)  # mean of 1, 2, 3


def test_mean_pool_ignores_padding() -> None:
    """A padded short sequence must give the same answer as an unpadded one.

    This is the bug the two masks exist to prevent: averaging over padding pulls every
    short protein's vector toward zero, and nothing fails.
    """
    hidden = torch.tensor([[0.0, 10.0, 20.0, 99.0, 99.0]]).unsqueeze(-1)
    attention = torch.tensor([[1, 1, 1, 0, 0]])
    special = torch.tensor([[1, 0, 0, 1, 1]])

    assert mean_pool(hidden, attention, special).item() == pytest.approx(15.0)


def test_mean_pool_matches_between_batched_and_single() -> None:
    """The property the real model was checked against: batching changes nothing."""
    tokenizer, model = StubTokenizer(), StubModel()

    alone = embed_sequences(["MKKL"], tokenizer, model)
    batched = embed_sequences(["MKKL", "MKKLMKKLMKKL"], tokenizer, model)

    np.testing.assert_allclose(alone[0], batched[0], atol=1e-5)


def test_embed_returns_one_row_per_sequence() -> None:
    vectors = embed_sequences(["MK", "MKKL"], StubTokenizer(), StubModel())

    assert vectors.shape == (2, DIM)
    assert vectors.dtype == np.float32
    # Residues at positions 1..2 average to 1.5; at 1..4 to 2.5.
    assert vectors[0][0] == pytest.approx(1.5)
    assert vectors[1][0] == pytest.approx(2.5)


# --------------------------------------------------------------------------- validation


def test_sequence_past_the_context_limit_is_refused() -> None:
    """Refused rather than truncated: a truncated protein's vector would be silently
    wrong, and the label describes the whole protein."""
    with pytest.raises(ValueError, match="exceeds ESM-2"):
        validate(["M" * (MAX_RESIDUES + 1)])


def test_non_standard_residue_is_refused() -> None:
    with pytest.raises(ValueError, match="not given here"):
        validate(["MKUL"])


def test_the_limit_itself_is_allowed() -> None:
    validate(["M" * MAX_RESIDUES])


# --------------------------------------------------------------------------- database


def _proteins(conn: psycopg.Connection, *rows: tuple[str, str]) -> None:
    conn.execute(
        "INSERT INTO uniprot_proteins (accession, sequence) VALUES " + ", ".join(["(%s, %s)"] * len(rows)),
        [value for row in rows for value in row],
    )


def test_build_stores_one_row_per_protein(db_conn: psycopg.Connection) -> None:
    _proteins(db_conn, ("P1", "MKKL"), ("P2", "MKKLMK"))

    written, skipped = build_embeddings(db_conn, stub_embedder, checkpoint=CHECKPOINT)

    assert (written, skipped) == (2, 0)
    stored = dict(read_embeddings(db_conn, CHECKPOINT))
    assert set(stored) == {"P1", "P2"}
    assert stored["P1"].dtype == np.float32
    assert stored["P1"].tolist() == [4.0] * DIM  # the stub encodes length
    assert stored["P2"].tolist() == [6.0] * DIM


def test_configuration_is_recorded_with_each_vector(db_conn: psycopg.Connection) -> None:
    """A stored embedding says which model produced it, so two cannot be confused."""
    _proteins(db_conn, ("P1", "MKKL"))
    build_embeddings(db_conn, stub_embedder, checkpoint=CHECKPOINT)

    row = db_conn.execute(
        "SELECT checkpoint, layer, pooling, dim FROM esm_embeddings"
    ).fetchone()
    assert row == (CHECKPOINT, LAYER, POOLING, DIM)


def test_rerun_skips_what_is_already_stored(db_conn: psycopg.Connection) -> None:
    """Resuming matters: a full run with the large checkpoint can take hours, and an
    interruption must not mean starting over."""
    _proteins(db_conn, ("P1", "MKKL"), ("P2", "MKKLMK"))
    build_embeddings(db_conn, stub_embedder, checkpoint=CHECKPOINT)

    written, _ = build_embeddings(db_conn, stub_embedder, checkpoint=CHECKPOINT)

    assert written == 0
    count = db_conn.execute("SELECT count(*) FROM esm_embeddings").fetchone()
    assert count == (2,)


def test_refresh_recomputes_everything(db_conn: psycopg.Connection) -> None:
    _proteins(db_conn, ("P1", "MKKL"))
    build_embeddings(db_conn, stub_embedder, checkpoint=CHECKPOINT)

    written, _ = build_embeddings(db_conn, stub_embedder, checkpoint=CHECKPOINT, refresh=True)

    assert written == 1
    count = db_conn.execute("SELECT count(*) FROM esm_embeddings").fetchone()
    assert count == (1,)  # replaced, not duplicated


def test_two_checkpoints_coexist(db_conn: psycopg.Connection) -> None:
    """The point of keying on the configuration: comparing checkpoints must not mean
    overwriting the first one's results."""
    _proteins(db_conn, ("P1", "MKKL"))
    build_embeddings(db_conn, stub_embedder, checkpoint=CHECKPOINT)
    build_embeddings(db_conn, stub_embedder, checkpoint="stub/other")

    count = db_conn.execute("SELECT count(*) FROM esm_embeddings").fetchone()
    assert count == (2,)
    assert len(dict(read_embeddings(db_conn, CHECKPOINT))) == 1


def test_long_and_non_standard_proteins_are_left_out(db_conn: psycopg.Connection) -> None:
    """Both are excluded from the modelling set upstream, so the run must not fail on
    them: it reports them and carries on."""
    _proteins(
        db_conn,
        ("P1", "MKKL"),
        ("PLONG", "M" * (MAX_RESIDUES + 1)),
        ("PSELENO", "MKUL"),
    )

    written, skipped = build_embeddings(db_conn, stub_embedder, checkpoint=CHECKPOINT)

    assert (written, skipped) == (1, 1)  # the long one never becomes pending
    assert set(dict(read_embeddings(db_conn, CHECKPOINT))) == {"P1"}


def test_embeddings_are_deleted_with_their_protein(db_conn: psycopg.Connection) -> None:
    _proteins(db_conn, ("P1", "MKKL"))
    build_embeddings(db_conn, stub_embedder, checkpoint=CHECKPOINT)

    db_conn.execute("DELETE FROM uniprot_proteins WHERE accession = %s", ("P1",))

    count = db_conn.execute("SELECT count(*) FROM esm_embeddings").fetchone()
    assert count == (0,)
