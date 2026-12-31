"""ESM-2 embeddings: one pooled vector per protein, stored in Postgres.

A protein language model is trained to predict masked residues from their context. To do
that well it has to represent what each residue is doing — buried or exposed, in a helix,
part of a binding site — so its internal activations carry structural and biophysical
information that was never labelled by hand. Those activations are the features here.
ProtParam asks "what is this protein made of"; ESM-2 asks "what does this protein look
like to a model that has read 65 million of them".

The model emits one vector per residue. We need one per protein, so the residue vectors
are averaged.

**Averaging is not a preference, it is a requirement.** The obvious alternative is the
model's `pooler_output`, the BERT-style "summary" vector. ESM-2 checkpoints ship no
trained pooler, so transformers initialises it randomly and says so in a load report
almost nobody reads:

    pooler.dense.weight | MISSING | newly initialized

Nothing raises, the tensor has the right shape, and the embeddings are partly noise.

Docs: https://huggingface.co/docs/transformers/en/model_doc/esm
      https://huggingface.co/facebook/esm2_t33_650M_UR50D

Run it with:

    uv run python -m protein_ml_pipeline.features.esm
"""

import argparse
import logging
import time
from collections.abc import Callable, Iterator
from functools import lru_cache

import numpy as np
import psycopg
import torch
from psycopg import sql
from transformers import AutoTokenizer, EsmModel

from ..config import get_settings
from ..db import apply_schema, connect
from .protparam import STANDARD_AMINO_ACIDS, is_standard

logger = logging.getLogger(__name__)

TABLE = "esm_embeddings"

# What is recorded alongside each vector, so a stored embedding is self-describing and
# two configurations can coexist rather than overwrite each other.
LAYER = "last"
POOLING = "mean"

# ESM-2 positions = residues + <cls> + <eos>, so max_position_embeddings of 1026 means
# 1024 residues. Sequences longer than this are excluded from the dataset upstream
# (dataset.MAX_SEQUENCE_LENGTH); this module refuses them rather than silently
# truncating, so the two cannot drift apart unnoticed.
MAX_RESIDUES = 1024

# A callable that turns sequences into one row per sequence. The database functions take
# one of these instead of a model, so tests can inject a stub and stay offline.
Embedder = Callable[[list[str]], np.ndarray]


@lru_cache(maxsize=2)
def load_model(checkpoint: str) -> tuple[AutoTokenizer, EsmModel]:
    """Load the tokenizer and model, downloading the weights on first use.

    Cached because loading is slow and the weights are hundreds of megabytes in memory;
    a second call for the same checkpoint must not pay for it again.

    `EsmModel` rather than `EsmForMaskedLM`: the masked-language-modelling head predicts
    residues, which is what the model was trained to do, not what we want. EsmModel is
    the encoder without that head, and its last hidden state is the representation.

    `model.eval()` turns off dropout. Leaving it on would make the same sequence embed
    differently on every call, which is a genuinely confusing bug to chase.
    """
    logger.info("loading %s (first run downloads the weights)", checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = EsmModel.from_pretrained(checkpoint)
    model.eval()
    return tokenizer, model


def mean_pool(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    special_tokens_mask: torch.Tensor,
) -> torch.Tensor:
    """Average each sequence's residue vectors, ignoring padding and special tokens.

    Two masks are needed, and using only the first is the classic bug:

    * `attention_mask` is 0 on padding — but 1 on <cls> and <eos>, which are not
      residues. Averaging with it alone mixes two meaningless vectors into every protein,
      and the shorter the protein the more they distort it.
    * `special_tokens_mask` is 1 on <cls>, <eos> and <pad>.

    Their combination is 1 exactly on real residues. With it, a sequence embedded alone
    and the same sequence embedded in a padded batch agree to about 6e-7 — float32 noise.
    Without it they do not, and nothing fails: the numbers are merely wrong.

    Args:
        hidden_states: (batch, tokens, dim) from the model.
        attention_mask: (batch, tokens), 1 where attended.
        special_tokens_mask: (batch, tokens), 1 where <cls>/<eos>/<pad>.

    Returns:
        (batch, dim), float32.
    """
    residues = (attention_mask * (1 - special_tokens_mask)).unsqueeze(-1)
    residues = residues.to(hidden_states.dtype)
    # clamp(min=1) guards against a divide-by-zero for a sequence with no residues at
    # all. It cannot happen with validated input, but a silent NaN here would propagate
    # into the database and only surface as a model that refuses to fit.
    return (hidden_states * residues).sum(dim=1) / residues.sum(dim=1).clamp(min=1.0)


def validate(sequences: list[str]) -> None:
    """Reject input the model cannot represent, with a message naming the problem.

    Both checks mirror rules applied upstream, so reaching them means something has
    drifted. Failing loudly here is the point: a truncated sequence or a residue the
    tokenizer maps to <unk> would otherwise produce a plausible vector for the wrong
    protein.
    """
    for sequence in sequences:
        if len(sequence) > MAX_RESIDUES:
            raise ValueError(
                f"sequence of {len(sequence)} residues exceeds ESM-2's {MAX_RESIDUES}; "
                "it should have been dropped by dataset.MAX_SEQUENCE_LENGTH"
            )
        if not is_standard(sequence):
            bad = sorted(set(sequence) - set(STANDARD_AMINO_ACIDS))
            raise ValueError(f"sequence has residues ESM-2 is not given here: {bad}")


def embed_sequences(sequences: list[str], tokenizer, model) -> np.ndarray:
    """Embed one batch of sequences. Returns (len(sequences), dim) float32.

    `torch.inference_mode()` disables gradient tracking. Without it, torch builds the
    graph needed for backpropagation on every forward pass: slower, and memory that
    grows across a long run for no reason, since nothing here is being trained.

    Docs: https://pytorch.org/docs/stable/generated/torch.inference_mode.html
    """
    validate(sequences)
    encoded = tokenizer(
        sequences,
        return_tensors="pt",
        padding=True,
        return_special_tokens_mask=True,
    )
    # The model does not take this mask; it is ours, for pooling.
    special_tokens_mask = encoded.pop("special_tokens_mask")

    with torch.inference_mode():
        hidden_states = model(**encoded).last_hidden_state

    pooled = mean_pool(hidden_states, encoded["attention_mask"], special_tokens_mask)
    return pooled.numpy().astype(np.float32)


def make_embedder(checkpoint: str, batch_size: int) -> Embedder:
    """Return a callable that embeds any number of sequences, batching as it goes.

    Sequences are sorted by length inside each batch window so that similarly sized
    proteins travel together. Padding is to the longest member of a batch, so mixing a
    60-residue protein with a 900-residue one wastes most of the computation on <pad>.
    The original order is restored before returning, because the caller is pairing these
    rows with accessions.
    """
    tokenizer, model = load_model(checkpoint)

    def embed(sequences: list[str]) -> np.ndarray:
        order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
        vectors: list[np.ndarray] = []
        for start in range(0, len(order), batch_size):
            batch = [sequences[i] for i in order[start : start + batch_size]]
            vectors.append(embed_sequences(batch, tokenizer, model))
            logger.info("ESM: %d/%d sequences", min(start + batch_size, len(order)), len(order))

        stacked = np.vstack(vectors)
        restored = np.empty_like(stacked)
        restored[order] = stacked  # undo the length sort
        return restored

    return embed


# --------------------------------------------------------------------------- database


def _insert_statement() -> sql.Composed:
    """Insert one embedding, replacing any row for the same configuration.

    The embedding is cast to real[] explicitly: psycopg sends a Python list of floats as
    double precision[], and relying on an implicit cast into a real[] column is the kind
    of thing that works until a Postgres version decides otherwise.
    """
    return sql.SQL(
        "INSERT INTO {table} "
        "(accession, checkpoint, layer, pooling, dim, embedding, computed_at) "
        "VALUES (%s, %s, %s, %s, %s, %s::real[], now()) "
        "ON CONFLICT (accession, checkpoint, layer, pooling) DO UPDATE SET "
        "dim = EXCLUDED.dim, embedding = EXCLUDED.embedding, computed_at = now()"
    ).format(table=sql.Identifier(TABLE))


def _pending(conn: psycopg.Connection, checkpoint: str, refresh: bool) -> list[tuple[str, str]]:
    """Proteins to embed: everything short enough, minus what is already stored.

    Resuming matters because a full run takes minutes with the small checkpoint and
    potentially hours with the large one. An interrupted run should not start over.
    """
    query = """
        SELECT u.accession, u.sequence
          FROM uniprot_proteins AS u
         WHERE length(u.sequence) <= %(max_residues)s
    """
    if not refresh:
        query += """
           AND NOT EXISTS (
                SELECT 1 FROM esm_embeddings AS e
                 WHERE e.accession = u.accession
                   AND e.checkpoint = %(checkpoint)s
                   AND e.layer = %(layer)s
                   AND e.pooling = %(pooling)s
               )
        """
    query += " ORDER BY u.accession"

    return conn.execute(
        query,
        {
            "max_residues": MAX_RESIDUES,
            "checkpoint": checkpoint,
            "layer": LAYER,
            "pooling": POOLING,
        },
    ).fetchall()


def build_embeddings(
    conn: psycopg.Connection,
    embedder: Embedder,
    *,
    checkpoint: str,
    refresh: bool = False,
    chunk_size: int = 256,
    limit: int | None = None,
) -> tuple[int, int]:
    """Embed and store every protein that needs it. Returns (written, skipped).

    Written in chunks, each committed as it completes, so an interrupted run keeps the
    work it has already done. That is the opposite of the ingest loaders, which are
    all-or-nothing within one transaction: those take seconds, this can take hours.

    Proteins with a non-standard residue are skipped rather than failing the run, matching
    protparam.build_features: they have no ProtParam row either, so they are already
    outside the modelling set.
    """
    pending = _pending(conn, checkpoint, refresh)
    usable = [(a, s) for a, s in pending if is_standard(s)]
    skipped = len(pending) - len(usable)

    # `limit` exists to time a checkpoint before committing to the whole proteome. The
    # larger ESM-2 models take hours on CPU, and the only honest way to decide whether a
    # run is affordable is to measure a sample rather than extrapolate from a smaller
    # model. Embedding a protein does not depend on any other protein, so a partial run
    # is correct as far as it goes and a later full run resumes from it.
    if limit is not None:
        usable = usable[:limit]

    written = 0
    residues_done = 0
    started = time.monotonic()
    statement = _insert_statement()
    for start in range(0, len(usable), chunk_size):
        chunk = usable[start : start + chunk_size]
        vectors = embedder([sequence for _, sequence in chunk])

        with conn.cursor() as cur:
            cur.executemany(
                statement,
                [
                    (accession, checkpoint, LAYER, POOLING, len(vector), vector.tolist())
                    for (accession, _), vector in zip(chunk, vectors, strict=True)
                ],
            )
        conn.commit()
        written += len(chunk)
        residues_done += sum(len(sequence) for _, sequence in chunk)

        # Report throughput, not just progress. This job runs for minutes to hours
        # depending on the checkpoint, and the only way to decide whether a larger model
        # is affordable is to watch the rate on a sample. Residues/s rather than
        # proteins/s because cost scales with sequence length, and the remaining
        # proteins are not the same length as the ones already done.
        elapsed = time.monotonic() - started
        rate = written / elapsed
        remaining = (len(usable) - written) / rate if rate else 0
        logger.info(
            "ESM: stored %d/%d  (%.1f proteins/s, %.0f residues/s, ~%s remaining)",
            written, len(usable), rate, residues_done / elapsed,
            _duration(remaining),
        )

    return written, skipped


def _duration(seconds: float) -> str:
    """Format a remaining time the way someone watching a long run wants to read it."""
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.1f}h"


def read_embeddings(
    conn: psycopg.Connection, checkpoint: str
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield (accession, vector) for one configuration, in accession order."""
    rows = conn.execute(
        "SELECT accession, embedding FROM esm_embeddings "
        "WHERE checkpoint = %s AND layer = %s AND pooling = %s ORDER BY accession",
        (checkpoint, LAYER, POOLING),
    )
    for accession, embedding in rows:
        yield accession, np.asarray(embedding, dtype=np.float32)


def main(argv: list[str] | None = None) -> None:
    """Entry point for `python -m protein_ml_pipeline.features.esm`."""
    parser = argparse.ArgumentParser(description="Embed the proteome with ESM-2.")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="recompute embeddings that are already stored, instead of resuming",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="embed at most this many proteins, for timing a checkpoint before a full run",
    )
    parser.add_argument(
        "--checkpoint",
        help="HuggingFace model id to override the configured esm_checkpoint",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    checkpoint = args.checkpoint or settings.esm_checkpoint

    embedder = make_embedder(checkpoint, settings.esm_batch_size)
    with connect() as conn:
        apply_schema(conn)
        written, skipped = build_embeddings(
            conn, embedder, checkpoint=checkpoint, refresh=args.refresh, limit=args.limit
        )

    logger.info("done: %d embeddings stored for %s, %d skipped", written, checkpoint, skipped)


if __name__ == "__main__":
    main()
