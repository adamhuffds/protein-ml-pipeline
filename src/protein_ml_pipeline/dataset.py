"""Build the modelling table: one row per sequence, a cleaned label, and its features.

This is where the modelling decisions on the labels live. Ingest stored eSOL exactly as
published (see schema.sql). Everything that changes or drops a label happens here, in
order, and is counted in a CleaningReport so each run states what it did:

1. Drop rows with no features: the sequence has a non-standard residue (X or U), so
   ProtParam could not score it.
2. Drop rows whose published molecular weight disagrees with the UniProt sequence by
   more than MW_TOLERANCE: eSOL measured a different construct from the one we model.
3. Drop sequences longer than MAX_SEQUENCE_LENGTH, which is ESM-2's context limit rather
   than a data-quality rule, applied here so every feature set trains on the same rows.
4. Clip solubility at SOLUBILITY_CAP.
5. Average any sequence that still has more than one measurement.

Run it to see the report for the real data:

    uv run python -m protein_ml_pipeline.dataset
"""

import logging
from dataclasses import dataclass

import pandas as pd
import psycopg

from .db import connect
from .features.protparam import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

# The assay measures the fraction of protein left in the supernatant, so 100% is fully
# soluble and anything above it is measurement noise (229 of 3,173 values, up to 147%).
# Clipping keeps the target on its physical scale, and it is the usual treatment in
# published eSOL regression models, so scores stay comparable. The raw value stays in
# the database.
SOLUBILITY_CAP = 100.0

# Largest allowed relative difference between eSOL's published molecular weight and the
# one computed from the UniProt sequence.
#
# Why the check exists: eSOL published a measurement and gene identifiers but no
# sequence, so the sequence has to come from UniProt. eSOL's MW was calculated from the
# clone it actually expressed, so a disagreement means the clone and the UniProt entry
# are different proteins -- a label with no sequence to attach it to. The median
# disagreement is 0.1%, so the join is overwhelmingly right; 52 of 3,130 rows exceed 5%,
# some twofold or more, and are dropped. The tolerance absorbs eSOL's rounding (one
# decimal place is about 1% on a 5 kDa protein) and small start-codon revisions.
#
# MW rather than pI, though eSOL publishes both: MW is very nearly the sum of the
# residue masses, so a large difference can only mean a different sequence, whereas pI
# depends on the pKa table and Biopython disagrees with eSOL by a median of 0.63 pH
# units even on rows that pass this check.
MW_TOLERANCE = 0.05

# Longest sequence kept. This is not a data-quality rule like the two above: it is ESM-2's
# context limit (max_position_embeddings is 1026, which is 1024 residues plus the BOS and
# EOS tokens), imposed on the dataset so that the ProtParam baseline and the embedding
# model train on exactly the same rows. Without it the comparison in step 4 would mix a
# change of features with a change of data.
#
# Truncating to the first 1024 residues was the alternative; dropping was chosen because
# it affects few proteins and a truncated protein's label describes the whole protein.
#
# Docs: https://huggingface.co/docs/transformers/en/model_doc/esm
MAX_SEQUENCE_LENGTH = 1024

TARGET = "solubility"

# The view joined to the features. A LEFT JOIN, so that a labelled sequence with no
# features is still returned and counted as dropped, instead of vanishing inside an
# inner join where no report would see it.
_QUERY = f"""
SELECT v.jw_id,
       v.accession,
       v.solubility_pct,
       v.calculated_mw_kda,
       f.accession IS NOT NULL AS has_features,
       {", ".join(f"f.{c}" for c in FEATURE_COLUMNS)}
  FROM esol_with_sequence AS v
  LEFT JOIN protparam_features AS f USING (accession)
"""


@dataclass
class CleaningReport:
    """How many rows each cleaning step touched. Logged on every run."""

    labelled_rows: int = 0
    dropped_no_features: int = 0
    dropped_mw_mismatch: int = 0
    dropped_too_long: int = 0
    clipped: int = 0
    merged_duplicates: int = 0
    final_rows: int = 0

    def __str__(self) -> str:
        return (
            f"{self.labelled_rows} labelled rows -> "
            f"-{self.dropped_no_features} non-standard residues, "
            f"-{self.dropped_mw_mismatch} MW mismatch (>{MW_TOLERANCE:.0%}), "
            f"-{self.dropped_too_long} over {MAX_SEQUENCE_LENGTH} residues, "
            f"{self.clipped} clipped at {SOLUBILITY_CAP:g}%, "
            f"-{self.merged_duplicates} merged into another measurement "
            f"-> {self.final_rows} sequences"
        )


def read_labelled(conn: psycopg.Connection) -> pd.DataFrame:
    """Return every labelled row of esol_with_sequence, with its features if any.

    Built from a cursor rather than pandas.read_sql: pandas only supports SQLAlchemy
    connections and sqlite3 there, and warns on a psycopg connection. Building the frame
    from the cursor's rows and column names needs no extra dependency and gives the same
    result.

    Docs: https://pandas.pydata.org/docs/reference/api/pandas.read_sql.html
          https://www.psycopg.org/psycopg3/docs/api/cursors.html#psycopg.Cursor.description
    """
    with conn.cursor() as cur:
        cur.execute(_QUERY)
        columns = [d.name for d in cur.description or []]
        return pd.DataFrame(cur.fetchall(), columns=columns)


def clean(labelled: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply the cleaning steps in order. Returns (one row per accession, report).

    A pure function of the frame, with no database, so each rule can be tested on a
    handful of hand-written rows.
    """
    report = CleaningReport(labelled_rows=len(labelled))
    df = labelled

    # 1. No features means the sequence could not be scored.
    has_features = df["has_features"].astype(bool)
    report.dropped_no_features = int((~has_features).sum())
    df = df[has_features]

    # 2. Published vs computed molecular weight. ProtParam reports Da, eSOL kDa. A
    #    missing published MW fails the check, because the join cannot be verified.
    relative_error = (df["molecular_weight"] / 1000 - df["calculated_mw_kda"]).abs() / df[
        "calculated_mw_kda"
    ]
    mw_ok = relative_error <= MW_TOLERANCE  # NaN compares False, so a missing MW drops
    report.dropped_mw_mismatch = int((~mw_ok).sum())
    df = df[mw_ok]

    # 3. Length, so both feature sets see the same rows. See MAX_SEQUENCE_LENGTH.
    short_enough = df["length"] <= MAX_SEQUENCE_LENGTH
    report.dropped_too_long = int((~short_enough).sum())
    df = df[short_enough]

    # 4. Clip. .clip(upper=...) leaves values below the cap untouched.
    report.clipped = int((df["solubility_pct"] > SOLUBILITY_CAP).sum())
    df = df.assign(**{TARGET: df["solubility_pct"].clip(upper=SOLUBILITY_CAP)})

    # 5. One row per accession. Features depend only on the sequence, so they are the
    #    same on every row of a group and "first" just picks them up. Averaging after
    #    clipping, so one noisy 140% cannot drag a pair above the cap. jw_ids and
    #    n_measurements keep the provenance of the averaged rows.
    #    NamedAgg(column, aggfunc) names each output column explicitly; it replaced the
    #    nested-dict form of .agg(), which was deprecated and later removed.
    #    Docs: https://pandas.pydata.org/docs/user_guide/groupby.html#named-aggregation
    aggregations: dict[str, pd.NamedAgg] = {
        TARGET: pd.NamedAgg(TARGET, "mean"),
        "n_measurements": pd.NamedAgg("jw_id", "size"),
        "jw_ids": pd.NamedAgg("jw_id", lambda ids: ",".join(sorted(ids))),
        **{c: pd.NamedAgg(c, "first") for c in FEATURE_COLUMNS},
    }
    grouped = df.groupby("accession", sort=True).agg(**aggregations).reset_index()
    report.merged_duplicates = len(df) - len(grouped)
    report.final_rows = len(grouped)

    return grouped, report


def load_training_set(conn: psycopg.Connection) -> tuple[pd.DataFrame, CleaningReport]:
    """Read and clean in one call: what the training script uses."""
    dataset, report = clean(read_labelled(conn))
    logger.info("dataset: %s", report)
    return dataset, report


# How the embeddings were produced. Duplicated from features.esm rather than imported,
# because importing that module pulls in torch and transformers — seconds of start-up on
# every dataset or training run that never touches a model. test_dataset.py asserts the
# two agree, so the duplication cannot drift.
EMBEDDING_LAYER = "last"
EMBEDDING_POOLING = "mean"

EMBEDDING_PREFIX = "emb_"


def embedding_columns(dataset: pd.DataFrame) -> list[str]:
    """The embedding feature columns of a frame, in order."""
    return [c for c in dataset.columns if c.startswith(EMBEDDING_PREFIX)]


def attach_embeddings(
    conn: psycopg.Connection, dataset: pd.DataFrame, checkpoint: str
) -> tuple[pd.DataFrame, int]:
    """Add one column per embedding dimension to a cleaned dataset.

    Returns the frame and the number of rows dropped for having no embedding. That
    should be zero: every row left after cleaning is short enough and has only standard
    residues, which is exactly what the embedding run covers. A non-zero count means the
    two have drifted apart, so it is reported rather than silently tolerated.

    The ProtParam columns are left in place. Nothing trains on both at once today, but
    keeping them means a combined feature set is a column selection rather than another
    query.
    """
    stored = conn.execute(
        "SELECT accession, embedding FROM esm_embeddings "
        "WHERE checkpoint = %s AND layer = %s AND pooling = %s",
        (checkpoint, EMBEDDING_LAYER, EMBEDDING_POOLING),
    ).fetchall()
    if not stored:
        raise RuntimeError(
            f"no embeddings stored for {checkpoint!r}; "
            "run `python -m protein_ml_pipeline.features.esm` first."
        )

    vectors = {accession: embedding for accession, embedding in stored}
    dimensions = len(next(iter(vectors.values())))

    has_embedding = dataset["accession"].isin(vectors)
    missing = int((~has_embedding).sum())
    kept = dataset[has_embedding].reset_index(drop=True)

    matrix = pd.DataFrame(
        [vectors[a] for a in kept["accession"]],
        columns=[f"{EMBEDDING_PREFIX}{i}" for i in range(dimensions)],
        dtype="float32",
    )
    return pd.concat([kept, matrix], axis=1), missing


def load_embedding_training_set(
    conn: psycopg.Connection, checkpoint: str
) -> tuple[pd.DataFrame, CleaningReport]:
    """The same cleaned rows as load_training_set, with embeddings attached.

    Deliberately built on top of load_training_set rather than beside it: both feature
    sets must describe exactly the same proteins, or a comparison between them measures
    the change of data as well as the change of features.
    """
    dataset, report = load_training_set(conn)
    dataset, missing = attach_embeddings(conn, dataset, checkpoint)
    if missing:
        logger.warning(
            "%d cleaned rows have no %s embedding and were dropped", missing, checkpoint
        )
    logger.info(
        "dataset: %d rows with %d embedding dimensions from %s",
        len(dataset),
        len(embedding_columns(dataset)),
        checkpoint,
    )
    return dataset, report


def main() -> None:
    """Entry point for `python -m protein_ml_pipeline.dataset`: print the report."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    with connect() as conn:
        dataset, _ = load_training_set(conn)
    logger.info(
        "target %r: mean %.1f, median %.1f, %d features per row",
        TARGET,
        dataset[TARGET].mean(),
        dataset[TARGET].median(),
        len(FEATURE_COLUMNS),
    )


if __name__ == "__main__":
    main()
