"""Biopython ProtParam features: the baseline that ESM-2 embeddings have to beat.

These are the classic hand-built sequence descriptors: size, charge, hydrophobicity,
residue composition. They are cheap, interpretable and need nothing downloaded, so they
set a floor for step 4. If a protein language model cannot beat amino-acid composition
plus pI, the embeddings are not earning their cost.

Docs: https://biopython.org/docs/latest/api/Bio.SeqUtils.ProtParam.html
      https://biopython.org/wiki/ProtParam

Run it with:

    uv run python -m protein_ml_pipeline.features.protparam
"""

import logging

import psycopg
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from psycopg import sql

from ..db import apply_schema, connect

logger = logging.getLogger(__name__)

TABLE = "protparam_features"

# The 20 standard residues, alphabetical by one-letter code. ProtParam raises on anything
# else: X (unknown residue) outright, and U (selenocysteine) in some calculations.
STANDARD_AMINO_ACIDS: str = "ACDEFGHIKLMNPQRSTVWY"

# pH for the net-charge feature: physiological, and roughly the pH of the PURE reaction.
CHARGE_PH = 7.0

# Column order for the table and for every feature dict. Defined once so the SQL, the
# computation and the tests cannot drift apart.
FEATURE_COLUMNS: tuple[str, ...] = (
    "length",
    "molecular_weight",
    "isoelectric_point",
    "charge_ph7",
    "gravy",
    "aromaticity",
    "instability_index",
    "helix_fraction",
    "turn_fraction",
    "sheet_fraction",
    *(f"frac_{aa.lower()}" for aa in STANDARD_AMINO_ACIDS),
)


def is_standard(sequence: str) -> bool:
    """True if every residue is one of the 20 standard amino acids."""
    return bool(sequence) and set(sequence) <= set(STANDARD_AMINO_ACIDS)


def compute_features(sequence: str) -> dict[str, float]:
    """Compute every ProtParam feature for one sequence.

    A pure function with no database involved, on purpose: step 7's API will call it on
    a sequence pasted by a user, which has no accession and no row in any table.

    Raises:
        ValueError: if the sequence is empty or contains a non-standard residue. Better
            to refuse than to strip the odd residue and return features for a sequence
            that does not exist.
    """
    if not is_standard(sequence):
        bad = sorted(set(sequence) - set(STANDARD_AMINO_ACIDS))
        raise ValueError(f"sequence is empty or has non-standard residues: {bad}")

    analysis = ProteinAnalysis(sequence)
    helix, turn, sheet = analysis.secondary_structure_fraction()

    # Modern vs legacy: older Biopython had a get_amino_acids_percent() method, which
    # tutorials still use. It was deprecated and is gone in the installed 1.88. Its
    # replacement, the amino_acids_percent property, returns percentages (0-100), whereas
    # the old method returned fractions (0-1) despite its name. Copying old code across
    # therefore gives values 100 times too large, silently. Divide to get fractions.
    composition = analysis.amino_acids_percent

    features: dict[str, float] = {
        "length": len(sequence),
        "molecular_weight": analysis.molecular_weight(),
        "isoelectric_point": analysis.isoelectric_point(),
        "charge_ph7": analysis.charge_at_pH(CHARGE_PH),
        "gravy": analysis.gravy(),
        "aromaticity": analysis.aromaticity(),
        "instability_index": analysis.instability_index(),
        "helix_fraction": helix,
        "turn_fraction": turn,
        "sheet_fraction": sheet,
    }
    for aa in STANDARD_AMINO_ACIDS:
        features[f"frac_{aa.lower()}"] = composition[aa] / 100.0
    return features


def _insert_statement() -> sql.Composed:
    """Plain INSERT for every feature column. Composed with psycopg.sql as in ingest."""
    columns = ("accession", *FEATURE_COLUMNS)
    return sql.SQL("INSERT INTO {table} ({columns}) VALUES ({placeholders})").format(
        table=sql.Identifier(TABLE),
        columns=sql.SQL(", ").join(sql.Identifier(c) for c in columns),
        placeholders=sql.SQL(", ").join(sql.Placeholder() for _ in columns),
    )


def build_features(conn: psycopg.Connection) -> tuple[int, int]:
    """Recompute features for every protein in uniprot_proteins. Returns (written, skipped).

    The table is emptied and rebuilt rather than upserted. Recomputing all ~4,400 proteins
    takes seconds, and a full rebuild cannot leave a stale row behind: if a UniProt
    refresh changed a sequence, or gave one an X, an upsert would keep features computed
    from the old sequence. The DELETE and INSERTs share the caller's transaction, so a
    failure part-way rolls back to the previous complete table rather than a half-empty one.

    Docs: https://www.psycopg.org/psycopg3/docs/basic/transactions.html
    """
    proteins = conn.execute(
        "SELECT accession, sequence FROM uniprot_proteins ORDER BY accession"
    ).fetchall()

    rows: list[tuple[object, ...]] = []
    skipped: list[str] = []
    for accession, sequence in proteins:
        if not is_standard(sequence):
            skipped.append(accession)
            continue
        features = compute_features(sequence)
        rows.append((accession, *(features[c] for c in FEATURE_COLUMNS)))

    if skipped:
        # Named in the log because there are only about ten in the whole proteome
        # (three selenoproteins with U, the rest with an X), so the list is readable.
        logger.warning(
            "ProtParam: %d proteins skipped for non-standard residues: %s",
            len(skipped),
            ", ".join(skipped),
        )

    with conn.cursor() as cur:
        cur.execute(sql.SQL("DELETE FROM {}").format(sql.Identifier(TABLE)))
        if rows:
            cur.executemany(_insert_statement(), rows)

    return len(rows), len(skipped)


def main() -> None:
    """Entry point for `python -m protein_ml_pipeline.features.protparam`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    with connect() as conn:
        apply_schema(conn)
        written, skipped = build_features(conn)
    logger.info("done: %d proteins featurised, %d skipped", written, skipped)


if __name__ == "__main__":
    main()
