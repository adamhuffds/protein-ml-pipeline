"""Fetch and load UniProt sequences for the E. coli K-12 proteome.

eSOL publishes no amino-acid sequences, only gene identifiers, so the sequences come from
UniProt and the two datasets are joined on the b-number.

Strategy: download the whole reference proteome once (about 4,400 proteins) and cache it
as a TSV, rather than making ~3,000 single-protein lookups or using UniProt's ID-mapping
job API. One request is simpler, kinder to UniProt, and re-runs touch no network at all.

Docs: https://www.uniprot.org/help/api_queries
      https://www.uniprot.org/help/return_fields

Run it with:

    uv run python -m protein_ml_pipeline.ingest.uniprot

It downloads only if the cache file is missing; pass --refresh to fetch again.
"""

import argparse
import csv
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import httpx
import psycopg
from psycopg import sql

from ..config import get_settings
from ..db import apply_schema, connect

logger = logging.getLogger(__name__)

SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"

# Escherichia coli K-12 MG1655 reference proteome. This is the strain eSOL's B numbers
# were assigned against (the Blattner laboratory numbering), so it is the right proteome
# rather than merely an E. coli one.
PROTEOME_ID = "UP000000625"

# Requested columns, in order. The TSV is parsed positionally from this tuple rather than
# by its header labels: UniProt returns human-readable headers ("Entry", "Gene Names
# (ordered locus)") which are display text and can be reworded between releases, while
# these field names are the stable API contract.
FIELDS: tuple[str, ...] = (
    "accession",
    "gene_oln",  # "ordered locus names": the b-numbers and JW IDs, space-separated
    "gene_primary",
    "protein_name",
    "organism_name",
    "length",
    "sequence",
)

# UniProt's maximum page size for the search endpoint.
PAGE_SIZE = 500

# Generic client identifier. UniProt asks automated clients to identify themselves; it
# deliberately carries no personal information.
USER_AGENT = "protein-ml-pipeline/0.1 (python-httpx)"

# The whole proteome is a few megabytes of sequence, so allow well past httpx's 5s default.
TIMEOUT = httpx.Timeout(60.0)


class Protein(NamedTuple):
    """One UniProt entry, already split into what the two tables need."""

    accession: str
    primary_gene_name: str | None
    protein_name: str | None
    organism: str | None
    sequence_length: int | None
    sequence: str
    locus_names: tuple[str, ...]


# --------------------------------------------------------------------------- download


def _next_url(response: httpx.Response) -> str | None:
    """Return the next page's URL from the Link header, or None on the last page.

    UniProt paginates with RFC 8288 Link headers rather than a page number in the body:

        Link: <https://rest.uniprot.org/uniprotkb/search?cursor=...>; rel="next"

    httpx parses that for us. Following the server's own cursor is also the only correct
    way to page a large result set: an offset-based loop can skip or repeat rows if the
    underlying data shifts between requests.

    Docs: https://www.uniprot.org/help/pagination
    """
    link = response.links.get("next")
    return link["url"] if link else None


def download_proteome(
    destination: Path,
    *,
    client: httpx.Client | None = None,
    proteome_id: str = PROTEOME_ID,
) -> int:
    """Download the proteome as TSV to `destination`, returning the number of rows.

    Args:
        destination: file to write. Parent directories are created.
        client: an httpx.Client to use. Tests inject one backed by a mock transport so
            they never touch the network; production passes None and gets a real one.
        proteome_id: UniProt proteome identifier.

    The file is written to a temporary name and moved into place at the end, so an
    interrupted download cannot leave a half-written cache that later looks complete.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")

    owns_client = client is None
    if client is None:
        client = httpx.Client(
            timeout=TIMEOUT,
            headers={"User-Agent": USER_AGENT},
            # retries covers connection failures only, not HTTP error statuses.
            transport=httpx.HTTPTransport(retries=3),
        )

    try:
        url: str | None = SEARCH_URL
        params: dict[str, Any] | None = {
            "query": f"proteome:{proteome_id}",
            "fields": ",".join(FIELDS),
            "format": "tsv",
            "size": PAGE_SIZE,
        }
        rows = 0
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            page = 0
            while url is not None:
                response = client.get(url, params=params)
                # Raise on 4xx/5xx. A mistyped field name returns 400 with a message
                # naming it, which is far more useful than a silently empty column.
                response.raise_for_status()

                lines = response.text.splitlines(keepends=True)
                if not lines:
                    break
                # Every page repeats the header row; keep only the first one.
                body = lines if page == 0 else lines[1:]
                handle.writelines(body)
                rows += len(lines) - 1
                page += 1
                logger.info("UniProt: page %d, %d rows so far", page, rows)

                url = _next_url(response)
                # The cursor URL from the Link header already carries every parameter.
                params = None

        temporary.replace(destination)
        logger.info("UniProt: wrote %d rows to %s", rows, destination)
        return rows
    finally:
        temporary.unlink(missing_ok=True)
        if owns_client:
            client.close()


# --------------------------------------------------------------------------- parsing


def _split_locus_names(raw: str) -> tuple[str, ...]:
    """Split UniProt's ordered-locus field into individual identifiers.

    The test query returned "b1109 JW1095" for P00393: a b-number and a GenoBase JW ID in
    one field. Entries with merged gene annotations can carry several b-numbers. UniProt
    separates multi-valued fields with spaces, and sometimes with semicolons, so both are
    treated as separators.
    """
    return tuple(part for part in raw.replace(";", " ").split() if part)


def parse_tsv(path: Path) -> list[Protein]:
    """Parse a downloaded proteome TSV into Protein records.

    Rows with no sequence are skipped: the sequence is the only reason this table exists,
    and the schema marks it NOT NULL.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        # QUOTE_NONE because UniProt's TSV does not quote fields, and protein names
        # contain apostrophes and quotes that csv would otherwise try to interpret.
        reader = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader, None)
        if header is None:
            return []
        if len(header) != len(FIELDS):
            raise ValueError(
                f"{path}: expected {len(FIELDS)} columns for fields {FIELDS}, "
                f"found {len(header)}: {header}"
            )

        proteins: list[Protein] = []
        for line_number, row in enumerate(reader, start=2):
            if not any(field.strip() for field in row):
                continue  # blank trailing line
            if len(row) != len(FIELDS):
                raise ValueError(
                    f"{path}: line {line_number}: expected {len(FIELDS)} columns, "
                    f"found {len(row)}"
                )

            accession, gene_oln, gene_primary, protein_name, organism, length, sequence = (
                field.strip() for field in row
            )
            if not sequence:
                logger.warning("UniProt: %s has no sequence; skipped", accession)
                continue

            proteins.append(
                Protein(
                    accession=accession,
                    primary_gene_name=gene_primary or None,
                    protein_name=protein_name or None,
                    organism=organism or None,
                    sequence_length=int(length) if length else None,
                    sequence=sequence,
                    locus_names=_split_locus_names(gene_oln),
                )
            )

    return proteins


# --------------------------------------------------------------------------- loading


def _protein_upsert() -> sql.Composed:
    """INSERT ... ON CONFLICT for uniprot_proteins.

    fetched_at is set to now() on both insert and update, so the column always records
    when this row was last seen in UniProt rather than when it first appeared.
    """
    columns = (
        "accession",
        "primary_gene_name",
        "protein_name",
        "organism",
        "sequence_length",
        "sequence",
    )
    return sql.SQL(
        "INSERT INTO uniprot_proteins ({columns}, fetched_at) "
        "VALUES ({placeholders}, now()) "
        "ON CONFLICT (accession) DO UPDATE SET {assignments}, fetched_at = now()"
    ).format(
        columns=sql.SQL(", ").join(sql.Identifier(c) for c in columns),
        placeholders=sql.SQL(", ").join(sql.Placeholder() for _ in columns),
        assignments=sql.SQL(", ").join(
            sql.SQL("{col} = EXCLUDED.{col}").format(col=sql.Identifier(c))
            for c in columns
            if c != "accession"
        ),
    )


def _locus_rows(proteins: list[Protein]) -> Iterator[tuple[str, str]]:
    for protein in proteins:
        for locus_name in protein.locus_names:
            yield protein.accession, locus_name


def load_proteins(conn: psycopg.Connection, proteins: list[Protein]) -> tuple[int, int]:
    """Upsert proteins and their locus names. Returns (proteins, locus names).

    Locus names are replaced rather than merged: the rows for an accession are deleted and
    re-inserted. An upsert alone would leave a stale identifier behind if UniProt dropped
    one from an entry, and that stale row would keep satisfying the join in
    esol_with_sequence -- attaching a measurement to the wrong protein, which is exactly
    the kind of error that shows up as a mysteriously good model score.
    """
    if not proteins:
        return 0, 0

    with conn.cursor() as cur:
        cur.executemany(
            _protein_upsert(),
            [
                (
                    p.accession,
                    p.primary_gene_name,
                    p.protein_name,
                    p.organism,
                    p.sequence_length,
                    p.sequence,
                )
                for p in proteins
            ],
        )
        protein_count = cur.rowcount

        accessions = [p.accession for p in proteins]
        # = ANY(%s) takes a Python list as a single parameter, which avoids building an
        # IN (...) clause with one placeholder per value.
        cur.execute(
            "DELETE FROM uniprot_locus_names WHERE accession = ANY(%s)", (accessions,)
        )

        locus_rows = list(_locus_rows(proteins))
        if locus_rows:
            cur.executemany(
                "INSERT INTO uniprot_locus_names (accession, locus_name) VALUES (%s, %s)",
                locus_rows,
            )

    return protein_count, len(locus_rows)


def load_uniprot(conn: psycopg.Connection, path: Path) -> tuple[int, int]:
    """Parse the cached TSV at `path` and load it."""
    proteins = parse_tsv(path)
    counts = load_proteins(conn, proteins)
    logger.info("UniProt: loaded %d proteins, %d locus names", *counts)
    return counts


# --------------------------------------------------------------------------- entry point


def main(argv: list[str] | None = None) -> None:
    """Entry point for `python -m protein_ml_pipeline.ingest.uniprot`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="re-download the proteome even if the cached file is present",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    path = settings.uniprot_tsv

    if args.refresh or not path.exists():
        logger.info("downloading %s from UniProt", PROTEOME_ID)
        download_proteome(path)
    else:
        logger.info("using cached %s (pass --refresh to re-download)", path)

    with connect() as conn:
        apply_schema(conn)
        proteins, locus_names = load_uniprot(conn, path)

    logger.info("done: %d proteins, %d locus names", proteins, locus_names)


if __name__ == "__main__":
    main()
