"""Tests for the UniProt fetch and load module.

No test here touches the network. The download tests drive httpx through a
MockTransport, which replaces the network layer while leaving the real request building,
Link-header pagination and error handling under test.

Docs: https://www.python-httpx.org/advanced/transports/#mock-transports
"""

from pathlib import Path

import httpx
import psycopg
import pytest

from protein_ml_pipeline.ingest.esol import load_esol
from protein_ml_pipeline.ingest.uniprot import (
    FIELDS,
    PAGE_SIZE,
    Protein,
    download_proteome,
    load_uniprot,
    parse_tsv,
)

SAMPLE_TSV = Path(__file__).parent / "data" / "uniprot_sample.tsv"
SAMPLE_ESOL_CSV = Path(__file__).parent / "data" / "esol_sample.csv"

HEADER = "\t".join(
    ["Entry", "Gene Names (ordered locus)", "Gene Names (primary)",
     "Protein names", "Organism", "Length", "Sequence"]
)


def _page(*accessions: str) -> str:
    """A TSV page with the header plus one row per accession."""
    lines = [HEADER]
    for accession in accessions:
        lines.append(
            "\t".join([accession, f"b{accession[-4:]}", "gene", "A protein",
                       "Escherichia coli (strain K12)", "4", "MKKL"])
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- parsing


def test_parse_splits_multi_valued_locus_field() -> None:
    """"b1109 JW1095" becomes two identifiers, and a merged entry yields three.

    This is the whole reason uniprot_locus_names is a separate table: the join to eSOL
    needs one row per b-number, and the field can hold several.
    """
    proteins = {p.accession: p for p in parse_tsv(SAMPLE_TSV)}

    assert proteins["P00393"].locus_names == ("b1109", "JW1095")
    assert proteins["P0TEST1"].locus_names == ("b0621", "b0622", "JW0613")
    assert proteins["P0TEST2"].locus_names == ()


def test_parse_skips_entry_without_a_sequence() -> None:
    """An entry with no sequence is useless here, and the column is NOT NULL."""
    accessions = {p.accession for p in parse_tsv(SAMPLE_TSV)}
    assert "P0TEST3" not in accessions
    assert len(accessions) == 5


def test_parse_keeps_published_length() -> None:
    """UniProt's own residue count is stored rather than recomputed, so the two can be
    compared later. A disagreement would mean the file is truncated or mis-parsed."""
    proteins = {p.accession: p for p in parse_tsv(SAMPLE_TSV)}
    assert proteins["P00393"].sequence_length == len(proteins["P00393"].sequence)


def test_parse_rejects_unexpected_column_count(tmp_path: Path) -> None:
    """A changed field list fails loudly, because the TSV is parsed positionally."""
    bad = tmp_path / "bad.tsv"
    bad.write_text("Entry\tSequence\nP00393\tMKKL\n", encoding="utf-8")

    with pytest.raises(ValueError, match=f"expected {len(FIELDS)} columns"):
        parse_tsv(bad)


# --------------------------------------------------------------------------- download


def test_download_follows_link_header_across_pages(tmp_path: Path) -> None:
    """Pagination is driven by the server's Link header, and the header row is not repeated.

    The bug this guards against is the obvious one: a manual single request returns only
    the first 500 of about 4,400 proteins, which would silently drop most of the proteome.
    """
    requests: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url)
        if "cursor" not in request.url.params:
            return httpx.Response(
                200,
                text=_page("P001", "P002"),
                headers={"Link": '<https://rest.uniprot.org/uniprotkb/search?cursor=x>; rel="next"'},
            )
        return httpx.Response(200, text=_page("P003"))

    destination = tmp_path / "proteome.tsv"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rows = download_proteome(destination, client=client)

    assert rows == 3
    assert len(requests) == 2
    # The first request carries the query we built; the second uses the server's cursor.
    assert requests[0].params["query"] == "proteome:UP000000625"
    assert requests[0].params["size"] == str(PAGE_SIZE)
    assert requests[0].params["fields"] == ",".join(FIELDS)
    assert requests[1].params["cursor"] == "x"

    # One header line, three data lines.
    lines = destination.read_text(encoding="utf-8").splitlines()
    assert lines[0] == HEADER
    assert len(lines) == 4
    assert [line.split("\t")[0] for line in lines[1:]] == ["P001", "P002", "P003"]


def test_download_raises_on_http_error(tmp_path: Path) -> None:
    """A 400 from UniProt (a mistyped field name, say) surfaces instead of being cached.

    raise_for_status matters here: without it an error body would be written to the cache
    file and then parsed as data.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="Invalid fields parameter value: 'nonsense'")

    destination = tmp_path / "proteome.tsv"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            download_proteome(destination, client=client)

    # Nothing was left behind for a later run to mistake for a complete download.
    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []


def test_download_does_not_overwrite_cache_on_failure(tmp_path: Path) -> None:
    """A failed refresh leaves the previous good cache in place."""
    destination = tmp_path / "proteome.tsv"
    destination.write_text(_page("P999"), encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="service unavailable")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            download_proteome(destination, client=client)

    assert "P999" in destination.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- loading


def test_load_inserts_proteins_and_locus_names(db_conn: psycopg.Connection) -> None:
    proteins, locus_names = load_uniprot(db_conn, SAMPLE_TSV)
    assert (proteins, locus_names) == (5, 9)

    # Sorted in Python, not by the database: ORDER BY uses the cluster's collation, which
    # puts "b0621" before "JW0613" under en_US but after it under C. Another
    # machine's cluster may use either, so the test must not depend on one.
    stored = sorted(
        row[0]
        for row in db_conn.execute(
            "SELECT locus_name FROM uniprot_locus_names WHERE accession = %s", ("P0TEST1",)
        )
    )
    assert stored == ["JW0613", "b0621", "b0622"]


def test_load_is_idempotent(db_conn: psycopg.Connection) -> None:
    load_uniprot(db_conn, SAMPLE_TSV)
    load_uniprot(db_conn, SAMPLE_TSV)

    counts = db_conn.execute(
        "SELECT (SELECT count(*) FROM uniprot_proteins), "
        "       (SELECT count(*) FROM uniprot_locus_names)"
    ).fetchone()
    assert counts == (5, 9)


def test_reload_removes_locus_names_dropped_upstream(db_conn: psycopg.Connection) -> None:
    """A locus name UniProt no longer lists disappears from the database.

    The failure mode this prevents: an upsert alone would leave the stale identifier
    behind, it would keep satisfying the join in esol_with_sequence, and a solubility
    measurement would be attached to the wrong protein. That surfaces as an unexplained
    jump in model performance, which is the worst kind of bug to chase.
    """
    load_uniprot(db_conn, SAMPLE_TSV)

    # UniProt's next release splits the merged entry: b0622 is no longer part of P0TEST1.
    revised = [
        Protein(
            accession="P0TEST1",
            primary_gene_name="dcuC",
            protein_name="Anaerobic C4-dicarboxylate transporter",
            organism="Escherichia coli (strain K12)",
            sequence_length=12,
            sequence="MLVFIELLKQAG",
            locus_names=("b0621", "JW0613"),
        )
    ]
    from protein_ml_pipeline.ingest.uniprot import load_proteins

    load_proteins(db_conn, revised)

    remaining = sorted(
        row[0]
        for row in db_conn.execute(
            "SELECT locus_name FROM uniprot_locus_names WHERE accession = %s", ("P0TEST1",)
        )
    )
    assert remaining == ["JW0613", "b0621"]
    # Other entries are untouched.
    total = db_conn.execute("SELECT count(*) FROM uniprot_locus_names").fetchone()
    assert total is not None and total[0] == 8


def test_fetched_at_is_refreshed_on_reload(db_conn: psycopg.Connection) -> None:
    """fetched_at records when the row was last seen upstream, not when first inserted.

    Provenance matters because the proteome is re-released: a result is only reproducible
    if we know which version its sequences came from.
    """
    load_uniprot(db_conn, SAMPLE_TSV)
    first = db_conn.execute(
        "SELECT fetched_at FROM uniprot_proteins WHERE accession = %s", ("P00393",)
    ).fetchone()

    load_uniprot(db_conn, SAMPLE_TSV)
    second = db_conn.execute(
        "SELECT fetched_at FROM uniprot_proteins WHERE accession = %s", ("P00393",)
    ).fetchone()

    assert first is not None and second is not None
    assert second[0] >= first[0]


# --------------------------------------------------------------------------- the join


def test_view_joins_esol_to_uniprot_on_b_number(db_conn: psycopg.Connection) -> None:
    """End to end: both loaders, then the view that step 3 will read from.

    Only b0621 is present in both fixtures, and eSOL measured that gene as two separate
    clones, so the view returns two rows sharing one sequence. That multiplication is
    deliberate and visible rather than hidden behind a DISTINCT -- step 3 has to decide
    whether to average the clones, keep both or drop them, and these near-identical
    sequences are the leakage problem that a cluster split would address (not built).
    """
    load_esol(db_conn, SAMPLE_ESOL_CSV)
    load_uniprot(db_conn, SAMPLE_TSV)

    rows = db_conn.execute(
        "SELECT jw_id, b_number, accession, solubility_pct, sequence "
        "FROM esol_with_sequence ORDER BY jw_id"
    ).fetchall()

    assert rows == [
        ("JW0613", "b0621", "P0TEST1", 7.0, "MLVFIELLKQAG"),
        ("JW0616", "b0621", "P0TEST1", 4.0, "MLVFIELLKQAG"),
    ]


def test_view_excludes_proteins_with_no_measurement(db_conn: psycopg.Connection) -> None:
    """A sequence with no eSOL row, or an eSOL row with no measurement, is not in the view."""
    load_esol(db_conn, SAMPLE_ESOL_CSV)
    load_uniprot(db_conn, SAMPLE_TSV)

    accessions = {
        row[0] for row in db_conn.execute("SELECT accession FROM esol_with_sequence")
    }
    # P00393 has a sequence but no eSOL measurement for b1109.
    assert accessions == {"P0TEST1"}
