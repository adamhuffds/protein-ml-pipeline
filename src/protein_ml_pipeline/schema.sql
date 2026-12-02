-- Schema for the protein property pipeline.
--
-- Applied by protein_ml_pipeline.db.apply_schema(). Every statement is idempotent
-- (IF NOT EXISTS / OR REPLACE), so running it against an existing database is a no-op
-- and it can be applied on every ingest run without a migration tool.
--
-- Principle: these tables hold the source data *as published*. No cleaning, clipping or
-- de-duplication happens on the way in. Solubility values above 100% stay above 100%,
-- and both clones of a duplicated gene stay as separate rows. Those are modelling
-- decisions, and they belong in versioned code downstream where they can be seen and
-- changed, not baked invisibly into the database.
--
-- Docs: https://www.postgresql.org/docs/16/sql-createtable.html


-- ---------------------------------------------------------------------------
-- eSOL: measured solubility of E. coli K-12 proteins in the PURE cell-free system.
--
-- Source: https://dbarchive.biosciencedbc.jp/en/esol/data-1.html
-- eSOL (c) Hideki Taguchi (Tokyo Institute of Technology),
-- licensed under CC Attribution-Share Alike 2.1 Japan.
--
-- 4,132 rows, of which 3,173 carry a solubility value. All 28 published columns are
-- stored: the chaperone measurements are unused today, cost nothing to keep, and would
-- mean re-downloading and re-loading to add later.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS esol_measurements (
    -- JW_ID is the only column that is unique across all 4,132 rows, so it is the key.
    -- B number is filled on every row but repeats three times (b0621, b2094, b3709),
    -- where the same gene was measured as two different clones with different results.
    jw_id                    text PRIMARY KEY,
    eck_number               text NOT NULL,
    b_number                 text NOT NULL,
    gene_name                text,
    locus_name               text,
    locus_synonyms           text,

    -- The target. Percent soluble, from Niwa et al., PNAS 2009. NULL where unmeasured
    -- (959 rows). Range in the published data is 0-147: the assay is a ratio of
    -- supernatant to total band intensity by autoradiography, so noise carries some
    -- values past 100%.
    solubility_pct           double precision,
    yield_um                 double precision,
    yield_ug_ml              double precision,

    -- Chaperone-effect measurements (Niwa et al., PNAS 2012), present for 788 rows.
    -- "Minus" is the no-chaperone control; TF is Trigger Factor; GroE is GroEL/ES;
    -- KJE is DnaK/DnaJ/GrpE.
    minus_sol_pct            double precision,
    tf_sol_pct               double precision,
    groe_sol_pct             double precision,
    kje_sol_pct              double precision,
    minus_yield_um           double precision,
    tf_yield_um              double precision,
    groe_yield_um            double precision,
    kje_yield_um             double precision,
    minus_yield_ug_ml        double precision,
    tf_yield_ug_ml           double precision,
    groe_yield_ug_ml         double precision,
    kje_yield_ug_ml          double precision,

    -- Published as calculated from the sequence, not measured. Useful as a sanity check
    -- against the values Biopython computes from the UniProt sequence in step 3: a large
    -- disagreement means we joined the wrong protein.
    calculated_mw_kda        double precision,
    calculated_pi            double precision,

    gene_product_type        text,
    gene_product_description text,
    cell_location            text,
    pdb_id                   text,
    scop_assignment          text
);

-- The join to UniProt goes through b_number, which is not the primary key.
CREATE INDEX IF NOT EXISTS esol_measurements_b_number_idx
    ON esol_measurements (b_number);


-- ---------------------------------------------------------------------------
-- UniProt: sequences and metadata for the E. coli K-12 reference proteome
-- (UP000000625). eSOL publishes no sequences, so this is where they come from.
--
-- Docs: https://www.uniprot.org/help/api
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS uniprot_proteins (
    accession         text PRIMARY KEY,
    primary_gene_name text,
    protein_name      text,
    organism          text,
    -- UniProt's own residue count, kept as published so it can be checked against
    -- length(sequence) rather than silently trusted.
    sequence_length   integer,
    sequence          text NOT NULL,
    -- Provenance: when this row was fetched. The proteome is re-released periodically,
    -- so a result is only reproducible if we know which version it came from.
    fetched_at        timestamptz NOT NULL DEFAULT now()
);


-- ---------------------------------------------------------------------------
-- Ordered locus names (b-numbers and JW IDs) per protein.
--
-- A separate table because UniProt's "ordered locus" field is multi-valued: the test
-- query returned "b1109 JW1095" for P00393, and a protein can carry more than one
-- b-number where gene annotations were merged. Storing the raw string would force
-- string matching at join time; a text[] column would need a GIN index and a less
-- readable join. One row per identifier keeps the join an ordinary indexed equality.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS uniprot_locus_names (
    accession  text NOT NULL REFERENCES uniprot_proteins (accession) ON DELETE CASCADE,
    locus_name text NOT NULL,
    PRIMARY KEY (accession, locus_name)
);

-- The lookup direction we actually use: locus name -> protein.
CREATE INDEX IF NOT EXISTS uniprot_locus_names_locus_name_idx
    ON uniprot_locus_names (locus_name);


-- ---------------------------------------------------------------------------
-- The modelling input: measured solubility joined to its sequence.
--
-- A view, not a table, so it cannot go stale behind the two tables it reads. Step 3
-- selects from this.
--
-- Caveat carried forward on purpose: this join can return more than one row per protein.
-- A b-number shared by two UniProt accessions, or an eSOL gene measured as two clones,
-- both multiply out here. Resolving that is a modelling decision for step 3, so the view
-- shows the data honestly instead of hiding it behind a DISTINCT.
--
-- Docs: https://www.postgresql.org/docs/16/sql-createview.html
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW esol_with_sequence AS
SELECT e.jw_id,
       e.b_number,
       e.gene_name,
       e.solubility_pct,
       e.calculated_mw_kda,
       e.cell_location,
       u.accession,
       u.protein_name,
       u.organism,
       u.sequence_length,
       u.sequence
  FROM esol_measurements AS e
  JOIN uniprot_locus_names AS l ON l.locus_name = e.b_number
  JOIN uniprot_proteins    AS u ON u.accession = l.accession
 WHERE e.solubility_pct IS NOT NULL;
