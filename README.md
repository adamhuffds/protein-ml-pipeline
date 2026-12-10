# protein-ml-pipeline

End-to-end ML system that predicts protein properties from sequence: first solubility in
*E. coli*, then thermostability. It uses ESM-2 embeddings and scikit-learn.

## Setup

Requires [uv](https://docs.astral.sh/uv/) on Linux.

```bash
uv sync          # create .venv and install the package + dev tools exactly as pinned in uv.lock
uv run pytest    # run the test suite inside that environment
```

### Database

A local PostgreSQL cluster is needed. Create two databases — one for data, one for the
test suite, which drops and recreates its schema on every run:

```bash
sudo -u postgres createdb protein_ml
sudo -u postgres createdb protein_ml_test
```

Then copy `.env.example` to `.env` and set both connection URLs. `.env` is gitignored.

## Data ingest

```bash
uv run python -m protein_ml_pipeline.ingest.esol      # load the eSOL solubility labels
uv run python -m protein_ml_pipeline.ingest.uniprot   # fetch and load UniProt sequences
```

Both are idempotent, so re-running them is safe. The UniProt step downloads the *E. coli*
K-12 proteome once and caches it under `data/raw/`; pass `--refresh` to fetch it again.

The result is the `esol_with_sequence` view: **3,133 proteins** with both a measured
solubility and a sequence.

## Data sources

| Source | Provides | Licence |
| --- | --- | --- |
| [eSOL](https://dbarchive.biosciencedbc.jp/en/esol/data-1.html) | Solubility of 3,173 *E. coli* K-12 proteins, measured in the PURE cell-free system (Niwa et al., *PNAS* 2009) | CC BY-SA 2.1 Japan |
| [UniProt](https://www.uniprot.org/) | Amino-acid sequences and metadata for the *E. coli* K-12 MG1655 reference proteome (`UP000000625`) | CC BY 4.0 |

eSOL © Hideki Taguchi (Tokyo Institute of Technology), licensed under
[CC Attribution-Share Alike 2.1 Japan](http://creativecommons.org/licenses/by-sa/2.1/jp/deed.en_US).

**A caveat on what the labels mean.** eSOL measured solubility in a reconstituted
cell-free system with no chaperones. That makes it a clean measure of intrinsic
solubility, but it is not the same quantity as expressibility in a living *E. coli* cell,
where chaperones, the folding environment and expression level all matter. Published
solubility predictors trained on other datasets are not directly comparable.

## Data dictionary

What each column in the database holds. The tables store the source data as published:
nothing is clipped, rounded or de-duplicated on the way in. The DDL is in
`src/protein_ml_pipeline/schema.sql`.

### `esol_measurements`

One row per eSOL entry: 4,132 rows, keyed on `jw_id`. Column descriptions follow eSOL's
own [data documentation](https://dbarchive.biosciencedbc.jp/en/esol/desc.html). A blank
field in the published file is stored as `NULL`, never as `0`.

**Identifiers**

| Column | Type | Meaning |
| --- | --- | --- |
| `jw_id` | text, **primary key** | GenoBase gene ID for *E. coli* K-12 substrain W3110, e.g. `JW0002`. The only column that is unique across every row. |
| `eck_number` | text | Gene accession number that is valid in both K-12 substrains, MG1655 and W3110, e.g. `ECK0003`. |
| `b_number` | text, indexed | Blattner laboratory gene accession for substrain MG1655, e.g. `b0003`. **The join key to UniProt.** Not unique: `b0621`, `b2094` and `b3709` each appear twice, because each of those genes was measured as two clones. |
| `gene_name` | text | Gene name, e.g. `thrB`. |
| `locus_name` | text | Locus name. Usually the same as `gene_name`; differs for multi-copy loci, e.g. `insO-1`. |
| `locus_synonyms` | text | Alternative names for the locus, separated by ` \| ` as published. Filled for 1,728 rows. |

**Solubility, no chaperones** (Niwa et al., *PNAS* 2009). Filled for 3,173 rows; `NULL` where the protein was not measured.

| Column | Type | Meaning |
| --- | --- | --- |
| `solubility_pct` | double | **The modelling target.** Percent of the synthesised protein left in the supernatant after centrifugation, measured in the chaperone-free PURE cell-free system. Ranges from 0 to 147. Values above 100 (229 rows) are assay noise, kept as published. |
| `yield_um` | double | Protein yield of the cell-free reaction, in µM. |
| `yield_ug_ml` | double | The same yield, in µg/ml. |

**Chaperone effects** (Niwa et al., *PNAS* 2012). Filled for 788 rows; `NULL` elsewhere.
Each measurement comes in four conditions: `minus` = no chaperone (a fresh control for
this experiment, so it does not always equal `solubility_pct`), `tf` = Trigger Factor,
`groe` = GroEL/GroES, `kje` = DnaK/DnaJ/GrpE.

| Column pattern | Type | Meaning |
| --- | --- | --- |
| `{minus,tf,groe,kje}_sol_pct` | double | Solubility (%) under that condition. |
| `{minus,tf,groe,kje}_yield_um` | double | Yield (µM) under that condition. |
| `{minus,tf,groe,kje}_yield_ug_ml` | double | Yield (µg/ml) under that condition. |

**Annotations** published alongside the measurements. eSOL calculated these from the
sequence or took them from GenoBase; they are not measured.

| Column | Type | Meaning |
| --- | --- | --- |
| `calculated_mw_kda` | double | Molecular weight calculated from the sequence, in kDa. Step 3 uses it as a cross-check against the molecular weight we compute from the UniProt sequence: a large disagreement means the wrong protein was joined. |
| `calculated_pi` | double | Isoelectric point calculated from the sequence. |
| `gene_product_type` | text | The class of gene product, as a short code: see [Gene product type codes](#gene-product-type-codes) below. |
| `gene_product_description` | text | Free-text description of the gene product, from GenoBase, e.g. `homoserine kinase`. |
| `cell_location` | text | Where the protein sits in the cell, e.g. `Cytoplasmic` (2,688 rows), `Integral Membrane Protein` (754), `Periplasmic` (361). Membrane proteins are expected to score low in a cell-free solubility assay. |
| `pdb_id` | text | A PDB structure ID for the protein, from GenoBase. Filled for 432 rows. |
| `scop_assignment` | text | SCOP structural-domain classifications, as `<id>; <name>` pairs separated by spaces, from GenoBase. Filled for 2,291 rows. |

#### Gene product type codes

eSOL does not define these codes. They come from Table 3 of
[Riley et al., *NAR* 2006](https://doi.org/10.1093/nar/gkj405), the *E. coli* K-12
annotation that eSOL's GenoBase fields draw on. That paper credits this field to
GenProtEC; eSOL credits GenoBase. A `p` prefix means the class is predicted, not
experimentally established. "Rows" counts the eSOL entries with each code; the
paper's own counts for the whole genome are close (1,094 enzymes against eSOL's 1,082).

| Code | Meaning | Rows | | Code | Meaning | Rows |
| --- | --- | ---: | --- | --- | --- | ---: |
| `e` | Enzyme | 1,082 | | `pe` | Enzyme, predicted | 383 |
| `t` | Transporter | 339 | | `pt` | Transporter, predicted | 245 |
| `r` | Regulator | 235 | | `pr` | Regulator, predicted | 156 |
| `m` | Membrane | 42 | | `pm` | Membrane, predicted | 206 |
| `f` | Factor | 144 | | `pf` | Factor, predicted | 59 |
| `s` | Structural component | 88 | | `ps` | Structural component, predicted | 37 |
| `c` | Carrier | 75 | | `pc` | Carrier, predicted | 41 |
| `lp` | Lipoprotein | 44 | | `cp` | Cell process | 56 |
| `l` | Leader peptide | 10 | | `su` | Pseudogene in common to MG1655 and W3110 | 54 |
| `h` | Phage or insertion-sequence (IS) element | 225 | | `d` | Partial information | 145 |
| `o` | Unknown function | 457 | | `ph` | **Not defined in the source** | 9 |

`ph` is not in Riley's table. By the `p` convention it would read as "phage/IS,
predicted", but that is an inference, not a published definition. The paper's codes `n`
(RNA) and `i` (site, `oriC`) do not occur in eSOL, which measured proteins only.

### `uniprot_proteins`

One row per protein in the *E. coli* K-12 MG1655 reference proteome, `UP000000625`
(about 4,400 rows), keyed on `accession`. The field descriptions follow UniProt's
[return fields](https://www.uniprot.org/help/return_fields).

| Column | Type | Meaning |
| --- | --- | --- |
| `accession` | text, **primary key** | UniProtKB accession, e.g. `P00393`. |
| `primary_gene_name` | text | The gene name UniProt treats as primary, e.g. `ndh`. |
| `protein_name` | text | UniProt's recommended protein name, followed by alternative names in brackets. |
| `organism` | text | Organism name, e.g. `Escherichia coli (strain K12)`. |
| `sequence_length` | integer | Number of residues, as UniProt reports it. Kept so it can be checked against `length(sequence)` rather than trusted. |
| `sequence` | text, not null | The canonical amino-acid sequence, one-letter codes, from the N- to the C-terminus. Entries with no sequence are skipped at load. |
| `fetched_at` | timestamptz | When this row was last loaded from UniProt. The proteome is re-released periodically, so this records which version the sequence came from. |

### `uniprot_locus_names`

One row per (protein, identifier) pair. It splits UniProt's multi-valued "ordered locus
names" field, so the join to eSOL is a plain equality.

| Column | Type | Meaning |
| --- | --- | --- |
| `accession` | text | The protein, referencing `uniprot_proteins.accession`. Rows are deleted with their protein. |
| `locus_name` | text, indexed | One ordered locus name for that protein: a B number (`b1109`) or a JW ID (`JW1095`). An entry whose gene annotations were merged can list several B numbers. |

The primary key is (`accession`, `locus_name`).

### `esol_with_sequence` (view)

The modelling input: each measured eSOL protein joined to its UniProt sequence through
`b_number = locus_name`. Rows where `solubility_pct` is `NULL` are left out. There are
3,133 rows, and the view is recomputed on every query, so it is never stale.

| Column | From | Meaning |
| --- | --- | --- |
| `jw_id`, `b_number`, `gene_name`, `solubility_pct`, `calculated_mw_kda`, `cell_location` | `esol_measurements` | As above. |
| `accession`, `protein_name`, `organism`, `sequence_length`, `sequence` | `uniprot_proteins` | As above. |

A protein can appear more than once: `b0621` and `b2094` each have two measured clones
that share one sequence. Which clone to keep is a step 3 modelling decision, so the view
does not de-duplicate.

## Documentation

`docs/build-log.md` records how each build step was done and why, with every command's
flags explained and links to the official documentation.
