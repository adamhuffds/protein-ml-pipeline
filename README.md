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

## Getting the raw data

The raw datasets are **not committed** — download them yourself. Only eSOL needs doing by
hand; UniProt is fetched automatically by the ingest step below.

### eSOL

1. Open the [eSOL data page](https://dbarchive.biosciencedbc.jp/en/esol/data-1.html).
2. Download **`esol.zip`** (192 KB).
3. Extract it and put the CSV at **`data/raw/esol/esol.csv`**, creating the directories if
   they do not exist. That exact path is what the loader reads; it is set by `esol_csv` in
   `src/protein_ml_pipeline/config.py` if you would rather keep the data elsewhere.

Check you have the right file before loading it:

```bash
wc -l data/raw/esol/esol.csv   # 4133 — 4,132 entries plus the header
sha256sum data/raw/esol/esol.csv
# dfb04bdd0b7de1c0b0c51940c09390e93216adaef88fd297b1707aec8aea7068
```

The checksum is for the release used here, dated 2012-08-06. A different digest means the
`LATEST` archive has been updated since: the loader will still run, but the row counts
quoted throughout this README may not reproduce exactly.

eSOL is CC BY-SA 2.1 Japan — see [Data sources](#data-sources) for the attribution that
must travel with it.

### UniProt

Nothing to do. `ingest.uniprot` pages through the UniProt REST API and caches the result
at `data/raw/uniprot/ecoli_k12_proteome.tsv`, fetching it again only when passed
`--refresh`.

## Data ingest

```bash
uv run python -m protein_ml_pipeline.ingest.esol      # load the eSOL solubility labels
uv run python -m protein_ml_pipeline.ingest.uniprot   # fetch and load UniProt sequences
```

Then compute the baseline features and check the cleaned training set:

```bash
uv run python -m protein_ml_pipeline.features.protparam   # ProtParam features for every protein
uv run python -m protein_ml_pipeline.dataset              # print the label-cleaning report
```

All of these are idempotent, so re-running them is safe.

## Notebooks

Two notebooks walk through the analysis that produced the pipeline, in order.

```bash
uv sync --group notebook    # ipykernel, matplotlib, seaborn (not installed by default)
```

Then open them in VSCode or any Jupyter front end and select the project's `.venv`.

| Notebook | What it covers |
| --- | --- |
| `01-data-and-cleaning-decisions.ipynb` | The SQL join, then each cleaning rule derived and applied in pandas: non-standard residues, the molecular-weight cross-check, the length cutoff, clipping, duplicate clones |
| `02-model-training-and-evaluation.ipynb` | The three models built in scikit-learn, why each is there, cross-validation against a single split, residual analysis, feature importance, and the ESM-2 comparison |

The analysis is worked through in plain pandas and scikit-learn, so each decision is
visible rather than hidden behind a function call. Both notebooks close by packaging their
rules into the module that runs them in production, and asserting the two agree:

```
The module reproduces this notebook exactly.
train.py reproduces this notebook exactly.
```

If they ever drift apart, that cell fails loudly instead of the notebook quietly becoming
fiction.

## Baseline model

```bash
uv run python -m protein_ml_pipeline.train   # compare the baseline models
```

Three models on the 30 ProtParam features, 3,062 proteins, 5-fold cross-validation:

| Model | CV MAE | CV R² | R² spread across folds |
| --- | ---: | ---: | ---: |
| Predict the mean | 28.4 | -0.004 | 0.004 |
| Ridge regression | 20.6 | 0.390 | 0.023 |
| Random forest | 19.8 | **0.433** | 0.030 |

MAE is in percentage points of solubility, against a target whose standard deviation is
32 points.

**Every score in this README is cross-validated**, not taken from the held-out test split.
A single 613-protein split moves by several points on its own: dropping 16 rows once
shifted test R² from 0.406 to 0.363 while cross-validated R² *rose* from 0.374 to 0.390.
Averaging five folds gives a tighter estimate, and the model comparisons below turn on
differences smaller than the noise in one split.

**These scores are optimistic.** The split is random, so near-identical homologues appear
in both halves and the model is partly rewarded for recognising relatives. Cross-validation
does not fix this — the folds are random too, so it is a more precise estimate of the same
optimistic quantity. A sequence-identity cluster split (MMseqs2) would measure the real
figure and was dropped from scope; it is the largest known gap in this project, and the
scores would fall. They are not a claim about unseen proteins.

## ESM-2 embeddings

```bash
uv run python -m protein_ml_pipeline.features.esm        # embed the proteome (~12 min, 8M checkpoint)
uv run python -m protein_ml_pipeline.train --features all # compare every feature set
```

Each protein's residue vectors are averaged into one vector, excluding the `<cls>`,
`<eos>` and `<pad>` tokens. ESM-2 ships no trained pooler, so `pooler_output` is a
randomly initialised layer and cannot be used.

Compared on the same 3,062 proteins and the same split, by cross-validated R²:

| Features | Ridge | Random forest |
| --- | ---: | ---: |
| ProtParam (30) | **0.390** | **0.433** |
| ESM-2 `t6_8M` (320) | 0.334 | 0.372 |
| Both concatenated (350) | 0.348 | 0.429 |

**The small checkpoint loses to the hand-built features and adds nothing when combined
with them.** This is a claim about `esm2_t6_8M`, the smallest ESM-2 — 6 layers and about
1% of the 650M checkpoint's parameters — not about protein language models in general.
The larger checkpoints are the open question; the blocker is CPU time. The UniProt step downloads the *E. coli*
K-12 proteome once and caches it under `data/raw/`; pass `--refresh` to fetch it again.

The result is the `esol_with_sequence` view: **3,133 proteins** with both a measured
solubility and a sequence.

## Prediction service

```bash
uv run python -m protein_ml_pipeline.train --features protparam --save  # fit on every row, write models/
uv run fastapi dev src/protein_ml_pipeline/api.py                       # API on :8000
cd frontend && npm run dev                                              # UI on :5173
```

Open <http://localhost:5173> to paste a sequence, or <http://127.0.0.1:8000/docs> for the
API documentation generated from the pydantic models.

| Endpoint | Returns |
| --- | --- |
| `POST /api/predict` | Predicted solubility, the 30 features behind it, and any warnings |
| `GET /api/model` | Metrics, training size, and the caveats they carry |
| `GET /api/health` | Whether the process is up, and whether a model is loaded |
| `GET /api/examples` | Six measured proteins spanning the range, for comparison |

**The prediction path touches neither the database nor PyTorch.** A sequence becomes
ProtParam features becomes a number, in process. Postgres serves only the example
proteins, and its absence empties that one endpoint rather than breaking the service.

The fitted model is not committed. The random forest pickles to 105 MB — above GitHub's
limit — and a pickle is bound to the scikit-learn version that wrote it, so `--save`
regenerates it locally in seconds. `models/` is gitignored.

**Pasted DNA is flagged, not rejected.** A, C, G, T and U are one-letter amino-acid codes
as well as nucleotide codes, so a nucleotide sequence passes every protein validation
there is and comes back with a confident, meaningless number. Any sequence of 20 or more
residues drawn only from those five letters is called out — a real protein of that
composition has a probability around 1e-14 — but still scored, because the model has no
business declaring what a sequence is.

The UI is Vite, React and TypeScript with [Mantine](https://mantine.dev) components. Its
dev server proxies `/api` to the backend, so the browser sees a single origin and
cross-origin rules never apply during development.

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

### `protparam_features`

The baseline features, computed by Biopython's
[ProtParam](https://biopython.org/docs/latest/api/Bio.SeqUtils.ProtParam.html) from each
`uniprot_proteins` sequence: 4,393 rows, keyed on `accession`. Every column depends on
the sequence alone, never on a label. The table is rebuilt from scratch on every run.
The 10 proteins containing a residue outside the standard 20 (selenocysteine `U` or
unknown `X`) have no row.

| Column | Type | Meaning |
| --- | --- | --- |
| `accession` | text, **primary key** | The protein, referencing `uniprot_proteins.accession`. |
| `length` | integer | Number of residues. |
| `molecular_weight` | double | Molecular weight in **Da** (eSOL's `calculated_mw_kda` is in kDa). |
| `isoelectric_point` | double | Predicted pI. |
| `charge_ph7` | double | Predicted net charge at pH 7.0. |
| `gravy` | double | Grand average of hydropathy: mean Kyte–Doolittle score. Positive means hydrophobic. |
| `aromaticity` | double | Fraction of residues that are F, W or Y. |
| `instability_index` | double | Guruprasad et al. (1990) instability index. Above 40 predicts a protein that is unstable *in vivo*. |
| `helix_fraction`, `turn_fraction`, `sheet_fraction` | double | Fraction of residues that favour helix (V I Y F W L), turn (N P G S) or sheet (E M A L). The sets overlap, so the three need not sum to 1. |
| `frac_a` … `frac_y` | double | Amino-acid composition: 20 columns, one per standard residue, as fractions summing to 1. |
| `computed_at` | timestamptz | When the row was computed. |

### `esol_with_sequence` (view)

The modelling input: each measured eSOL protein joined to its UniProt sequence through
`b_number = locus_name`. Rows where `solubility_pct` is `NULL` are left out. There are
3,133 rows, and the view is recomputed on every query, so it is never stale.

| Column | From | Meaning |
| --- | --- | --- |
| `jw_id`, `b_number`, `gene_name`, `solubility_pct`, `calculated_mw_kda`, `cell_location` | `esol_measurements` | As above. |
| `accession`, `protein_name`, `organism`, `sequence_length`, `sequence` | `uniprot_proteins` | As above. |

A protein can appear more than once: `b0621` and `b2094` each have two measured clones
that share one sequence. The view does not de-duplicate; `dataset.py` does, as
described next.

### The training set (built in Python, not stored)

`protein_ml_pipeline.dataset` joins the view to `protparam_features` and cleans the
labels in four visible steps. On the current data:

| Step | Rule | Rows |
| --- | --- | ---: |
| Start | Labelled rows in `esol_with_sequence` | 3,133 |
| 1 | Drop sequences with no features (an `X` residue) | −3 |
| 2 | Drop rows whose published MW differs from the sequence's by more than 5%: eSOL measured a different construct | −52 |
| 3 | Drop sequences longer than 1,024 residues (ESM-2's context limit, applied here so every feature set trains on the same rows) | −16 |
| 4 | Clip solubility at 100% | 223 clipped |
| 5 | Average sequences with more than one measurement | −0 |
| Result | One row per sequence, target column `solubility` | 3,062 |

All four duplicate clones (`dcuC` and `gatA`) are dropped at step 2, not averaged: each
clone is a different construct, and none matches the full UniProt sequence.

## Documentation

`docs/build-log.md` records how each build step was done and why, with every command's
flags explained and links to the official documentation.
