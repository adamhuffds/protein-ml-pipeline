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

## Documentation

`docs/build-log.md` records how each build step was done and why, with every command's
flags explained and links to the official documentation.
