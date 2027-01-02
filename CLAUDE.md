# protein-ml-pipeline

An end-to-end ML system that predicts protein solubility in *E. coli* from sequence.
ProtParam features, ESM-2 embeddings, scikit-learn, Postgres, FastAPI, React.

**Status:** the build is finished.

## Environment

- **Linux (Ubuntu).** All shell commands, paths and install instructions assume Linux.
- **Package management: `uv`.** Note that `uv run` can reach the network: a broken `.venv`
  interpreter makes it download a managed Python.
- **Local Postgres**, connected to over TCP as the `postgres` role. Adam runs all database
  creation and admin commands.

## Keeping things in sync

- Notebook 1 derives the cleaning rules itself and doesn't import `dataset.py`, so nothing
  checks that the two agree. If the cleaning rules in `dataset.py` change, re-run and update
  notebook 1 by hand.
