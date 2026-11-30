# protein-ml-pipeline

End-to-end ML system that predicts protein properties from sequence: first solubility in
*E. coli*, then thermostability. It uses ESM-2 embeddings and scikit-learn.

## Setup

Requires [uv](https://docs.astral.sh/uv/) on Linux.

```bash
uv sync          # create .venv and install the package + dev tools exactly as pinned in uv.lock
uv run pytest    # run the test suite inside that environment
```
