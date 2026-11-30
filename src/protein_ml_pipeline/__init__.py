"""Protein property prediction pipeline: ingest, features, training and serving."""

from importlib.metadata import version

# Read the version from the installed package metadata so pyproject.toml stays the single
# source of truth. The older pattern of hard-coding __version__ = "0.1.0" here drifts.
# Docs: https://docs.python.org/3/library/importlib.metadata.html#distribution-versions
__version__: str = version("protein-ml-pipeline")
