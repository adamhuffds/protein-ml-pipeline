"""Smoke test: proves the environment, packaging and pytest wiring all work.

If this fails, nothing else is worth running. It checks that the package is installed
into the venv (not just sitting on sys.path) and that its metadata is readable.
"""

from importlib.metadata import version

import protein_ml_pipeline


def test_package_imports_with_version() -> None:
    # The version only matches if the package was installed from pyproject.toml.
    # A stray copy on sys.path would have no metadata, so version() would raise.
    assert protein_ml_pipeline.__version__ == version("protein-ml-pipeline")
