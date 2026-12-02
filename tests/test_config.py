"""Tests for the settings layer."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from protein_ml_pipeline.config import (
    Settings,
    find_project_root,
    get_settings,
    load_settings,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_get_settings_is_cached() -> None:
    """get_settings() parses the environment once and hands back the same object.

    Worth a test because the caching is the whole reason it is a function: if the
    lru_cache were dropped, every call would re-read `.env` and the bug would be silent.
    """
    assert get_settings() is get_settings()


def test_database_url_is_required(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """A missing DATABASE_URL fails loudly, at a point where the message is useful.

    monkeypatch.chdir sends pydantic's `.env` lookup at an empty temporary directory, and
    delenv clears any value inherited from the real shell, so this is a true "nothing
    configured" state. Both are undone automatically when the test ends.

    Docs: https://docs.pytest.org/en/stable/how-to/monkeypatch.html
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    # Settings() directly, not get_settings(), because the latter may hold a cached value
    # from another test.
    with pytest.raises(ValidationError):
        Settings()  # type: ignore[call-arg]


def test_malformed_database_url_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """PostgresDsn rejects a URL with the wrong scheme.

    This is the payoff for typing the field as PostgresDsn instead of str: the error
    arrives here, naming the field, rather than later as a driver-level failure part-way
    through an ingest run.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", "mysql://user:pw@127.0.0.1:3306/db")

    with pytest.raises(ValidationError):
        Settings()  # type: ignore[call-arg]


def test_data_paths_hang_off_data_dir(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """The derived paths follow data_dir, so one setting moves all of them."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:pw@127.0.0.1:5432/db")
    monkeypatch.setenv("DATA_DIR", "/elsewhere")

    settings = Settings()  # type: ignore[call-arg]

    assert settings.esol_csv.is_relative_to("/elsewhere")
    assert settings.uniprot_tsv.is_relative_to("/elsewhere")


def test_find_project_root_walks_up(tmp_path: Path) -> None:
    """The marker is found from a nested directory, and absent above the project."""
    nested = REPO_ROOT / "tests" / "data"
    assert find_project_root(nested) == REPO_ROOT
    # tmp_path is outside any checkout, so there is nothing to find.
    assert find_project_root(tmp_path) is None


def test_settings_load_from_a_subdirectory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Running a command from a subdirectory still finds `.env` and the data directory.

    The bug this pins: `env_file=".env"` is resolved against the shell's cwd, so
    `python -m protein_ml_pipeline.ingest.esol` from anywhere but the repo root failed with
    "database_url Field required", and a relative data_dir pointed at a directory that did
    not exist. Both are now anchored to the project root.
    """
    if not (REPO_ROOT / ".env").is_file():
        pytest.skip("no .env in the checkout")

    monkeypatch.chdir(REPO_ROOT / "tests" / "data")
    settings = load_settings()

    assert settings.database_url is not None
    assert settings.data_dir == REPO_ROOT / "data"
    assert settings.esol_csv == REPO_ROOT / "data" / "raw" / "esol" / "esol.csv"
