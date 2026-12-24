"""Central configuration for the pipeline.

Every setting (database URLs, data paths, model checkpoint names) is declared here as a
typed field and read from environment variables or the `.env` file, rather than appearing
as a literal somewhere in a module.

Docs: https://docs.pydantic.dev/latest/concepts/pydantic_settings/
"""

from functools import lru_cache
from pathlib import Path

from pydantic import PostgresDsn, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The file that marks the top of the project. pyproject.toml is the right marker because
# it is what defines the project to begin with, and `uv` finds the project the same way.
ROOT_MARKER = "pyproject.toml"


def find_project_root(start: Path | None = None) -> Path | None:
    """Walk up from `start` (default: the current directory) looking for ROOT_MARKER.

    Returns None if there is no project above the starting point, which is a legitimate
    state: an installed wheel running from an arbitrary directory has no checkout to find.

    Docs: https://docs.python.org/3/library/pathlib.html#pathlib.PurePath.parents
    """
    origin = (start or Path.cwd()).resolve()
    for directory in (origin, *origin.parents):
        if (directory / ROOT_MARKER).is_file():
            return directory
    return None


class Settings(BaseSettings):
    """All pipeline settings, validated on construction.

    Field names are matched to environment variables case-insensitively, so
    `database_url` is populated from `DATABASE_URL`.
    """

    # Modern vs legacy: pydantic v1 configured settings with an inner `class Config:`.
    # pydantic v2 replaced that with this `model_config` dict. The v1 form is still
    # widely shown in tutorials and silently does nothing in v2.
    model_config = SettingsConfigDict(
        # The fallback, used when Settings() is constructed directly. It is relative to
        # the current working directory, because pydantic does not search upwards.
        # load_settings() below passes an absolute path instead, found by walking up to
        # the project root, so running a command from a subdirectory still works.
        env_file=".env",
        env_file_encoding="utf-8",
        # Ignore unrelated variables in the environment instead of raising. Without this,
        # any stray variable in `.env` becomes a hard validation error.
        extra="ignore",
    )

    # PostgresDsn parses and validates the URL, so a typo fails here with a clear message
    # rather than as a confusing driver error deep inside an ingest run. psycopg wants a
    # plain string, so callers wrap it in str().
    database_url: PostgresDsn

    # Optional: only the test suite needs it, and CI may run without a database at all.
    test_database_url: PostgresDsn | None = None

    # Root for downloaded and generated files. Gitignored. A relative value is anchored to
    # the project root by the validator below, so `data` means the same directory wherever
    # the command was run from.
    data_dir: Path = Path("data")

    # Where the trained model artefact is written. Also gitignored: the fitted forest
    # pickles to over 100 MB, which exceeds GitHub's per-file limit, and fitting it takes
    # about a second — so the repository ships the code that builds it, not the artefact.
    # A committed model would also go stale silently the moment the features or the
    # cleaning rules changed.
    model_dir: Path = Path("models")

    @model_validator(mode="after")
    def _anchor_relative_paths(self) -> "Settings":
        """Resolve relative directories against the project root, not the shell's cwd.

        Without this, `uv run python -m ...ingest.esol` from a subdirectory looks for
        `./data/raw/esol/esol.csv` there and reports a missing file. An absolute DATA_DIR
        or MODEL_DIR is left exactly as given.

        Docs: https://docs.pydantic.dev/latest/concepts/validators/#model-validators
        """
        root = find_project_root()
        if root is None:
            return self
        if not self.data_dir.is_absolute():
            self.data_dir = root / self.data_dir
        if not self.model_dir.is_absolute():
            self.model_dir = root / self.model_dir
        return self

    @property
    def model_path(self) -> Path:
        """The trained model artefact, written by `train.py --save`."""
        return self.model_dir / "solubility.joblib"

    # The ESM-2 checkpoint to embed with, as a HuggingFace model id. Settings rather than
    # a literal so that comparing checkpoints is a configuration change, not an edit.
    # Weights are cached under ~/.cache/huggingface on first use.
    # Sizes: t6_8M (320 dims) is the one to develop against; t33_650M (1280) is the
    # standard research checkpoint but far slower on CPU. t36_3B and t48_15B are out of
    # reach without a GPU.
    esm_checkpoint: str = "facebook/esm2_t6_8M_UR50D"

    # Sequences per forward pass. Larger is faster until memory becomes the limit; 8 is
    # comfortable on CPU for proteins of ~300 residues.
    esm_batch_size: int = 8

    @property
    def esol_csv(self) -> Path:
        """The eSOL release as downloaded and unzipped.

        Source: https://dbarchive.biosciencedbc.jp/en/esol/data-1.html
        eSOL (c) Hideki Taguchi (Tokyo Institute of Technology), CC BY-SA 2.1 Japan.
        """
        return self.data_dir / "raw" / "esol" / "esol.csv"

    @property
    def uniprot_tsv(self) -> Path:
        """The cached E. coli K-12 proteome download (written in a later layer)."""
        return self.data_dir / "raw" / "uniprot" / "ecoli_k12_proteome.tsv"


def load_settings() -> Settings:
    """Build Settings, reading the `.env` at the project root whatever the cwd is.

    Uncached, so tests can exercise the discovery. Application code calls get_settings().

    `_env_file` is pydantic-settings' per-instance override of the `env_file` in
    model_config. A path that does not exist is ignored rather than an error, so this is
    also correct when there is no `.env` at all and the values come from the real
    environment, as they will in Docker and CI.

    Docs: https://docs.pydantic.dev/latest/concepts/pydantic_settings/#dotenv-env-support
    """
    root = find_project_root()
    env_file = root / ".env" if root is not None else ".env"
    return Settings(_env_file=env_file)  # type: ignore[call-arg]  # fields come from the environment


@lru_cache
def get_settings() -> Settings:
    """Return the settings, parsing the environment only once.

    Deliberately a function rather than a module-level `settings = Settings()`: at module
    level, a missing `DATABASE_URL` raises while the module is being *imported*, which
    breaks unrelated tests and makes the real cause hard to see. lru_cache keeps it to a
    single parse per process.

    Docs: https://docs.python.org/3/library/functools.html#functools.lru_cache
    """
    return load_settings()
