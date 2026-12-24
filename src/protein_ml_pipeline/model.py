"""Save, load and serve the trained model.

This is the serving side: everything the API needs and nothing it does not. In
particular it imports scikit-learn and Biopython but **not** torch or transformers, so a
container that only serves predictions does not ship a deep-learning framework to run a
random forest.

The artefact is a joblib pickle, which is not committed. The fitted forest is over
100 MB, past GitHub's per-file limit, and fitting takes about a second — so the
repository carries the code that builds it. A committed model would also go stale
silently the moment the features or the cleaning rules changed: nothing would fail, it
would simply keep predicting from the old world.

Docs: https://scikit-learn.org/stable/model_persistence.html
      https://joblib.readthedocs.io/en/stable/persistence.html

Run it with:

    uv run python -m protein_ml_pipeline.model "MTTPLKKIVIVGGG..."
"""

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from .config import get_settings
from .features.protparam import compute_features

logger = logging.getLogger(__name__)

# Longest sequence the training set contained. Not a hard limit for ProtParam, which
# happily scores any length, but predictions beyond it are extrapolation and the API says
# so rather than quietly returning a number.
TRAINED_MAX_LENGTH = 1024

# A, C, G, T and U are all one-letter amino-acid codes as well as nucleotide codes —
# alanine, cysteine, glycine, threonine and selenocysteine. So a pasted DNA or RNA
# sequence passes every protein validation there is and gets a confident, meaningless
# prediction. Someone will do this.
#
# It cannot be proven: "ACGT" really is a tetrapeptide. But a genuine protein of 20 or
# more residues drawn only from those letters has a probability around 1e-14, so above
# that length it is safe to say so. Reported as a warning rather than refused, because
# the model has no business declaring what a sequence is.
NUCLEOTIDE_ALPHABET = frozenset("ACGTU")
MIN_NUCLEOTIDE_LENGTH = 20


@dataclass
class SavedModel:
    """A fitted pipeline plus everything needed to use it safely later.

    The metadata is not decoration. `feature_columns` is the order the pipeline was fitted
    on: pass columns in a different order and scikit-learn will happily predict from
    mismatched values, giving confident nonsense instead of an error. `sklearn_version`
    makes a version mismatch a clear message rather than a subtle behaviour change, since
    pickles are not portable across library versions.
    """

    pipeline: Pipeline
    feature_columns: tuple[str, ...]
    target: str
    model_name: str
    n_training_rows: int
    metrics: dict[str, float] = field(default_factory=dict)
    sklearn_version: str = sklearn.__version__
    trained_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def describe(self) -> dict[str, Any]:
        """A JSON-serialisable summary, for the API's model-card endpoint."""
        return {
            "model": self.model_name,
            "target": self.target,
            "n_features": len(self.feature_columns),
            "n_training_rows": self.n_training_rows,
            "metrics": self.metrics,
            "sklearn_version": self.sklearn_version,
            "trained_at": self.trained_at.isoformat(),
        }


def save_model(model: SavedModel, path: Path | None = None) -> Path:
    """Write the artefact, creating its directory. Returns where it went."""
    path = path or get_settings().model_path
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info(
        "saved %s (%.1f MB) to %s", model.model_name, path.stat().st_size / 1e6, path
    )
    return path


def load_model(path: Path | None = None) -> SavedModel:
    """Load the artefact, with a message that says what to do if it is missing.

    Only ever load an artefact this project produced: unpickling executes arbitrary code,
    so a pickle from an untrusted source is a remote-code-execution vector. That is why
    the API loads from a configured path rather than from anything a request names.
    """
    path = path or get_settings().model_path
    if not path.exists():
        raise FileNotFoundError(
            f"no model at {path}. Train one first: "
            "`uv run python -m protein_ml_pipeline.train --save`"
        )

    model: SavedModel = joblib.load(path)
    if model.sklearn_version != sklearn.__version__:
        # A warning rather than a refusal: it usually still works, and failing hard would
        # be worse than saying so. Silence is the only unacceptable option.
        logger.warning(
            "model was fitted with scikit-learn %s but %s is installed; "
            "retrain if predictions look wrong",
            model.sklearn_version,
            sklearn.__version__,
        )
    return model


def clean_sequence(raw: str) -> str:
    """Normalise a pasted sequence: strip FASTA headers, whitespace and case.

    Users paste whatever they have — a FASTA record, a sequence with line breaks from a
    UniProt page, lowercase text. Normalising here means the API accepts all of it, and
    `compute_features` still refuses anything that is genuinely not a protein sequence.
    """
    lines = [line for line in raw.strip().splitlines() if not line.startswith(">")]
    return "".join(lines).replace(" ", "").replace("\t", "").upper()


def looks_like_nucleotides(sequence: str) -> bool:
    """True if the sequence is long enough to be confidently DNA or RNA rather than protein.

    See NUCLEOTIDE_ALPHABET for why this check exists and why it is a heuristic.
    """
    return (
        len(sequence) >= MIN_NUCLEOTIDE_LENGTH
        and set(sequence) <= NUCLEOTIDE_ALPHABET
    )


def predict(model: SavedModel, raw_sequence: str) -> dict[str, Any]:
    """Predict solubility for one sequence. Returns the prediction and how it was made.

    The features are returned alongside the number on purpose: a prediction with no
    explanation is not much use to a protein scientist, and showing the inputs makes the
    model inspectable in the UI rather than a black box.

    Raises:
        ValueError: if the sequence is empty or has non-standard residues, from
            compute_features.
    """
    sequence = clean_sequence(raw_sequence)
    features = compute_features(sequence)  # raises on empty or non-standard input

    # A one-row DataFrame *with column names*, not a bare list. Training fits on a named
    # frame, so scikit-learn recorded the feature names; predicting from a plain list
    # warns ("X does not have valid feature names") and, worse, skips the check. Passing
    # names lets scikit-learn verify them, which turns a mismatch between this dict and
    # the fitted pipeline into an error instead of a confident wrong answer.
    row = pd.DataFrame(
        [[features[column] for column in model.feature_columns]],
        columns=list(model.feature_columns),
    )
    prediction = float(model.pipeline.predict(row)[0])

    warnings: list[str] = []
    if looks_like_nucleotides(sequence):
        warnings.append(
            "this looks like a nucleotide sequence, not a protein: every residue is "
            "A, C, G, T or U. Those are also amino-acid codes, so the prediction below "
            "is arithmetically valid but almost certainly meaningless. Translate the "
            "sequence first."
        )
    if len(sequence) > TRAINED_MAX_LENGTH:
        warnings.append(
            f"{len(sequence)} residues is longer than anything in the training set "
            f"({TRAINED_MAX_LENGTH} max); this is extrapolation"
        )
    if not 0 <= prediction <= 100:
        # The target is a percentage, but nothing constrains a regressor to that range.
        # Reported rather than clipped, so the UI can show what the model actually said.
        warnings.append(f"prediction {prediction:.1f} falls outside 0-100%")

    return {
        "sequence_length": len(sequence),
        "predicted_solubility_pct": prediction,
        "features": features,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> None:
    """Entry point: `python -m protein_ml_pipeline.model <sequence>`."""
    import argparse

    parser = argparse.ArgumentParser(description="Predict solubility for one sequence.")
    parser.add_argument("sequence", help="amino-acid sequence, FASTA or plain")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    result = predict(load_model(), args.sequence)
    logger.info(
        "%d residues -> %.1f%% soluble%s",
        result["sequence_length"],
        result["predicted_solubility_pct"],
        "".join(f"\n  warning: {w}" for w in result["warnings"]),
    )


if __name__ == "__main__":
    main()
