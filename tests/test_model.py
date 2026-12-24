"""Tests for saving, loading and serving the trained model.

No database and no stored artefact: each test fits a tiny model, writes it to tmp_path
and reads it back. The point is the round trip and the input handling, which is what the
API depends on.
"""

import warnings
from pathlib import Path

import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from protein_ml_pipeline.features.protparam import FEATURE_COLUMNS, compute_features
from protein_ml_pipeline.model import (
    MIN_NUCLEOTIDE_LENGTH,
    TRAINED_MAX_LENGTH,
    SavedModel,
    clean_sequence,
    load_model,
    looks_like_nucleotides,
    predict,
    save_model,
)

SEQUENCE = "MTTPLKKIVIVGGGAGGLE"


def _frame(sequence: str) -> pd.DataFrame:
    """One row of ProtParam features, named, as the training code produces."""
    features = compute_features(sequence)
    return pd.DataFrame([[features[c] for c in FEATURE_COLUMNS]], columns=list(FEATURE_COLUMNS))


def _model(**overrides) -> SavedModel:
    """A fitted model over the real feature columns, predicting a constant.

    DummyRegressor keeps the artefact tiny and the assertions about plumbing rather than
    about predictions: the real forest pickles to over 100 MB.
    """
    # Fitted on a *named* DataFrame, exactly as train.py does. An earlier version of this
    # fixture fitted on a bare list, so scikit-learn recorded no feature names and the
    # tests could not reproduce the "X does not have valid feature names" warning that
    # real training provoked. A fixture that differs from production hides the bug it
    # exists to catch.
    pipeline = Pipeline([("model", DummyRegressor(strategy="constant", constant=42.0))])
    pipeline.fit(_frame(SEQUENCE), [42.0])

    defaults = {
        "pipeline": pipeline,
        "feature_columns": tuple(FEATURE_COLUMNS),
        "target": "solubility",
        "model_name": "dummy",
        "n_training_rows": 1,
        "metrics": {"cv_r2": 0.433},
    }
    return SavedModel(**{**defaults, **overrides})


# --------------------------------------------------------------------------- round trip


def test_save_then_load_round_trips(tmp_path: Path) -> None:
    path = save_model(_model(), tmp_path / "m.joblib")
    loaded = load_model(path)

    assert loaded.feature_columns == tuple(FEATURE_COLUMNS)
    assert loaded.model_name == "dummy"
    assert loaded.metrics == {"cv_r2": 0.433}
    assert loaded.sklearn_version
    assert loaded.trained_at.tzinfo is not None  # timezone-aware, so it means something


def test_saved_model_predicts_the_same_after_loading(tmp_path: Path) -> None:
    """The property that matters for serving: the artefact is the model, not a copy of
    something like it."""
    original = _model()
    path = save_model(original, tmp_path / "m.joblib")

    before = predict(original, SEQUENCE)["predicted_solubility_pct"]
    after = predict(load_model(path), SEQUENCE)["predicted_solubility_pct"]

    assert before == pytest.approx(after)


def test_missing_artefact_says_how_to_make_one(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="--save"):
        load_model(tmp_path / "absent.joblib")


def test_describe_is_json_friendly(tmp_path: Path) -> None:
    """The API serialises this straight to a response, so no objects may leak into it."""
    import json

    described = _model().describe()
    json.dumps(described)  # raises if anything is not serialisable

    assert described["n_features"] == len(FEATURE_COLUMNS)
    assert described["metrics"]["cv_r2"] == 0.433


# --------------------------------------------------------------------------- input


@pytest.mark.parametrize(
    "raw",
    [
        SEQUENCE,
        SEQUENCE.lower(),
        f">sp|P00393|NDH_ECOLI\n{SEQUENCE}",
        f"{SEQUENCE[:10]}\n{SEQUENCE[10:]}",
        f"  {SEQUENCE}  ",
        " ".join(SEQUENCE),
    ],
)
def test_pasted_input_is_normalised(raw: str) -> None:
    """Users paste FASTA records, wrapped lines, lowercase and stray spaces. All of it
    has to reach the model as the same sequence."""
    assert clean_sequence(raw) == SEQUENCE


def test_prediction_reports_the_features_behind_it() -> None:
    """A bare number is not useful to a protein scientist, and returning the inputs is
    what lets the UI show the model is not a black box."""
    result = predict(_model(), SEQUENCE)

    assert result["sequence_length"] == len(SEQUENCE)
    assert result["predicted_solubility_pct"] == pytest.approx(42.0)
    assert set(result["features"]) == set(FEATURE_COLUMNS)
    assert result["warnings"] == []


def test_non_protein_input_is_refused() -> None:
    with pytest.raises(ValueError, match="non-standard"):
        predict(_model(), "MKXL")


def test_empty_input_is_refused() -> None:
    with pytest.raises(ValueError, match="non-standard"):
        predict(_model(), ">just a header\n")


def test_sequence_longer_than_training_data_warns_but_still_predicts() -> None:
    """Extrapolation is reported, not refused: the caller decides what to do with a
    number that came from outside the training range."""
    result = predict(_model(), "MA" * TRAINED_MAX_LENGTH)

    assert result["predicted_solubility_pct"] == pytest.approx(42.0)
    assert any("extrapolation" in w for w in result["warnings"])


def test_prediction_outside_the_percentage_range_is_flagged() -> None:
    """Nothing constrains a regressor to 0-100, so an impossible value is surfaced
    rather than quietly clipped."""
    pipeline = Pipeline([("model", DummyRegressor(strategy="constant", constant=140.0))])
    pipeline.fit(_frame(SEQUENCE), [140.0])

    result = predict(_model(pipeline=pipeline), SEQUENCE)

    assert result["predicted_solubility_pct"] == pytest.approx(140.0)
    assert any("outside 0-100" in w for w in result["warnings"])


def test_prediction_passes_feature_names_to_sklearn() -> None:
    """Predicting must not warn about missing feature names.

    The pipeline is fitted on a named DataFrame, so scikit-learn recorded the names. A
    bare list at predict time warns and, more importantly, skips the name check — the one
    guard against this module's feature dict drifting out of step with the fitted model.
    Turning warnings into errors is how the test notices.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = predict(_model(), SEQUENCE)

    assert result["predicted_solubility_pct"] == pytest.approx(42.0)


def test_wrong_feature_names_are_rejected() -> None:
    """The payoff for passing names: a mismatch is an error, not a wrong number."""
    model = _model(feature_columns=tuple(FEATURE_COLUMNS[:-1]) + ("not_a_feature",))

    with pytest.raises(Exception, match="feature_names|not_a_feature|features"):
        predict(model, SEQUENCE)


# --------------------------------------------------------------------------- DNA


def test_long_nucleotide_sequence_is_recognised() -> None:
    """A, C, G, T and U are amino-acid codes too, so DNA passes protein validation."""
    assert looks_like_nucleotides("ATGC" * 10)
    assert looks_like_nucleotides("AUGC" * 10)


def test_short_nucleotide_like_peptide_is_not_flagged() -> None:
    """"ACGT" really is a tetrapeptide, so the check only fires once a protein of that
    composition would be vanishingly improbable."""
    assert not looks_like_nucleotides("ACGT")
    assert not looks_like_nucleotides("A" * (MIN_NUCLEOTIDE_LENGTH - 1))


def test_real_protein_is_not_mistaken_for_dna() -> None:
    assert not looks_like_nucleotides(SEQUENCE)
    assert not looks_like_nucleotides("ACGT" * 10 + "M")


def test_dna_prediction_warns_instead_of_failing() -> None:
    """Reported, not refused: the model has no business declaring what a sequence is,
    but it must not hand back a number as though it were meaningful."""
    result = predict(_model(), "ATGCATGCATGCATGCATGCATGC")

    assert result["predicted_solubility_pct"] == pytest.approx(42.0)
    assert any("nucleotide sequence" in w for w in result["warnings"])
