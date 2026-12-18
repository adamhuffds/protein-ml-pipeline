"""Tests for the baseline training layer.

No database and no real data: a synthetic frame with a signal planted in one column.
These tests check the wiring, not the science — that the right columns reach the model,
that the metrics mean what they say, that a run is reproducible, and that a real signal
is picked up. Whether 19.9 MAE is good is a question for the build log, not an assert.
"""

import logging

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from protein_ml_pipeline.dataset import TARGET
from protein_ml_pipeline.features.protparam import FEATURE_COLUMNS
from protein_ml_pipeline.train import (
    TEST_SIZE,
    feature_matrix,
    make_models,
    run,
    score,
)

ROWS = 200


def _cheap_models() -> dict:
    """make_models(), but with a 20-tree forest instead of 300.

    The suite runs on every save, and 300 trees over five folds dominates its runtime.
    Tree count changes the score slightly, not the wiring these tests check, and the
    real count stays in make_models() where the pipeline uses it.
    """
    models = make_models()
    models["random_forest"].set_params(model__n_estimators=20)
    return models


def _dataset(seed: int = 0) -> pd.DataFrame:
    """A frame shaped like dataset.clean()'s output, with solubility driven by length.

    The planted relationship is deliberately simple and noisy: every model should beat
    the dummy on it, and none should score perfectly.
    """
    rng = np.random.default_rng(seed)
    features = {c: rng.normal(size=ROWS) for c in FEATURE_COLUMNS}
    target = 50 - 8 * features["length"] + rng.normal(scale=3, size=ROWS)

    return pd.DataFrame(
        {
            "accession": [f"P{i:05d}" for i in range(ROWS)],
            "jw_ids": [f"JW{i:04d}" for i in range(ROWS)],
            "n_measurements": 1,
            TARGET: np.clip(target, 0, 100),
            **features,
        }
    )


# --------------------------------------------------------------------------- plumbing


def test_models_are_the_three_we_compare() -> None:
    models = make_models()
    assert set(models) == {"dummy", "ridge", "random_forest"}


def test_only_ridge_is_scaled() -> None:
    """Ridge needs scaling because its penalty is on coefficient size; trees do not,
    and a scaler there would be noise in the pipeline."""
    models = make_models()
    assert any(isinstance(step, StandardScaler) for _, step in models["ridge"].steps)
    assert not any(
        isinstance(step, StandardScaler) for _, step in models["random_forest"].steps
    )


def test_feature_matrix_excludes_identifiers() -> None:
    """accession and jw_ids must not reach the model: an identifier is memorisable, and
    a model that memorises one scores well while learning nothing."""
    X, y = feature_matrix(_dataset())

    assert list(X.columns) == list(FEATURE_COLUMNS)
    assert "accession" not in X.columns and "jw_ids" not in X.columns
    assert len(y) == ROWS


# --------------------------------------------------------------------------- metrics


def test_perfect_prediction_scores_perfectly() -> None:
    y = pd.Series([10.0, 50.0, 90.0])
    assert score(y, y) == pytest.approx({"mae": 0.0, "rmse": 0.0, "r2": 1.0})


def test_mean_prediction_scores_zero_r2() -> None:
    """The property that makes the dummy a meaningful floor."""
    y = pd.Series([10.0, 50.0, 90.0])
    assert score(y, pd.Series([50.0] * 3))["r2"] == pytest.approx(0.0)


def test_rmse_is_at_least_mae() -> None:
    """RMSE punishes large misses harder, so it can never be the smaller of the two.
    A big gap between them means a few badly wrong proteins rather than a uniform drift."""
    y = pd.Series([0.0, 50.0, 100.0])
    scores = score(y, pd.Series([0.0, 50.0, 0.0]))
    assert scores["rmse"] > scores["mae"]


# --------------------------------------------------------------------------- the run


@pytest.fixture(scope="module")
def results() -> pd.DataFrame:
    """One run shared by every test below: training three models is the slow part."""
    return run(_dataset(), _cheap_models())


def test_run_reports_every_model_with_cv_and_test_scores(results: pd.DataFrame) -> None:
    assert set(results["model"]) == {"dummy", "ridge", "random_forest"}
    for column in ("cv_mae", "cv_rmse", "cv_r2", "test_mae", "test_rmse", "test_r2"):
        assert column in results.columns
        assert results[column].notna().all()


def test_models_beat_the_dummy_on_a_planted_signal(results: pd.DataFrame) -> None:
    """If this fails, the features are not reaching the model at all."""
    scores = results.set_index("model")

    assert scores.loc["ridge", "test_mae"] < scores.loc["dummy", "test_mae"]
    assert scores.loc["random_forest", "test_mae"] < scores.loc["dummy", "test_mae"]
    assert scores.loc["ridge", "test_r2"] > 0.5


def test_run_is_reproducible() -> None:
    """One seed covers the split, the folds and the forest, so the table is stable.
    Without it, every re-run would move the numbers and comparing against step 4 would
    be guesswork."""
    pd.testing.assert_frame_equal(
        run(_dataset(), _cheap_models()), run(_dataset(), _cheap_models())
    )


def test_split_holds_back_test_size(caplog: pytest.LogCaptureFixture) -> None:
    """The split actually keeps TEST_SIZE back, so nothing trains on the test rows.

    caplog captures log records emitted during the test, which is how to assert on
    something a function reports but does not return.

    Docs: https://docs.pytest.org/en/stable/how-to/logging.html#caplog-fixture
    """
    with caplog.at_level(logging.INFO, logger="protein_ml_pipeline.train"):
        run(_dataset(), _cheap_models())

    held_back = round(ROWS * TEST_SIZE)
    assert f"{ROWS - held_back} training rows, {held_back} test rows" in caplog.text


def test_feature_matrix_selects_the_given_columns() -> None:
    """The comparison depends on this: one dataset, several column selections, so the
    rows and the split cannot differ between feature sets."""
    from protein_ml_pipeline.train import feature_matrix

    dataset = _dataset()
    chosen = ["length", "gravy"]

    X, y = feature_matrix(dataset, chosen)

    assert list(X.columns) == chosen
    assert len(y) == ROWS
    # Default is still the full ProtParam set.
    assert list(feature_matrix(dataset)[0].columns) == list(FEATURE_COLUMNS)


def test_same_columns_give_the_same_split() -> None:
    """Two feature sets over one dataset are trained and tested on the same proteins."""
    dataset = _dataset()
    a = run(dataset, _cheap_models(), columns=["length", "gravy"])
    b = run(dataset, _cheap_models(), columns=["length", "gravy"])

    pd.testing.assert_frame_equal(a, b)
    # The dummy ignores the features entirely, so it is the check that the target and
    # the split are identical no matter which columns were chosen.
    full = run(dataset, _cheap_models())
    assert a.set_index("model").loc["dummy", "test_mae"] == pytest.approx(
        full.set_index("model").loc["dummy", "test_mae"]
    )
