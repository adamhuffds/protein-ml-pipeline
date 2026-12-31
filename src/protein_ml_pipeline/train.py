"""Train and compare baseline solubility models on the ProtParam features.

The point of this layer is a number to beat, not a good model. Step 4 swaps the 30
hand-built features for ESM-2 embeddings and has to improve on whatever comes out of
here; without this, "the embeddings work" has nothing to mean.

Three models, deliberately:

* `dummy` predicts the training mean. Its R^2 is 0 by construction, so its MAE and RMSE
  say what "no model at all" costs. A model is only interesting if it beats this.
* `ridge` is linear with an L2 penalty. The features are correlated with each other
  (length and molecular weight are nearly the same thing), which makes plain
  least-squares coefficients unstable; the penalty tames that.
* `random_forest` is non-linear and models interactions. Comparing it with ridge on the
  same split is what tells us whether the relationship needs more than a weighted sum.

XGBoost is deliberately absent: the plan admits it only if it earns its place over these.

**The scores from this module are optimistic.** The split is random, so near-identical
homologues sit in both halves and the model gets credit for recognising relatives rather
than for learning solubility. A split by sequence-identity cluster (MMseqs2) would
measure the real figure; it was dropped from scope and is the project's largest known
gap. The numbers here are a floor to beat, not a claim about new proteins.

**Compare feature sets on `cv_r2`, never `test_r2`.** One 613-protein split moves by
several points on its own, which is larger than the differences being compared.

Docs: https://scikit-learn.org/stable/modules/compose.html#pipeline
      https://scikit-learn.org/stable/modules/cross_validation.html

Run it with:

    uv run python -m protein_ml_pipeline.train
"""

import argparse
import logging
from collections.abc import Sequence

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import get_settings
from .dataset import (
    TARGET,
    embedding_columns,
    load_embedding_training_set,
    load_training_set,
)
from .db import connect
from .features.protparam import FEATURE_COLUMNS
from .model import SavedModel, save_model

logger = logging.getLogger(__name__)

# One seed for the split, the folds and the forest, so a re-run reproduces the table.
# Step 6 logs it to MLflow; until then it is the only thing making a run repeatable.
RANDOM_STATE = 0

TEST_SIZE = 0.2
CV_FOLDS = 5

# scikit-learn's scorer names. Negated because the convention is "higher is better", so
# an error has to be negative; the report flips the sign back.
# Docs: https://scikit-learn.org/stable/modules/model_evaluation.html#scoring-parameter
CV_SCORING = ("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2")


def make_models() -> dict[str, Pipeline]:
    """The models to compare, each as a Pipeline.

    Every model is wrapped in a Pipeline, even the ones that need no preprocessing, so
    they share one interface and cross-validation treats them identically.

    Why StandardScaler for ridge: the penalty is on the size of the coefficients, so it
    is only fair if the features are on comparable scales. Ours are not at all —
    molecular_weight runs to ~250,000 Da while frac_a sits near 0.09 — and unscaled, the
    penalty would fall almost entirely on the composition columns.

    Why the scaler belongs *inside* the Pipeline rather than applied to the frame first:
    a Pipeline refits it on each training fold, so the test fold's mean and variance
    never influence the transform. Scaling the whole frame up front leaks exactly that,
    and it is the most common way a cross-validation score comes out too good.

    Trees need no scaling (a split on "length > 300" is unchanged by rescaling), so the
    forest has no scaler.

    Docs: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
          https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
          https://scikit-learn.org/stable/common_pitfalls.html#data-leakage
    """
    return {
        "dummy": Pipeline([("model", DummyRegressor(strategy="mean"))]),
        "ridge": Pipeline(
            [
                ("scale", StandardScaler()),
                # alpha is the penalty strength. Left at the default: tuning it belongs
                # with step 6, where MLflow can record what was tried. No random_state,
                # because the default solver is deterministic.
                ("model", Ridge()),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=300,  # past ~300 the score plateaus and the cost does not
                        # n_jobs=-1 uses every core. Harmless here; in step 9's container it
                        # will be limited by the CPU quota rather than this setting.
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                )
            ]
        ),
    }


def feature_matrix(
    dataset: pd.DataFrame, columns: Sequence[str] | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Split the cleaned dataset into the feature matrix X and the target y.

    Columns are named explicitly rather than taken as "everything except the target", so
    that accession, jw_ids and n_measurements cannot wander into the model. Identifiers
    as features are a classic leak: a model can memorise them and score well without
    learning anything.

    `columns` defaults to the ProtParam baseline; the embedding run passes its own.
    """
    selected = list(columns) if columns is not None else list(FEATURE_COLUMNS)
    return dataset[selected].astype(float), dataset[TARGET].astype(float)


def score(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """MAE, RMSE and R^2 for one set of predictions.

    All three, because each hides something the others show. MAE is in percentage points
    and is the one to quote: "wrong by 20 points on average". RMSE punishes large misses
    harder, so RMSE >> MAE means a few badly wrong proteins. R^2 is the share of variance
    explained, which is what makes the comparison against the dummy explicit.

    Modern vs legacy: RMSE used to be `mean_squared_error(..., squared=False)`. The
    `squared` argument was deprecated in scikit-learn 1.4 and is gone in the installed
    1.10; `root_mean_squared_error` replaces it.

    Docs: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.root_mean_squared_error.html
    """
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def cross_validate_models(
    X: pd.DataFrame, y: pd.Series, models: dict[str, Pipeline] | None = None
) -> pd.DataFrame:
    """Cross-validate every model on the training data. Returns one row per model.

    KFold with shuffle=True because the dataset is ordered by accession, and an
    unshuffled fold would be a contiguous block of the genome. 5 folds is the usual
    compromise: enough training data per fold, cheap enough to re-run.

    Cross-validation rather than a single validation split because it also reports the
    spread across folds. A model whose MAE swings several points between folds has not
    really beaten one that is a little worse on average.

    Docs: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_validate.html
    """
    folds = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    rows = []
    for name, model in (models or make_models()).items():
        results = cross_validate(model, X, y, cv=folds, scoring=list(CV_SCORING))
        rows.append(
            {
                "model": name,
                "cv_mae": -results["test_neg_mean_absolute_error"].mean(),
                "cv_mae_sd": results["test_neg_mean_absolute_error"].std(),
                "cv_rmse": -results["test_neg_root_mean_squared_error"].mean(),
                "cv_r2": results["test_r2"].mean(),
                "cv_r2_sd": results["test_r2"].std(),
            }
        )
    return pd.DataFrame(rows)


def evaluate_on_test(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    models: dict[str, Pipeline] | None = None,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Fit each model on the training set and score it once on the test set.

    Returns the scores and the fitted models. The test set is touched exactly once per
    model, after cross-validation has done the choosing: scoring on it repeatedly while
    adjusting things turns it into a second training set and the number stops meaning
    anything.
    """
    fitted: dict[str, Pipeline] = {}
    rows = []
    for name, model in (models or make_models()).items():
        model.fit(X_train, y_train)
        fitted[name] = model
        scores = score(y_test, model.predict(X_test))
        rows.append({"model": name, **{f"test_{k}": v for k, v in scores.items()}})
    return pd.DataFrame(rows), fitted


def run(
    dataset: pd.DataFrame,
    models: dict[str, Pipeline] | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Cross-validate and test every model on an already-cleaned dataset.

    Separate from main() so the tests can drive it with a small frame and no database.
    `models` defaults to make_models(); the tests pass a cheaper forest so the suite
    stays fast. `columns` selects the feature set.

    The split depends only on RANDOM_STATE and the number of rows, so two feature sets
    over the same rows are trained and tested on exactly the same proteins. That is what
    makes the comparison in step 4 a comparison of features and nothing else.
    """
    models = models or make_models()
    X, y = feature_matrix(dataset, columns)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    logger.info("split: %d training rows, %d test rows", len(X_train), len(X_test))

    cv = cross_validate_models(X_train, y_train, models)
    test, _ = evaluate_on_test(X_train, y_train, X_test, y_test, models)
    return cv.merge(test, on="model")


def main(argv: list[str] | None = None) -> None:
    """Entry point for `python -m protein_ml_pipeline.train`."""
    parser = argparse.ArgumentParser(description="Train and compare solubility models.")
    parser.add_argument(
        "--features",
        choices=("protparam", "esm", "combined", "both", "all"),
        default="both",
        help=(
            "which feature set to train on: one of them, 'both' for protparam and esm "
            "side by side (default), or 'all' to add the two concatenated"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        help="HuggingFace model id for the embeddings, overriding esm_checkpoint",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="after comparing, fit the serving model on every row and save the artefact",
    )
    parser.add_argument(
        "--save-model",
        choices=("ridge", "random_forest"),
        default="random_forest",
        help="which model to save for serving (default: random_forest, the best so far)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    checkpoint = args.checkpoint or get_settings().esm_checkpoint
    wants_esm = args.features in ("esm", "combined", "both", "all")

    with connect() as conn:
        # One dataset either way. With embeddings attached, the ProtParam columns are
        # still there, so "both" compares two feature sets over identical rows — the
        # whole point of attaching rather than querying twice.
        if wants_esm:
            dataset, _ = load_embedding_training_set(conn, checkpoint)
        else:
            dataset, _ = load_training_set(conn)

    short_name = checkpoint.split("/")[-1]
    embeddings = embedding_columns(dataset) if wants_esm else []

    feature_sets: dict[str, Sequence[str]] = {}
    if args.features in ("protparam", "both", "all"):
        feature_sets["protparam"] = FEATURE_COLUMNS
    if args.features in ("esm", "both", "all"):
        feature_sets[f"esm ({short_name})"] = embeddings
    if args.features in ("combined", "all"):
        # Concatenation, not a choice between them: the two describe different things,
        # so the question is whether the embeddings add anything the descriptors miss.
        # Scaling matters more here than anywhere else, because the ProtParam columns
        # span molecular weight in the tens of thousands alongside fractions near 0.1
        # while every embedding dimension sits near unit scale. The Pipeline's
        # StandardScaler handles it for ridge; the forest is unaffected either way.
        feature_sets[f"combined (30 + {short_name})"] = [*FEATURE_COLUMNS, *embeddings]

    results = []
    for name, columns in feature_sets.items():
        logger.info("training on %s: %d features", name, len(columns))
        table = run(dataset, columns=list(columns))
        results.append(table.assign(features=name, n_features=len(columns)))

    combined = pd.concat(results, ignore_index=True)
    ordered = combined[
        ["features", "n_features", "model", "cv_mae", "cv_r2", "cv_r2_sd", "test_mae", "test_r2"]
    ]
    logger.info(
        "results on %d proteins (MAE in percentage points):\n%s",
        len(dataset),
        ordered.round(3).to_string(index=False),
    )
    logger.warning(
        "compare feature sets on cv_r2, not test_r2: a single %d-protein test split "
        "moves by several points on its own. And all of these are optimistic, because "
        "the split is random and homologues appear in both halves. A sequence-identity "
        "cluster split would measure the real figure; it is not built (see README).",
        round(len(dataset) * TEST_SIZE),
    )

    if args.save:
        save_serving_model(dataset, combined, args.save_model)


def save_serving_model(
    dataset: pd.DataFrame, results: pd.DataFrame, model_name: str
) -> None:
    """Fit the serving model on every row and write the artefact.

    **Fitted on all rows, not on the training split.** The scores above came from
    cross-validation and a held-out test set, which is how an honest estimate is
    produced; but once that estimate exists there is no reason to ship a model that saw
    only 80% of the data. The metrics travel with the artefact so the two cannot be
    confused.

    **Always the ProtParam features.** Serving one of the embedding models would mean
    torch and transformers inside the API container, hundreds of megabytes to run a
    random forest, and a prediction path that needs a GPU-era dependency to score a
    pasted sequence. The ProtParam features are also the ones that won.
    """
    X, y = feature_matrix(dataset, FEATURE_COLUMNS)
    pipeline = make_models()[model_name]
    pipeline.fit(X, y)

    scored = results[(results["features"] == "protparam") & (results["model"] == model_name)]
    metrics = (
        {
            column: float(scored.iloc[0][column])
            for column in ("cv_mae", "cv_r2", "cv_r2_sd", "test_mae", "test_r2")
        }
        if not scored.empty
        else {}
    )

    path = save_model(
        SavedModel(
            pipeline=pipeline,
            feature_columns=tuple(FEATURE_COLUMNS),
            target=TARGET,
            model_name=model_name,
            n_training_rows=len(dataset),
            metrics=metrics,
        )
    )
    logger.info("serving model ready at %s", path)


if __name__ == "__main__":
    main()
