"""Tests for the HTTP API.

Driven through FastAPI's TestClient, which runs the app in-process: no server to start,
no port to bind, real routing and real validation. The model is injected with a
dependency override, so these tests need neither a trained artefact nor a database.

Docs: https://fastapi.tiangolo.com/tutorial/testing/
      https://fastapi.tiangolo.com/advanced/testing-dependencies/
"""

from collections.abc import Iterator

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from protein_ml_pipeline.api import app, get_model
from protein_ml_pipeline.features.protparam import FEATURE_COLUMNS, compute_features
from protein_ml_pipeline.model import SavedModel

SEQUENCE = "MTTPLKKIVIVGGGAGGLE"


def _model() -> SavedModel:
    """A fitted constant model over the real feature columns, named as in training."""
    features = compute_features(SEQUENCE)
    frame = pd.DataFrame(
        [[features[c] for c in FEATURE_COLUMNS]], columns=list(FEATURE_COLUMNS)
    )
    pipeline = Pipeline([("model", DummyRegressor(strategy="constant", constant=42.0))])
    pipeline.fit(frame, [42.0])

    return SavedModel(
        pipeline=pipeline,
        feature_columns=tuple(FEATURE_COLUMNS),
        target="solubility",
        model_name="dummy",
        n_training_rows=3062,
        metrics={"cv_r2": 0.433, "cv_mae": 19.751},
    )


@pytest.fixture
def client() -> Iterator[TestClient]:
    """A client whose model dependency is overridden, bypassing lifespan loading.

    dependency_overrides is FastAPI's built-in seam for this. The alternative — writing
    an artefact to disk and letting lifespan find it — would test joblib again rather
    than the HTTP layer.
    """
    app.dependency_overrides[get_model] = _model
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def client_without_model() -> Iterator[TestClient]:
    """A client with no model at all, to check the 503 path."""
    with TestClient(app) as test_client:
        test_client.app.state.model = None
        yield test_client


# --------------------------------------------------------------------------- predict


def test_predict_returns_the_number_and_its_inputs(client: TestClient) -> None:
    response = client.post("/api/predict", json={"sequence": SEQUENCE})

    assert response.status_code == 200
    body = response.json()
    assert body["predicted_solubility_pct"] == pytest.approx(42.0)
    assert body["sequence_length"] == len(SEQUENCE)
    assert set(body["features"]) == set(FEATURE_COLUMNS)
    assert body["warnings"] == []


def test_predict_accepts_a_pasted_fasta_record(client: TestClient) -> None:
    """What a user will actually paste, straight off a UniProt page."""
    pasted = f">sp|P00393|NDH_ECOLI NADH dehydrogenase\n{SEQUENCE[:10]}\n{SEQUENCE[10:]}"

    response = client.post("/api/predict", json={"sequence": pasted})

    assert response.status_code == 200
    assert response.json()["sequence_length"] == len(SEQUENCE)


def test_non_protein_input_is_a_422_not_a_500(client: TestClient) -> None:
    """The distinction that matters: 422 means the input was wrong and says why, 500
    means the server is broken. Someone pasting junk deserves the first."""
    response = client.post("/api/predict", json={"sequence": "MKXL-123"})

    assert response.status_code == 422
    assert "non-standard" in response.json()["detail"]


def test_pasted_dna_predicts_but_says_it_looks_like_dna(client: TestClient) -> None:
    """A, C, G and T are all amino-acid codes, so a DNA sequence passes every protein
    validation there is. This test exists because an earlier version of the suite
    asserted a 422 here and was simply wrong about the biology."""
    response = client.post("/api/predict", json={"sequence": "ATGCATGCATGCATGCATGCATGC"})

    assert response.status_code == 200
    assert any("nucleotide sequence" in w for w in response.json()["warnings"])


def test_missing_sequence_field_is_rejected_by_the_schema(client: TestClient) -> None:
    """Validation that costs nothing: pydantic rejects it before the endpoint runs."""
    assert client.post("/api/predict", json={}).status_code == 422
    assert client.post("/api/predict", json={"sequence": ""}).status_code == 422


def test_long_sequence_predicts_with_a_warning(client: TestClient) -> None:
    response = client.post("/api/predict", json={"sequence": "MA" * 600})

    assert response.status_code == 200
    assert any("extrapolation" in w for w in response.json()["warnings"])


# --------------------------------------------------------------------------- the rest


def test_model_card_carries_its_caveats(client: TestClient) -> None:
    """The metrics and the reasons not to over-read them travel together, because a
    number like R^2 0.433 invites being quoted without its context."""
    body = client.get("/api/model").json()

    assert body["n_features"] == len(FEATURE_COLUMNS)
    assert body["metrics"]["cv_r2"] == 0.433
    assert len(body["caveats"]) >= 3
    assert any("cell-free" in c for c in body["caveats"])
    assert any("optimistic" in c for c in body["caveats"])


def test_health_reports_what_is_loaded(client: TestClient) -> None:
    body = client.get("/api/health").json()

    assert body["status"] == "ok"
    assert "model_loaded" in body
    assert "examples_available" in body


def test_health_is_ok_even_with_no_model(client_without_model: TestClient) -> None:
    """A health check that fails when one optional component is missing cannot tell
    "the process is dead" from "the model needs training"."""
    response = client_without_model.get("/api/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is False


def test_predict_without_a_model_is_503_with_instructions(
    client_without_model: TestClient,
) -> None:
    response = client_without_model.post("/api/predict", json={"sequence": SEQUENCE})

    assert response.status_code == 503
    assert "--save" in response.json()["detail"]


def test_examples_endpoint_is_shaped_right(client: TestClient) -> None:
    """May be empty without a database; must always be a list, so the UI can render it
    without special-casing."""
    response = client.get("/api/examples")

    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_openapi_schema_is_generated(client: TestClient) -> None:
    """The front end's contract, and the /docs page, both come from this for free."""
    schema = client.get("/openapi.json").json()

    assert "/api/predict" in schema["paths"]
    assert "PredictRequest" in schema["components"]["schemas"]
