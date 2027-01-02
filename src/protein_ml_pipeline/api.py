"""HTTP API for solubility prediction.

A thin layer over `model.predict()`. It owns request validation, error translation and
the startup wiring; it holds no modelling logic of its own, so the same prediction can be
had from the CLI, a test or a notebook without going through HTTP.

**The prediction path needs neither the database nor torch.** A sequence becomes features
becomes a number, all in process. The database is used only for the example proteins, and
its absence degrades that one endpoint instead of breaking the service. That is a
deliberate split: a demo should not fail because Postgres did not come up.

Run it with:

    uv run fastapi dev src/protein_ml_pipeline/api.py

Then open http://127.0.0.1:8000/docs for the generated, interactive documentation.

Docs: https://fastapi.tiangolo.com/
      https://fastapi.tiangolo.com/advanced/lifespan/
      https://fastapi.tiangolo.com/tutorial/cors/
"""

import logging
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import get_settings
from .db import connect
from .model import SavedModel, load_model, predict

logger = logging.getLogger(__name__)

# Where the React dev server runs. Browsers block cross-origin requests unless the server
# says otherwise, and a Vite front end on :5173 calling an API on :8000 is cross-origin
# even though both are localhost. Without this the UI fails with an opaque network error
# and nothing appears in the API's log at all, which is a memorable afternoon.
#
# Listed explicitly rather than ["*"]: the wildcard cannot be combined with
# allow_credentials=True, and naming the origins is the habit that scales to deployment.
# Docs: https://fastapi.tiangolo.com/tutorial/cors/
DEV_ORIGINS = [
    "http://localhost:5173",  # Vite's default
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

# How many example proteins to offer, spread across the measured range.
N_EXAMPLES = 6


# --------------------------------------------------------------------------- schemas


class PredictRequest(BaseModel):
    """One sequence to score.

    A pydantic model rather than a loose dict: FastAPI validates the body against it,
    returns a precise 422 when it does not fit, and generates the OpenAPI schema and the
    interactive docs from it. The front end gets a contract for free.
    """

    sequence: str = Field(
        ...,
        min_length=1,
        description="Amino-acid sequence. FASTA headers, line breaks and lower case are accepted.",
        examples=["MTTPLKKIVIVGGGAGGLE"],
    )


class PredictResponse(BaseModel):
    sequence_length: int
    predicted_solubility_pct: float
    # The features are returned so the UI can show what the prediction was made from.
    # A number with no inputs is not inspectable, and this model is simple enough that
    # its inputs are genuinely informative.
    features: dict[str, float]
    warnings: list[str]


class ExampleProtein(BaseModel):
    """A real protein with a measured value, for the UI to offer as a starting point."""

    accession: str
    gene_name: str | None
    measured_solubility_pct: float
    sequence_length: int
    sequence: str


# --------------------------------------------------------------------------- startup


def _load_examples() -> list[ExampleProtein]:
    """Fetch a spread of measured proteins, or an empty list if the database is absent.

    Deliberately forgiving: the examples are a convenience, and a demo that cannot start
    because Postgres is down is worse than one that starts without its example list.
    Prediction does not touch this.
    """
    try:
        with connect() as conn:
            rows = conn.execute(
                "SELECT accession, gene_name, solubility_pct, sequence "
                "  FROM esol_with_sequence "
                " WHERE length(sequence) <= 1024 "
                " ORDER BY solubility_pct, accession"
            ).fetchall()
    except Exception as exc:  # psycopg raises several unrelated types here
        logger.warning("examples unavailable (no database?): %s", exc)
        return []

    if not rows:
        return []

    # Evenly spaced through the sorted range, so the list spans insoluble to soluble
    # rather than showing six near-identical proteins.
    step = max(len(rows) // N_EXAMPLES, 1)
    chosen = rows[:: step][:N_EXAMPLES]
    return [
        ExampleProtein(
            accession=accession,
            gene_name=gene_name,
            measured_solubility_pct=solubility,
            sequence_length=len(sequence),
            sequence=sequence,
        )
        for accession, gene_name, solubility, sequence in chosen
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once, before the first request.

    Loading takes about 140 ms and the artefact is over 100 MB in memory; doing it per
    request would be absurd. State goes on `app.state` so tests can replace it.

    **Modern vs legacy:** `@app.on_event("startup")` is deprecated. `lifespan` replaced
    it because startup and shutdown belong together — the code after `yield` runs on
    shutdown, so a resource is acquired and released in one readable place. Newer FastAPI
    also offers lifespan-scoped dependencies as an alternative; this context manager is
    the stable, widely used form.

    A missing artefact is not fatal here: the service starts and `/api/health` reports
    `model_loaded: false`, which is more useful than a container that crash-loops with a
    stack trace.
    """
    try:
        app.state.model = load_model()
        logger.info("loaded model: %s", app.state.model.describe())
    except FileNotFoundError as exc:
        app.state.model = None
        logger.error("no model loaded: %s", exc)

    app.state.examples = _load_examples()
    logger.info("%d example proteins available", len(app.state.examples))

    yield

    # Nothing to release: no pool, no file handles, no GPU. The block stays as the place
    # where cleanup would go if a connection pool were ever added.
    app.state.model = None


app = FastAPI(
    title="Protein solubility prediction",
    description=(
        "Predicts solubility in a chaperone-free cell-free system from sequence alone, "
        "using Biopython ProtParam features and a random forest trained on eSOL "
        "measurements of E. coli K-12 proteins."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=DEV_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def get_model(request: Request) -> SavedModel:
    """Dependency returning the loaded model, or 503 if there is not one.

    Injected with Depends rather than read from a global, so a test can override it and
    the endpoint's requirements are visible in its signature.

    Docs: https://fastapi.tiangolo.com/tutorial/dependencies/
    """
    model: SavedModel | None = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "No trained model is loaded. Run "
                "`uv run python -m protein_ml_pipeline.train --features protparam --save`."
            ),
        )
    return model


ModelDependency = Annotated[SavedModel, Depends(get_model)]


# --------------------------------------------------------------------------- endpoints


@app.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    """Liveness plus what the service can actually do.

    Returns 200 even with no model, reporting `model_loaded: false`. A health check that
    fails when one optional component is missing cannot distinguish "the process is dead"
    from "the model needs training", and those want different responses.
    """
    return {
        "status": "ok",
        "model_loaded": getattr(request.app.state, "model", None) is not None,
        "examples_available": len(getattr(request.app.state, "examples", [])),
    }


@app.get("/api/model")
def model_card(model: ModelDependency) -> dict[str, Any]:
    """What the model is, what it scored and when it was trained.

    The caveats ride along with the metrics on purpose. A number like R² 0.433 invites
    being quoted without context, and the context is that the split was random and the
    assay is cell-free.
    """
    return {
        **model.describe(),
        "caveats": [
            "Trained on E. coli K-12 proteins measured in a chaperone-free cell-free "
            "system (eSOL, Niwa et al. 2009). This is intrinsic solubility, not "
            "expressibility in a living cell.",
            "Scores come from a random train/test split, so near-identical homologues "
            "appear in both halves and the figures are optimistic.",
            "Sequences longer than 1024 residues were excluded from training.",
        ],
    }


@app.post("/api/predict", response_model=PredictResponse)
def predict_solubility(body: PredictRequest, model: ModelDependency) -> dict[str, Any]:
    """Predict solubility for one sequence.

    A sequence that is not a protein raises ValueError in compute_features. Translating
    it to 422 rather than letting it become a 500 is the whole job: 422 says "your input
    was wrong and here is why", 500 says "the server is broken", and a user pasting DNA by
    mistake deserves the first.
    """
    try:
        return predict(model, body.sequence)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/examples", response_model=list[ExampleProtein])
def examples(request: Request) -> list[ExampleProtein]:
    """Real proteins with measured values, spanning insoluble to soluble.

    What makes a demo convincing: a prediction next to the number the assay actually
    produced. Empty if the database was unavailable at startup.
    """
    return getattr(request.app.state, "examples", [])


def main() -> None:
    """Run a development server: `python -m protein_ml_pipeline.api`.

    `uv run fastapi dev src/protein_ml_pipeline/api.py` is the documented route and adds
    auto-reload; this exists so the service can be started the same way as every other
    module in the project.
    """
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    logger.info("model artefact: %s", settings.model_path)
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
