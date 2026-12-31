/**
 * Typed client for the FastAPI backend.
 *
 * The types below mirror the pydantic models in `src/protein_ml_pipeline/api.py`. They
 * are written by hand rather than generated: there are four endpoints, and a generator
 * (openapi-typescript) would be another tool in the chain for very little. The moment
 * this grows, generating them from /openapi.json is the right move — the schema is
 * already published.
 *
 * Every path is relative, so the browser talks only to the Vite dev server, which
 * proxies /api to the backend. No CORS, no base URL to configure per environment.
 */

export interface PredictResponse {
  sequence_length: number;
  predicted_solubility_pct: number;
  /** The 30 ProtParam features the prediction was made from. */
  features: Record<string, number>;
  /** Non-fatal observations: extrapolation, out-of-range output, likely-DNA input. */
  warnings: string[];
}

export interface ModelCard {
  model: string;
  target: string;
  n_features: number;
  n_training_rows: number;
  metrics: Record<string, number>;
  sklearn_version: string;
  trained_at: string;
  caveats: string[];
}

export interface ExampleProtein {
  accession: string;
  gene_name: string | null;
  measured_solubility_pct: number;
  sequence_length: number;
  sequence: string;
}

/**
 * Raised for any non-2xx response, carrying the message the API chose to send.
 *
 * The API returns 422 with a human-readable `detail` for bad input and 503 with the
 * command to run when no model is loaded. Surfacing that text is the whole point: a
 * generic "request failed" would throw away the useful part.
 */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });

  if (!response.ok) {
    // FastAPI puts the message in `detail`, which is a string for our own
    // HTTPExceptions and an array of field errors when pydantic rejects the body.
    let detail = `Request failed with status ${response.status}`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (Array.isArray(body.detail) && body.detail.length > 0) {
        detail = body.detail.map((e: { msg: string }) => e.msg).join("; ");
      }
    } catch {
      // A non-JSON error body (a proxy failure, say) leaves the default message.
    }
    throw new ApiError(detail, response.status);
  }

  return response.json() as Promise<T>;
}

export const predict = (sequence: string) =>
  request<PredictResponse>("/api/predict", {
    method: "POST",
    body: JSON.stringify({ sequence }),
  });

export const fetchModelCard = () => request<ModelCard>("/api/model");

export const fetchExamples = () => request<ExampleProtein[]>("/api/examples");
