/**
 * One screen: paste a sequence, get a prediction.
 *
 * State is four `useState` calls and no library. The app has one asynchronous action
 * and no shared state between routes, so Redux, Zustand or TanStack Query would be
 * machinery with nothing to manage. That changes the moment there is a second screen or
 * a cache to invalidate.
 */

import { useEffect, useState } from "react";
import {
  Alert,
  Anchor,
  Button,
  Container,
  Grid,
  Group,
  Loader,
  Stack,
  Text,
  Textarea,
  Title,
} from "@mantine/core";

import {
  ApiError,
  fetchExamples,
  fetchModelCard,
  predict,
  type ExampleProtein,
  type ModelCard as ModelCardData,
  type PredictResponse,
} from "./api";
import { ExamplePicker } from "./components/ExamplePicker";
import { ModelCard } from "./components/ModelCard";
import { PredictionResult } from "./components/PredictionResult";

export function App() {
  const [sequence, setSequence] = useState("");
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [measured, setMeasured] = useState<number | undefined>(undefined);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const [card, setCard] = useState<ModelCardData | null>(null);
  const [examples, setExamples] = useState<ExampleProtein[]>([]);

  // Load the model card and the examples once. Both are optional furniture: if the API
  // is down or untrained the page still renders and the error appears on submit, which
  // is a more useful place for it than a blank screen.
  useEffect(() => {
    fetchModelCard()
      .then(setCard)
      .catch(() => setCard(null));
    fetchExamples()
      .then(setExamples)
      .catch(() => setExamples([]));
  }, []);

  async function runPrediction(input: string, measuredValue?: number) {
    setBusy(true);
    setError(null);
    try {
      setResult(await predict(input));
      setMeasured(measuredValue);
    } catch (caught) {
      // The API's own message is the useful one: 422 says what is wrong with the
      // sequence, 503 gives the command that trains a model.
      setError(
        caught instanceof ApiError
          ? caught.message
          : "Could not reach the API. Is it running on port 8000?",
      );
      setResult(null);
    } finally {
      setBusy(false);
    }
  }

  function pickExample(example: ExampleProtein) {
    setSequence(example.sequence);
    void runPrediction(example.sequence, example.measured_solubility_pct);
  }

  return (
    <Container size="lg" py="xl">
      <Stack gap="xl">
        <div>
          <Title order={1}>Protein solubility prediction</Title>
          <Text c="dimmed" mt="xs">
            Predicts how much of a protein stays in solution when synthesised in a
            chaperone-free cell-free system, from its sequence alone. Trained on{" "}
            <Anchor
              href="https://dbarchive.biosciencedbc.jp/en/esol/data-1.html"
              target="_blank"
              rel="noreferrer"
            >
              eSOL
            </Anchor>{" "}
            measurements of <em>E. coli</em> K-12 proteins.
          </Text>
        </div>

        <Grid gap="xl">
          <Grid.Col span={{ base: 12, md: 7 }}>
            <Stack gap="md">
              <Textarea
                label="Amino-acid sequence"
                description="FASTA headers, line breaks and lower case are all fine."
                placeholder="MTTPLKKIVIVGGGAGGLEMATQLGHKLGRKKKAKITLVDRNHSHLWKPLLHEVATGSLD..."
                value={sequence}
                onChange={(event) => setSequence(event.currentTarget.value)}
                autosize
                minRows={6}
                maxRows={14}
                styles={{ input: { fontFamily: "var(--mantine-font-family-monospace)" } }}
              />

              <Group>
                <Button
                  onClick={() => void runPrediction(sequence)}
                  loading={busy}
                  disabled={sequence.trim().length === 0}
                >
                  Predict solubility
                </Button>
                <Button
                  variant="subtle"
                  onClick={() => {
                    setSequence("");
                    setResult(null);
                    setError(null);
                    setMeasured(undefined);
                  }}
                  disabled={busy || sequence.length === 0}
                >
                  Clear
                </Button>
              </Group>

              <ExamplePicker
                examples={examples}
                onPick={pickExample}
                disabled={busy}
              />

              {error && (
                <Alert color="red" title="That did not work" variant="light">
                  {error}
                </Alert>
              )}

              {busy && !result && (
                <Group gap="xs">
                  <Loader size="sm" />
                  <Text size="sm" c="dimmed">
                    Computing features and predicting…
                  </Text>
                </Group>
              )}

              {result && <PredictionResult result={result} measured={measured} />}
            </Stack>
          </Grid.Col>

          <Grid.Col span={{ base: 12, md: 5 }}>
            {card ? (
              <ModelCard card={card} />
            ) : (
              <Alert color="gray" variant="light" title="No model loaded">
                Start the API and train a model:
                <Text ff="monospace" size="xs" mt="xs">
                  uv run python -m protein_ml_pipeline.train --features protparam --save
                </Text>
              </Alert>
            )}
          </Grid.Col>
        </Grid>
      </Stack>
    </Container>
  );
}
