/**
 * What the model is, what it scored, and why not to over-read the score.
 *
 * The caveats are given the same visual weight as the metrics on purpose. A figure like
 * R² 0.433 travels well on its own and arrives somewhere else without its context.
 */

import { Card, List, Stack, Table, Text, Title } from "@mantine/core";

import type { ModelCard as ModelCardData } from "../api";

const METRIC_LABELS: Record<string, string> = {
  cv_r2: "R², cross-validated",
  cv_mae: "Mean absolute error, cross-validated",
  cv_r2_sd: "R² spread across folds",
  test_r2: "R², held-out test set",
  test_mae: "Mean absolute error, test set",
};

function formatMetric(key: string, value: number): string {
  return key.includes("mae") ? `${value.toFixed(1)} points` : value.toFixed(3);
}

export function ModelCard({ card }: { card: ModelCardData }) {
  return (
    <Card withBorder padding="lg">
      <Stack gap="sm">
        <div>
          <Title order={4}>The model</Title>
          <Text size="sm" c="dimmed">
            {card.model.replace("_", " ")} · {card.n_features} features ·{" "}
            {card.n_training_rows.toLocaleString()} proteins
          </Text>
        </div>

        <Table withRowBorders={false}>
          <Table.Tbody>
            {Object.entries(card.metrics).map(([key, value]) => (
              <Table.Tr key={key}>
                <Table.Td>
                  <Text size="sm">{METRIC_LABELS[key] ?? key}</Text>
                </Table.Td>
                <Table.Td ta="right" ff="monospace">
                  {formatMetric(key, value)}
                </Table.Td>
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>

        <div>
          <Text size="sm" fw={600}>
            Read these numbers with the following in mind
          </Text>
          <List size="sm" spacing="xs" mt="xs" c="dimmed">
            {card.caveats.map((caveat) => (
              <List.Item key={caveat}>{caveat}</List.Item>
            ))}
          </List>
        </div>

        <Text size="xs" c="dimmed">
          scikit-learn {card.sklearn_version} · trained{" "}
          {new Date(card.trained_at).toLocaleString()}
        </Text>
      </Stack>
    </Card>
  );
}
