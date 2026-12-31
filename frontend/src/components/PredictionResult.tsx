/**
 * The prediction, the warnings, and the features it was computed from.
 */

import {
  Accordion,
  Alert,
  Badge,
  Card,
  Group,
  Progress,
  Stack,
  Table,
  Text,
  Title,
} from "@mantine/core";

import type { PredictResponse } from "../api";

/** Features worth putting in front of someone, with units and plain-English names. */
const HEADLINE_FEATURES: { key: string; label: string; format: (v: number) => string }[] =
  [
    { key: "length", label: "Length", format: (v) => `${v.toFixed(0)} residues` },
    {
      key: "molecular_weight",
      label: "Molecular weight",
      format: (v) => `${(v / 1000).toFixed(1)} kDa`,
    },
    { key: "isoelectric_point", label: "Isoelectric point", format: (v) => v.toFixed(2) },
    { key: "charge_ph7", label: "Net charge at pH 7", format: (v) => v.toFixed(1) },
    { key: "gravy", label: "Hydropathy (GRAVY)", format: (v) => v.toFixed(3) },
    { key: "aromaticity", label: "Aromaticity", format: (v) => v.toFixed(3) },
    {
      key: "instability_index",
      label: "Instability index",
      format: (v) => v.toFixed(1),
    },
  ];

/**
 * Colour the result by how soluble it is, so the number reads at a glance.
 * The thresholds are presentational only; nothing downstream depends on them.
 */
function bandFor(pct: number): { color: string; label: string } {
  if (pct >= 70) return { color: "teal", label: "likely soluble" };
  if (pct >= 40) return { color: "yellow", label: "intermediate" };
  return { color: "red", label: "likely insoluble" };
}

export function PredictionResult({
  result,
  measured,
}: {
  result: PredictResponse;
  /** The assay value, when the sequence came from the examples list. */
  measured?: number;
}) {
  const pct = result.predicted_solubility_pct;
  const band = bandFor(pct);

  return (
    <Stack gap="md">
      {/* Warnings first: a prediction on a nucleotide sequence must not be read before
          the reason it is meaningless. */}
      {result.warnings.map((warning) => (
        <Alert key={warning} color="orange" title="Check the input" variant="light">
          {warning}
        </Alert>
      ))}

      <Card withBorder padding="lg">
        <Stack gap="sm">
          <Group justify="space-between" align="flex-end">
            <div>
              <Text size="sm" c="dimmed">
                Predicted solubility
              </Text>
              <Title order={1}>{pct.toFixed(1)}%</Title>
            </div>
            <Badge color={band.color} size="lg" variant="light">
              {band.label}
            </Badge>
          </Group>

          {/* Clamped for display only: the regressor can return values outside 0-100,
              and when it does, the warning above says so rather than the bar hiding it. */}
          <Progress
            value={Math.min(Math.max(pct, 0), 100)}
            color={band.color}
            size="xl"
          />

          <Group justify="space-between">
            <Text size="sm" c="dimmed">
              {result.sequence_length} residues
            </Text>
            {measured !== undefined && (
              <Text size="sm">
                Measured:{" "}
                <Text span fw={600}>
                  {measured.toFixed(1)}%
                </Text>{" "}
                <Text span c="dimmed">
                  (off by {Math.abs(pct - measured).toFixed(1)} points)
                </Text>
              </Text>
            )}
          </Group>
        </Stack>
      </Card>

      {/* Collapsed by default: the headline is the number, but a protein scientist will
          want to see what it was computed from, and a model you cannot inspect is a
          model you cannot argue with. */}
      <Accordion variant="contained">
        <Accordion.Item value="features">
          <Accordion.Control>
            What the prediction was computed from
          </Accordion.Control>
          <Accordion.Panel>
            <Table striped withRowBorders={false}>
              <Table.Tbody>
                {HEADLINE_FEATURES.map(({ key, label, format }) => (
                  <Table.Tr key={key}>
                    <Table.Td>{label}</Table.Td>
                    <Table.Td ta="right" ff="monospace">
                      {result.features[key] !== undefined
                        ? format(result.features[key])
                        : "—"}
                    </Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
            <Text size="xs" c="dimmed" mt="sm">
              Plus the fractions of all 20 amino acids, for{" "}
              {Object.keys(result.features).length} features in total.
            </Text>
          </Accordion.Panel>
        </Accordion.Item>
      </Accordion>
    </Stack>
  );
}
