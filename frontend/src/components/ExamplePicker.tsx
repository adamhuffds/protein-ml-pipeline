/**
 * Real proteins with measured values, loadable in one click.
 *
 * This is what makes the demo convincing rather than merely functional: a prediction
 * next to the number the assay actually produced, across the whole range from insoluble
 * to soluble. Someone can see where the model is right and where it is not.
 */

import { Badge, Button, Group, Stack, Text } from "@mantine/core";

import type { ExampleProtein } from "../api";

export function ExamplePicker({
  examples,
  onPick,
  disabled,
}: {
  examples: ExampleProtein[];
  onPick: (example: ExampleProtein) => void;
  disabled: boolean;
}) {
  if (examples.length === 0) {
    // Empty whenever the API started without a database. Saying so beats rendering
    // nothing, which looks like a bug.
    return (
      <Text size="sm" c="dimmed">
        Example proteins need the database. Start Postgres and reload to see them.
      </Text>
    );
  }

  return (
    <Stack gap="xs">
      <Text size="sm" c="dimmed">
        Or try a measured protein, from insoluble to soluble:
      </Text>
      <Group gap="xs">
        {examples.map((example) => (
          <Button
            key={example.accession}
            variant="default"
            size="xs"
            disabled={disabled}
            onClick={() => onPick(example)}
          >
            <Group gap={6}>
              <Text size="xs" ff="monospace">
                {example.gene_name ?? example.accession}
              </Text>
              <Badge size="xs" variant="light" color="gray">
                {example.measured_solubility_pct.toFixed(0)}%
              </Badge>
            </Group>
          </Button>
        ))}
      </Group>
    </Stack>
  );
}
