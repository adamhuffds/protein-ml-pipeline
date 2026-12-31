/**
 * Entry point: mount React and wrap the app in Mantine's provider.
 *
 * The two CSS imports are not optional. Mantine ships plain CSS files rather than
 * generating styles at runtime, so without them every component renders unstyled and
 * looks broken in a way that suggests the library is broken.
 *
 * Docs: https://mantine.dev/getting-started/
 */

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { MantineProvider, createTheme } from "@mantine/core";

import "@mantine/core/styles.css";
import "@mantine/charts/styles.css";

import { App } from "./App";

// One place for the visual decisions, so no component reaches for a hard-coded colour.
const theme = createTheme({
  primaryColor: "teal",
  defaultRadius: "md",
  fontFamilyMonospace:
    "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
});

const container = document.getElementById("root");
if (!container) {
  throw new Error("#root is missing from index.html");
}

createRoot(container).render(
  <StrictMode>
    {/* defaultColorScheme="auto" follows the operating system's light/dark setting. */}
    <MantineProvider theme={theme} defaultColorScheme="auto">
      <App />
    </MantineProvider>
  </StrictMode>,
);
