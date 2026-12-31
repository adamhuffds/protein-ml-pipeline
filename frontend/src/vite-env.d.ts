/// <reference types="vite/client" />
// Gives TypeScript the declarations for Vite's asset imports, including the
// side-effect CSS imports in main.tsx. Without it, `import "@mantine/core/styles.css"`
// is a type error even though it works at runtime.
