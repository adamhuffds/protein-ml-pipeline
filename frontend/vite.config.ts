import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Docs: https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // Everything under /api is forwarded to the FastAPI server. The browser therefore
    // only ever talks to one origin (localhost:5173), so cross-origin rules never apply
    // in development and the fetch calls below need no absolute URL.
    //
    // The API's CORS middleware stays for the case where the built UI is served from a
    // different origin than the API, which is what happens in a container setup.
    // Docs: https://vite.dev/config/server-options.html#server-proxy
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});
