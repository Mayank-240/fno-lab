import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Dev: `npm run dev` serves on 5173 and proxies /api to the Python server on 8610.
// FNOLAB_API points the proxy at another copy of the server (for example a login-free one on a spare port).
const api = process.env.FNOLAB_API || "http://127.0.0.1:8610";
export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", port: 5173, proxy: { "/api": api } },
  build: { outDir: "dist", chunkSizeWarningLimit: 1500 },
});
