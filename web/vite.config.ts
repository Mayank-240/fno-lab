import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Dev: `npm run dev` serves on 5173 and proxies /api to the Python server on 8610.
export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", port: 5173, proxy: { "/api": "http://127.0.0.1:8610" } },
  build: { outDir: "dist", chunkSizeWarningLimit: 1500 },
});
