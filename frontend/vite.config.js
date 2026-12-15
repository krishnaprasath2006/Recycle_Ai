import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const options = {
  host: "127.0.0.1",
  port: 5175,
  strictPort: true,
  proxy: { "/api": "http://127.0.0.1:8000" },
};
export default defineConfig({
  plugins: [react()],
  worker: { format: "es" },
  server: options,
  preview: options,
});
