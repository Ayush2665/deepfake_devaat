import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: { port: 5173 },
  build: {
    // The ONNX model and the WASM runtime are fetched at runtime from
    // public/, so they must not be inlined or hashed into the bundle.
    assetsInlineLimit: 0,
  },
});
