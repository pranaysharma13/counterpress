import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // In development, the browser calls /api/... on the Vite server (port 5173),
    // and Vite forwards those requests to FastAPI (port 8000).
    // We use 127.0.0.1 instead of "localhost": Node may resolve "localhost" to
    // the IPv6 address ::1, while uvicorn listens on IPv4 127.0.0.1 by default.
    proxy: {
      '/api': 'http://127.0.0.1:8000',
    },
  },
  // Security: never add `define` entries or change `envPrefix` here.
  // Both can copy values into the browser bundle, where anyone can read them.
})
