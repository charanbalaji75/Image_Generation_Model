import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Configure build output to overwrite the vanilla 'frontend' folder
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/upload': 'http://localhost:8000',
      '/capture': 'http://localhost:8000',
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        ws: true,
      },
      '/static': 'http://localhost:8000',
    }
  },
  build: {
    outDir: '../frontend',
    emptyOutDir: true
  }
})
