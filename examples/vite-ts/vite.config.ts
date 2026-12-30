import { defineConfig } from 'vite';

export default defineConfig({
  // Resolve module-relative worker and WASM URLs from the original package.
  optimizeDeps: { exclude: ['three-rattle'] },
});
