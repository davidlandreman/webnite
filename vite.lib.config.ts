import { defineConfig } from 'vite';
import { resolve } from 'path';

export default defineConfig({
  publicDir: false,
  build: {
    target: 'esnext',
    outDir: 'dist/lib',
    lib: {
      entry: {
        webnite: resolve(__dirname, 'src/lib/index.ts'),
        'webnite-preprocess': resolve(__dirname, 'src/lib/preprocess/index.ts'),
      },
      formats: ['es'],
    },
    rollupOptions: {
      external: ['three', 'three/webgpu', 'three/tsl', 'meshoptimizer'],
    },
  },
});
