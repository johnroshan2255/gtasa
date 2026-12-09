import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'

// PlayCanvas's RELEASE build in dev too (overhill's finding, docs/PERF.md there): the package's
// 'development' export is the debug build — validation round every GPU call, ~1 ms a frame.
// PCDEBUG=1 npm run dev for the debug build and its warnings.
const pc = fileURLToPath(new URL(
  `node_modules/playcanvas/build/${process.env.PCDEBUG === '1' ? 'playcanvas.dbg.mjs' : 'playcanvas.mjs'}`,
  import.meta.url))

export default defineConfig({
  base: './',
  resolve: { alias: { playcanvas: pc } },
  worker: { format: 'es' },
})
