# AGENTS.md — Webnite Engineering Guide

This repository implements **Webnite**, a Nanite-equivalent virtualized micro-polygon Cluster-DAG geometry library for Three.js WebGPU (`three/webgpu` + `three/tsl`), together with an offline preprocessor and a multi-million-triangle photogrammetry demo/verification harness.

---

## Architecture Overview

### 1. Offline Cluster DAG Preprocessor (`src/lib/preprocess/`)
- **`buildClusterDAG.ts`**: Bottom-up DAG builder (`LOD 0` leaf clusters → coarse root cluster(s)).
  - Uses `meshoptimizer` (`MeshoptClusterizer.buildMeshletsFlex`) to partition geometry into clusters of `≤128` triangles (`MAX_CLUSTER_TRIANGLES`).
  - Groups `TARGET_GROUP_SIZE = 8` adjacent clusters (`clusterGraph.ts`) along heavy shared canonical edges. Keeping group size at 8 (rather than 4) maintains a low boundary-to-interior vertex ratio so locked perimeters do not force silhouette-distorting chords at coarse LODs.
  - Locks inter-group boundary vertices by canonical welded position (`buildCanonicalPositionRemap`), snaps UV-seam duplicates to canonical coordinates before calling `MeshoptSimplifier.simplifyWithAttributes` (`simplifyGroup.ts`), and balances attribute weights (`normalWeight = 0.2`, `uvWeight = 0.05`) so UV discontinuities don't inflate geometric error.
  - Enforces **strictly monotonic errors** (`parentError > selfError`) and **strictly enclosing bounding spheres** (`parentBound` encloses every child's `selfBound`). All siblings in a group share identical `(parentBound, parentError)`, and all parents created from that group receive that exact `(selfBound, selfError)`.
- **`wniteFormat.ts`**: 4-byte-aligned compact binary `.wnite` serializer/deserializer (header + vertex pools + flat cluster indices + 96-byte cluster records).

### 2. WebGPU Runtime (`src/lib/runtime/`)
- **`WebniteGeometry.ts`**: Packs vertex attributes into an interleaved `vertexBuffer` (`3 vec4s = 48 bytes/vertex`) and cluster descriptors into an interleaved `clusterFloatBuffer` (`5 vec4s = 80 bytes/cluster`) plus `clusterDrawMetaBuffer` (`uvec4`).
- **`WebniteComputePipeline.ts`**: 3-pass TSL compute pipeline executed synchronously via `renderer.compute([...])`:
  - **Pass 0**: Zeroes the 256-uint combined difference-array histogram (`[0..127]` add, `[128..255]` sub), global stats, and per-batch `IndirectStorageBufferAttribute` `instanceCount`.
  - **Pass 1**: Evaluates frustum culling (6 planes), conservative normal-cone backface culling (`dot(dir, worldAxis) > sin(alpha) + radius/dist`), and importance-weighted projected pixel errors `(eSelf, eParent)`, accumulating `triCount` into logarithmic histogram bins `[0..127]`.
  - **Pass 2**: Single-thread GPU prefix sum over the 128 bins solving the tightest error bin `chosenBin` where `runningTris <= triangleBudget`.
  - **Pass 3**: Performs the exact integer-bin DAG cut (`bStart <= chosenBin && bEnd > chosenBin`) and atomically compacts visible `uvec2(clusterId, instanceIdx)` entries into `visibleClustersBuffer` while incrementing `indirectDrawBuffer[1]`.
- **`WebniteMaterial.ts`**: TSL `MeshStandardNodeMaterial` performing vertex pulling (`vertexIndex`, `instanceIndex`), zero-area degenerate discard for padded cluster triangles (`localTri >= triCount`), pulled TBN normal mapping (automatically deriving the Y sign from `normalMap.flipY` and supporting scalar/`[x,y]`/`Vector2` `normalScale`), ARM/roughness/AO textures, and live visualization modes.
- **`WebniteRendererExtension.ts`**: `WebniteSystem` manages `WebniteMesh` instances, groups them into 1 indirect draw call per asset batch, synchronizes transforms/frustum/budget uniforms, and performs periodic non-blocking GPU telemetry readbacks via `renderer.getArrayBufferAsync`.

---

## Critical Invariants & WebGPU/TSL Constraints

When modifying this codebase, preserve these invariants:

1. **WebGPU Storage Buffer Limit (≤8 per shader stage)**:
   - Never split interleaved GPU storage buffers into separate per-attribute buffers without checking binding counts. Current limits: Pass 1 = 4, Pass 2 = 3, Pass 3 = 6, Vertex Stage = 5.
2. **WGSL Storage Alignment (`vec4`, never `vec3`)**:
   - In WGSL, `array<vec3<f32>>` has 16-byte stride while JS `Float32Array(..., 3)` packs 12 bytes. Always pack 3-component storage buffer data into `vec4`.
3. **TSL `Fn(...)` Return Values**:
   - A TSL `Fn(() => ...)` must return a single TSL node (never a plain JS object). Use regular JS helper functions for code that returns multiple TSL nodes.
4. **Atomic vs Non-Atomic Buffer Access**:
   - Never mix direct assignment/load with atomic ops on the same `storage(...).toAtomic()` node in the same shader pass. Use `atomicLoad` / `atomicStore` / `atomicAdd` consistently on atomic bindings.
5. **Crack-Free Cut Parity**:
   - `errorToBin` in `WebniteBudgetController.ts` and `errorToBinTSL` in `WebniteComputePipeline.ts` must stay mathematically identical. Finite errors map to `[0..127]`; only root clusters (`isRoot`) use `bEnd = 128`.
   - Always verify `tests/clusterDAG.test.ts` (0 open edges on mixed-LOD cuts of a watertight mesh) and `tests/budgetSolver.test.ts` (exact single-triangle parity between Pass 2 and Pass 3) after any preprocessor or solver change.
6. **Normal Map `flipY` Convention**:
   - glTF / Poly Haven textures set `flipY = false` (`+v` down), whereas Three.js `TextureLoader` defaults to `flipY = true` (`+v` up). `WebniteMaterial.ts` automatically adjusts the bitangent Y sign from `options.normalMap.flipY`.

---

## Commands

| Command | Purpose |
| :--- | :--- |
| `npm test` | Run Vitest unit tests (DAG crack-free watertightness, `.wnite` round-trip, exact budget solver) |
| `npm run dev` | Start Vite dev server (`http://localhost:5173`) for the interactive megascan showcase |
| `npm run build:lib` | Build standalone ES library (`dist/lib/webnite.js`, `dist/lib/webnite-preprocess.js`) |
| `npm run build` | Typecheck (`tsc --noEmit`) and build production demo bundle (`dist/`) |
| `npx tsx scripts/download-assets.ts` | Download CC0 Poly Haven photogrammetry scans, textures, and HDRI into `raw-assets/` and `public/assets/` |
| `npm run bake` | Bake `raw-assets/` into binary `.wnite` Cluster DAGs + `public/assets/manifest.json` |
| `WEBNITE_URL=http://localhost:5173 npm run verify:browser` | Launch Chrome with hardware WebGPU, assert 0 console/WGSL errors, capture screenshots, and run the automated budget & FPS benchmark |

---

## Verification Workflow

After any change to preprocessing, shaders, materials, or runtime budgeting:
1. Run `npm test && npm run build:lib && npm run build`.
2. If you touched `src/lib/preprocess/`, re-bake assets with `npm run bake`.
3. Run `npm run verify:browser` against a running dev/preview server and **visually inspect** screenshots in `screenshots/` (PBR, Clusters, LOD Heatmap, Triangles, Normals, and Canyon Stress) — automated metrics alone do not catch shading seams, inverted normals, or silhouette distortion.
