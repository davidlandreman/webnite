# Webnite — Virtualized Micro-Polygon Cluster-DAG Geometry for Three.js WebGPU

**Webnite** is a Three.js WebGPU (`three/webgpu` + `three/tsl`) extension library that brings **Unreal Engine Nanite-style virtualized geometry** to the browser without traditional discrete whole-object LODs.

Instead of switching monolithic LOD meshes, Webnite preprocesses high-polygon meshes into a **crack-free Cluster DAG (Directed Acyclic Graph of ≤128-triangle meshlets)** and uses a **3-pass WebGPU Compute Pipeline** + **TSL Vertex Pulling** + **GPU Indirect Drawing** to dynamically reconfigure scene complexity around an exact runtime triangle budget (or adaptive FPS target) with zero CPU-GPU pipeline stalls.

---

## Key Capabilities

- **Crack-Free Cluster DAG Preprocessor (`webnite/preprocess`)**:
  - Partitions high-poly geometry into tight spatial/topological clusters (≤128 triangles) via `meshoptimizer` WASM.
  - Builds a multi-level bottom-up DAG by grouping adjacent clusters along heavy shared canonical edges, locking inter-group boundary vertices (welded across UV seams), simplifying with attribute-preserving QEM (normals + UVs), and enforcing **strictly monotonic cumulative errors and nested bounding spheres**.
  - Packs geometry and cluster metadata into a compact, 4-byte-aligned binary `.wnite` format.
  - Optional displacement-map micro-tessellation utility for baking scanned displacement relief directly into micro-polygon geometry.
- **Zero-Lag GPU Complexity Budget Solver (`WebniteComputePipeline`)**:
  - **Pass 1 (Cull & Histogram)**: Evaluates every `(instance, cluster)` pair in WebGPU compute — 6-plane frustum culling, conservative normal-cone backface cluster culling, and screen-space projected pixel error weighted by per-object `importance` — into a 128-bin logarithmic difference-array histogram.
  - **Pass 2 (Exact Prefix-Sum Solver)**: Solves the exact tightest pixel-error bin whose total rendered triangle count fits within `triangleBudget` on the GPU in the same frame (zero frame lag, zero CPU readback stalls).
  - **Pass 3 (Crack-Free DAG Cut & Indirect Compaction)**: Selects clusters matching the solved integer cut bin and atomically compacts visible `(clusterId, instanceId)` pairs directly into an `IndirectStorageBufferAttribute`.
- **TSL Vertex-Pulling PBR Material (`WebniteMaterial`)**:
  - Renders all instances of an asset in **1 GPU `drawIndirect` call** using Three.js `MeshStandardNodeMaterial` with full PBR textures (2K Diffuse, OpenGL tangent-space Normal map via pulled TBN, ARM/Roughness/AO, HDRI IBL).
  - Real-time Nanite inspection modes: **PBR Megascan**, **Clusters**, **LOD Heatmap**, **Micro-Triangles Wireframe**, **World Normals**, and **Cluster Overlay**.
- **Dynamic Runtime Budget Modes (`WebniteBudgetController`)**:
  - `triangle-budget`: Exact global triangle budget solved every frame on GPU.
  - `adaptive-fps`: Smoothly scales the triangle budget to hold a target frame rate (30–120 FPS).
  - `fixed-error`: Classic pixel-error threshold mode.
  - Per-object `mesh.importance` priority weights dynamically reallocate budget between hero assets and background geometry.

---

## Verified Benchmark Results (Chrome WebGPU / Metal, 1280×720)

Tested on the included **Valley of Webnite** showcase built from four CC0 Poly Haven photogrammetry megascans (`namaqualand_cliff_02`, `namaqualand_boulder_02`, `boulder_01`, `marble_bust_01`) with 2K PBR textures and HDRI lighting:

| Test Case | Virtualized Tris | Target Budget | Rendered Tris | Active Clusters | Draw Calls | Avg FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sanctuary — Tight 60k Budget | 10.49M | 60,000 | 59,842 | 634 | 4 indirect | 60.0 |
| Sanctuary — Balanced 200k Budget | 10.49M | 200,000 | 189,471 | 2,041 | 4 indirect | 60.1 |
| Sanctuary — High 500k Budget | 10.49M | 500,000 | 497,777 | 5,199 | 4 indirect | 59.9 |
| Hero Close-Up — 250k Budget | 10.49M | 250,000 | 246,924 | 2,591 | 4 indirect | 60.0 |
| Cliff Micro-Detail — 250k Budget | 10.49M | 250,000 | 243,402 | 2,487 | 4 indirect | 60.1 |
| Canyon Overview — 180k Budget | 10.49M | 180,000 | 175,770 | 1,903 | 4 indirect | 59.8 |
| **Canyon Stress (~24M tris)** | **23.91M** | **250,000** | **239,531** | **2,577** | **4 indirect** | **59.9** |

---

## Quick Start

```bash
# Install dependencies
npm install

# (Optional — already baked in public/assets/) Download CC0 Poly Haven scans & bake .wnite Cluster DAGs
npx tsx scripts/download-assets.ts
npm run bake

# Run the interactive WebGPU demo & test harness
npm run dev
```

### Testing & Verification

```bash
# Run unit tests (crack-free mixed-LOD watertightness, monotonic bounds, .wnite round-trip, exact budget solver)
npm test

# Build standalone library (dist/lib/webnite.js + webnite-preprocess.js) & demo app
npm run build:lib
npm run build

# Run automated Chrome WebGPU verification & benchmark capture (while preview server is running)
npx vite preview --host 127.0.0.1 --port 4173
npm run verify:browser
```

---

## Library Usage Example

```ts
import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { WebniteGeometry, WebniteMesh, WebniteSystem } from 'webnite';

const renderer = new WebGPURenderer({ antialias: true });
await renderer.init();

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(52, innerWidth / innerHeight, 0.1, 400);

// 1. Create the Webnite system with an exact runtime triangle budget
const webnite = new WebniteSystem(scene, {
  budget: { mode: 'triangle-budget', triangleBudget: 250_000 },
});

// 2. Load a pre-baked .wnite Cluster DAG (or build one via buildClusterDAGFromGeometry)
const boulderGeo = await WebniteGeometry.load('/assets/meshes/namaqualand_boulder_02.wnite');

// 3. Spawn many instances sharing 1 GPU indirect draw call with custom priority weights
const hero = new WebniteMesh(boulderGeo, { map, normalMap, armMap }, 'boulder');
hero.importance = 3.0; // Receives higher triangle allocation under shared budget
webnite.add(hero);

// 4. Render loop: compute DAG cut + budget on GPU, then render normally
renderer.setAnimationLoop(() => {
  webnite.update(renderer, camera);
  renderer.render(scene, camera);
});
```

---

## Asset Attribution

All photogrammetry models, 2K PBR textures, ground textures, and sky HDRI are sourced from [Poly Haven](https://polyhaven.com/) under the **CC0 Public Domain** license (`namaqualand_cliff_02`, `namaqualand_boulder_02`, `boulder_01`, `marble_bust_01`, `rocky_terrain_02`, `kloofendal_48d_partly_cloudy_puresky`).
