# Webnite — Virtualized Micro-Polygon Cluster-DAG Geometry for Three.js WebGPU

**Webnite** is a Three.js WebGPU (`three/webgpu` + `three/tsl`) extension library that brings **Unreal Engine Nanite-style virtualized geometry** to the browser without traditional discrete whole-object LODs.

Instead of switching monolithic LOD meshes, Webnite preprocesses high-polygon meshes into a **crack-free Cluster DAG (Directed Acyclic Graph of ≤128-triangle meshlets)** and uses a **3-pass WebGPU Compute Pipeline** + **TSL Vertex Pulling** + **GPU Indirect Drawing** to dynamically reconfigure scene complexity around an exact runtime triangle budget (or adaptive FPS target) with zero CPU-GPU pipeline stalls.

---

## WebGPU Demo Showcase

![Valley of Webnite — 10.49M Virtualized Triangles at 60 FPS](docs/images/01-sanctuary-pbr.png)
***Valley of Webnite** rendering **10.49M virtualized triangles** in **239.3k active triangles** across **4 GPU indirect draw calls** at **60 FPS** in Chrome WebGPU.*

| Hero Megascan Close-Up (PBR) | Real-Time Meshlet Clusters | Continuous LOD Heatmap |
| :---: | :---: | :---: |
| ![Hero Bust Close-Up](docs/images/02-closeup-pbr.png) | ![Nanite Meshlet Clusters](docs/images/03-sanctuary-clusters.png) | ![Cluster LOD Heatmap](docs/images/04-sanctuary-lod-heatmap.png) |
| *Crack-free high-detail hero priority (`3.0×` importance)* | *Color-coded ≤128-triangle GPU-culled clusters* | *Per-cluster continuous LOD cut across distance* |

---

## Key Capabilities

- **Crack-Free Cluster DAG Preprocessor (`webnite/preprocess`)**:
  - Partitions high-poly geometry into tight spatial/topological clusters (≤128 triangles) via `meshoptimizer` WASM.
  - Builds a multi-level bottom-up DAG by grouping 8 adjacent clusters along heavy shared canonical edges, snapping UV-seam duplicates to canonical coordinates, locking inter-group boundary vertices, simplifying with balanced attribute-preserving QEM (normals + UVs), and enforcing **strictly monotonic cumulative errors and nested bounding spheres**.
  - Packs geometry and cluster metadata into a compact, 4-byte-aligned binary `.wnite` format.
  - Includes a displacement-map micro-tessellation utility for baking scanned displacement relief directly into micro-polygon geometry.
- **Zero-Lag GPU Complexity Budget Solver (`WebniteComputePipeline`)**:
  - **Pass 1 (Cull & Histogram)**: Evaluates every `(instance, cluster)` pair in WebGPU compute — 6-plane frustum culling, conservative normal-cone backface cluster culling, and screen-space projected pixel error weighted by per-object `importance` — into a 128-bin logarithmic difference-array histogram.
  - **Pass 2 (Exact Prefix-Sum Solver)**: Solves the exact tightest pixel-error bin whose total rendered triangle count fits within `triangleBudget` on the GPU in the same frame (zero frame lag, zero CPU readback stalls).
  - **Pass 3 (Crack-Free DAG Cut & Indirect Compaction)**: Selects clusters matching the solved integer cut bin and atomically compacts visible `(clusterId, instanceId)` pairs directly into an `IndirectStorageBufferAttribute`.
  - Every compute and vertex stage uses ≤6 storage buffers (comfortably within WebGPU's 8-storage-buffer-per-stage default limit).
- **TSL Vertex-Pulling PBR Material (`WebniteMaterial`)**:
  - Renders all instances of an asset in **1 GPU `drawIndirect` call** using Three.js `MeshStandardNodeMaterial` with full PBR textures (Diffuse, OpenGL/DirectX tangent-space Normal map via pulled TBN with automatic `normalMap.flipY` handling, ARM/Roughness/AO, HDRI IBL).
  - Real-time Nanite inspection modes: **PBR Megascan**, **Clusters**, **LOD Heatmap**, **Micro-Triangles Wireframe**, **World Normals**, and **Cluster Overlay**.
- **Dynamic Runtime Budget Modes (`WebniteBudgetController`)**:
  - `triangle-budget`: Exact global triangle budget solved every frame on GPU.
  - `adaptive-fps`: Smoothly scales the triangle budget to hold a target frame rate (30–120 FPS).
  - `fixed-error`: Classic pixel-error threshold mode.
  - Per-object `mesh.importance` priority weights dynamically reallocate budget between hero assets and background geometry.

---

## Verified Benchmark Results (Chrome WebGPU / Metal, 1280×720)

Tested on the included **Valley of Webnite** showcase built from four CC0 Poly Haven photogrammetry megascans (`namaqualand_cliff_02`, `namaqualand_boulder_02`, `boulder_01`, `marble_bust_01`) with 2K PBR textures and HDRI lighting:

| Test Case | Virtualized Tris | Target Budget | Rendered Tris | Resolved Error | Active Clusters | Draw Calls | Avg FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sanctuary — Tight 60k Budget | 10.49M | 60,000 | 59,707 | 65.85 px | 571 | 4 indirect | 60.0 |
| Sanctuary — Balanced 200k Budget | 10.49M | 200,000 | 194,110 | 17.13 px | 1,818 | 4 indirect | 60.0 |
| Sanctuary — High 500k Budget | 10.49M | 500,000 | 494,711 | 5.83 px | 4,671 | 4 indirect | 60.0 |
| Hero Close-Up — 250k Budget | 10.49M | 250,000 | 244,927 | 11.96 px | 2,304 | 4 indirect | 60.2 |
| Cliff Micro-Detail — 250k Budget | 10.49M | 250,000 | 242,577 | 5.33 px | 2,292 | 4 indirect | 60.0 |
| Canyon Overview — 180k Budget | 10.49M | 180,000 | 168,391 | 15.66 px | 1,588 | 4 indirect | 60.0 |
| **Canyon Stress (~24M tris)** | **23.91M** | **250,000** | **238,445** | **13.08 px** | **2,253** | **4 indirect** | **59.9** |

---

## Quick Start

```bash
# Install dependencies
npm install

# Run the interactive WebGPU demo & test harness (pre-baked megascans included in public/assets/)
npm run dev
```

Open `http://localhost:5173` in a WebGPU-enabled browser (Chrome, Edge, Safari Technology Preview).

### Re-downloading & Baking Assets (Optional)

```bash
npx tsx scripts/download-assets.ts
npm run bake
```

### Testing & Verification

```bash
# Run unit tests (crack-free mixed-LOD watertightness, monotonic bounds, .wnite round-trip, exact budget solver)
npm test

# Build standalone library (dist/lib/webnite.js + webnite-preprocess.js) & demo app
npm run build:lib
npm run build

# Run automated Chrome WebGPU verification & benchmark capture (while dev/preview server is running)
WEBNITE_URL=http://localhost:5173 npm run verify:browser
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

// 3. Spawn instances sharing 1 GPU indirect draw call with custom priority weights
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

## Project Structure

- `src/lib/` — Reusable Three.js WebGPU extension library (`webnite` and `webnite/preprocess`)
  - `preprocess/` — Meshletization, heavy-edge cluster grouping, boundary-locked QEM simplification, DAG builder, displacement micro-tessellation
  - `format/` — Binary `.wnite` encoder/decoder
  - `runtime/` — `WebniteGeometry`, `WebniteMaterial`, `WebniteMesh`, `WebniteComputePipeline`, `WebniteBudgetController`, `WebniteSystem`
- `src/demo/` — Interactive megascan showcase, telemetry HUD, and automated benchmark runner
- `scripts/` — Asset downloader (`download-assets.ts`), offline DAG baker (`bake-assets.ts`), and Playwright Chrome WebGPU verifier (`verify-browser.ts`)
- `tests/` — Vitest unit tests verifying crack-free mixed-LOD watertightness, binary serialization, and exact budget solving

---

## WebGPU Ecosystem

Part of a suite of modular Three.js WebGPU (`three/webgpu` + `three/tsl`) libraries designed to compose together for high-fidelity browser worlds and city simulators:

| Library | Role |
| :--- | :--- |
| **[`webnite`](https://github.com/davidlandreman/webnite)** *(this repo)* | Nanite-style virtualized micro-polygon Cluster-DAG geometry, GPU frustum/backface culling & exact runtime triangle-budget solver |
| **[`weblumen`](https://github.com/davidlandreman/weblumen)** | Lumen-style real-time 3D Radiance Cascades Global Illumination, hybrid reflections & tiled many-light direct lighting |
| **[`websubstrate`](https://github.com/davidlandreman/websubstrate)** | Substrate-style composable PBR material layering, 3D snow accumulation & drift deformation, rain puddles & procedural road wear |
| **[`web-architect`](https://github.com/davidlandreman/web-architect)** | Deterministic procedural micro-polygon architecture compiler, 194-piece architectural catalog & stitched city street corridors |

---

## Asset Attribution

All photogrammetry models, 2K PBR textures, ground textures, and sky HDRI are sourced from [Poly Haven](https://polyhaven.com/) under the **CC0 Public Domain** license (`namaqualand_cliff_02`, `namaqualand_boulder_02`, `boulder_01`, `marble_bust_01`, `rocky_terrain_02`, `kloofendal_48d_partly_cloudy_puresky`).
