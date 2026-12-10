import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import {
  buildClusterDAG,
  decodeWnite,
  encodeWnite,
  evaluateDagCutCPU,
} from '../src/lib/preprocess/index.js';
import type { RawMeshData } from '../src/lib/types.js';
import {
  WebniteAssembly,
  WebniteAssemblyBlueprint,
  WebniteGeometry,
  WebniteSystem,
} from '../src/lib/index.js';

/** Builds a disconnected 3D leaf-cloud mesh (N independent 2-triangle diamond leaf blades). */
function buildLeafCloudMesh(leafCount: number, radius = 1.2): RawMeshData {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const phi = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < leafCount; i++) {
    const t = (i + 0.5) / leafCount;
    const y = 1 - 2 * t;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = phi * i;
    const shell = radius * (0.55 + 0.45 * ((i * 37) % 100) / 100);
    const cx = Math.cos(theta) * r * shell;
    const cy = y * shell;
    const cz = Math.sin(theta) * r * shell;

    // Local tangent basis oriented roughly outward
    const len = Math.hypot(cx, cy, cz) || 1;
    const nx = cx / len;
    const ny = cy / len;
    const nz = cz / len;
    const upx = Math.abs(ny) < 0.9 ? 0 : 1;
    const upy = Math.abs(ny) < 0.9 ? 1 : 0;
    const upz = 0;
    let tx = upy * nz - upz * ny;
    let ty = upz * nx - upx * nz;
    let tz = upx * ny - upy * nx;
    const tLen = Math.hypot(tx, ty, tz) || 1;
    tx /= tLen; ty /= tLen; tz /= tLen;
    const bx = ny * tz - nz * ty;
    const by = nz * tx - nx * tz;
    const bz = nx * ty - ny * tx;

    const w = 0.08;
    const h = 0.14;
    const base = positions.length / 3;
    const pts: [number, number][] = [
      [0, -h * 0.5],
      [w * 0.5, 0],
      [0, h * 0.5],
      [-w * 0.5, 0],
    ];
    const pUvs: [number, number][] = [
      [0.5, 0],
      [1, 0.5],
      [0.5, 1],
      [0, 0.5],
    ];
    for (let k = 0; k < 4; k++) {
      const [lx, ly] = pts[k];
      positions.push(cx + tx * lx + bx * ly, cy + ty * lx + by * ly, cz + tz * lx + bz * ly);
      normals.push(nx, ny, nz);
      uvs.push(pUvs[k][0], pUvs[k][1]);
    }
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint32Array(indices),
  };
}

function measureLevelArea(
  positions: Float32Array,
  clusterIndices: Uint32Array,
  clusters: Array<{ indexOffset: number; triangleCount: number }>
): number {
  let area = 0;
  for (const c of clusters) {
    for (let t = 0; t < c.triangleCount; t++) {
      const ia = clusterIndices[c.indexOffset + t * 3];
      const ib = clusterIndices[c.indexOffset + t * 3 + 1];
      const ic = clusterIndices[c.indexOffset + t * 3 + 2];
      const e1x = positions[ib * 3] - positions[ia * 3];
      const e1y = positions[ib * 3 + 1] - positions[ia * 3 + 1];
      const e1z = positions[ib * 3 + 2] - positions[ia * 3 + 2];
      const e2x = positions[ic * 3] - positions[ia * 3];
      const e2y = positions[ic * 3 + 1] - positions[ia * 3 + 1];
      const e2z = positions[ic * 3 + 2] - positions[ia * 3 + 2];
      area += 0.5 * Math.hypot(
        e1y * e2z - e1z * e2y,
        e1z * e2x - e1x * e2z,
        e1x * e2y - e1y * e2x
      );
    }
  }
  return area;
}

describe('Webnite Foliage Simplification & Hierarchical Assemblies', () => {
  it('builds area-preserving foliage Cluster DAGs that simplify disconnected leaves without thinning', async () => {
    const raw = buildLeafCloudMesh(320, 1.4);
    const dag = await buildClusterDAG(raw, {
      simplifyMode: 'foliage',
      foliageKeepRatio: 0.5,
      foliageMaxScalePerLevel: 1.48,
      boundsInflation: 0.25,
      disableBackfaceCulling: true,
    });

    expect(dag.levelCount).toBeGreaterThanOrEqual(2);
    expect(dag.lod0TriangleCount).toBe(640);

    // Coarsest level must have significantly fewer triangles than LOD 0
    const lod0Clusters = dag.clusters.filter((c) => c.lodLevel === 0);
    const topLevel = dag.levelCount - 1;
    const topClusters = dag.clusters.filter((c) => c.lodLevel === topLevel);
    const topTris = topClusters.reduce((s, c) => s + c.triangleCount, 0);
    expect(topTris).toBeLessThan(dag.lod0TriangleCount * 0.75);

    // Area-preserving invariant: coarsest level retains >= 80% of LOD 0 leaf area!
    const lod0Area = measureLevelArea(dag.positions, dag.clusterIndices, lod0Clusters);
    const topArea = measureLevelArea(dag.positions, dag.clusterIndices, topClusters);
    expect(topArea / lod0Area).toBeGreaterThan(0.8);
    expect(topArea / lod0Area).toBeLessThan(1.35);

    // Backface culling disabled & bounds inflated
    for (const c of dag.clusters) {
      expect(c.cone.cutoff).toBe(2.0);
      expect(c.parentError).toBeGreaterThan(c.selfError);
      expect(c.bounds.radius).toBeGreaterThan(0.25);
    }

    // Exact DAG cut selects non-empty valid clusters at macro, mid, and aerial distances
    for (const dist of [2.5, 25, 220]) {
      const cut = evaluateDagCutCPU(dag, [0, 0, dist], 800, 1.0);
      expect(cut.length).toBeGreaterThan(0);
    }

    // Binary .wnite v1 round-trip remains 100% backward-compatible
    const decoded = decodeWnite(encodeWnite(dag));
    expect(decoded.vertexCount).toBe(dag.vertexCount);
    expect(decoded.clusters.length).toBe(dag.clusters.length);
    expect(decoded.lod0TriangleCount).toBe(dag.lod0TriangleCount);
  });

  it('composes hierarchical WebniteAssemblies into shared batches with pruning and pose lean', async () => {
    const trunkDag = await buildClusterDAG(buildLeafCloudMesh(60, 0.5), { simplifyMode: 'foliage' });
    const boughDag = await buildClusterDAG(buildLeafCloudMesh(90, 0.7), { simplifyMode: 'foliage' });
    const trunkGeo = new WebniteGeometry(trunkDag);
    const boughGeo = new WebniteGeometry(boughDag);

    const placements = Array.from({ length: 12 }, (_, i) => {
      const m = new THREE.Matrix4().makeTranslation(Math.cos(i), 2 + (i % 3) * 0.5, Math.sin(i));
      return {
        partIndex: 0,
        matrix: new Float32Array(m.elements),
        keepPriority: i / 11,
        partParam: 0.5,
      };
    });

    const bpA = new WebniteAssemblyBlueprint({
      id: 'oak_v1',
      basePart: { batchKey: 'tree:oak:trunk_v1', geometry: trunkGeo, materialOptions: {}, capacity: 16 },
      parts: [{ batchKey: 'tree:oak:bough_0', geometry: boughGeo, materialOptions: {}, capacity: 64 }],
      placements,
    });
    const bpB = new WebniteAssemblyBlueprint({
      id: 'oak_v2',
      basePart: { batchKey: 'tree:oak:trunk_v2', geometry: trunkGeo, materialOptions: {}, capacity: 16 },
      parts: [{ batchKey: 'tree:oak:bough_0', geometry: boughGeo, materialOptions: {}, capacity: 64 }],
      placements,
    });

    expect(bpA.lod0TriangleCount).toBe(trunkGeo.lod0TriangleCount + 12 * boughGeo.lod0TriangleCount);

    const scene = new THREE.Scene();
    const system = new WebniteSystem(scene);
    system.registerAssemblyBlueprint(bpA);
    system.registerAssemblyBlueprint(bpB);

    const fullTree = new WebniteAssembly(bpA, {
      color: '#5a8f45',
      customParam: 1.25,
      pruningDensity: 1.0,
      leanX: 0.04,
    });
    fullTree.position.set(10, 0, -5);

    const sparseTree = new WebniteAssembly(bpB, {
      color: '#7da052',
      pruningDensity: 0.5,
      pruningSeed: 42,
    });
    sparseTree.position.set(-8, 0, 12);

    system.addAssemblies([fullTree, sparseTree]);
    expect(fullTree.getActivePartCount()).toBe(12);
    expect(sparseTree.getActivePartCount()).toBeGreaterThan(2);
    expect(sparseTree.getActivePartCount()).toBeLessThan(12);

    system.removeAssembly(fullTree);
    system.removeAssembly(sparseTree);
    system.dispose();
  });

  it('multiplies optional per-placement color tint with assembly color during syncChildren', async () => {
    const partDag = await buildClusterDAG(buildLeafCloudMesh(30, 0.5), { simplifyMode: 'foliage' });
    const partGeo = new WebniteGeometry(partDag);
    const idMat = new Float32Array(new THREE.Matrix4().elements);

    const bp = new WebniteAssemblyBlueprint({
      id: 'tinted_parts',
      parts: [{ batchKey: 'part:tinted', geometry: partGeo, materialOptions: { useInstanceColor: true } }],
      placements: [
        { partIndex: 0, matrix: idMat, color: [0.5, 0.25, 1.0] },
        { partIndex: 0, matrix: idMat },
      ],
    });

    const asm = new WebniteAssembly(bp, { color: new THREE.Color().setRGB(0.8, 0.8, 0.5) });
    expect(asm._childMeshes).toHaveLength(2);
    expect(asm._childMeshes[0].color.r).toBeCloseTo(0.4, 5);
    expect(asm._childMeshes[0].color.g).toBeCloseTo(0.2, 5);
    expect(asm._childMeshes[0].color.b).toBeCloseTo(0.5, 5);
    expect(asm._childMeshes[1].color.r).toBeCloseTo(0.8, 5);
    expect(asm._childMeshes[1].color.g).toBeCloseTo(0.8, 5);
    expect(asm._childMeshes[1].color.b).toBeCloseTo(0.5, 5);
  });
});
