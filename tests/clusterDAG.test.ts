import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import {
  buildCanonicalPositionRemap,
  buildClusterDAGFromGeometry,
  decodeWnite,
  encodeWnite,
  evaluateDagCutCPU,
} from '../src/lib/preprocess/index.js';
import { MAX_CLUSTER_TRIANGLES, ROOT_PARENT_ERROR } from '../src/lib/types.js';

describe('Webnite Cluster DAG Preprocessor', () => {
  it('builds a monotonic, crack-free Cluster DAG on a high-res watertight mesh', async () => {
    // 64x64 sphere = ~8,000 triangles with UV seam along meridian!
    const geom = new THREE.SphereGeometry(2.0, 64, 64);
    const dag = await buildClusterDAGFromGeometry(geom, {
      maxClusterTriangles: MAX_CLUSTER_TRIANGLES,
    });

    // 1. Multi-level DAG built all the way to coarse root
    expect(dag.levelCount).toBeGreaterThanOrEqual(4);
    expect(dag.lod0TriangleCount).toBe(geom.index!.count / 3);
    const rootLevel = dag.levelStats[dag.levelStats.length - 1];
    expect(rootLevel.clusterCount).toBeLessThanOrEqual(4);

    // 2. Monotonic bounds & errors across EVERY cluster
    const groupParentErrors = new Map<number, number>();
    for (const c of dag.clusters) {
      expect(c.triangleCount).toBeGreaterThanOrEqual(1);
      expect(c.triangleCount).toBeLessThanOrEqual(MAX_CLUSTER_TRIANGLES);
      expect(c.parentError).toBeGreaterThan(c.selfError);

      if (c.lodLevel === 0) {
        expect(c.selfError).toBe(0);
      }

      // parentBound strictly encloses selfBound
      const dx = c.parentBound.cx - c.selfBound.cx;
      const dy = c.parentBound.cy - c.selfBound.cy;
      const dz = c.parentBound.cz - c.selfBound.cz;
      const centerDist = Math.sqrt(dx * dx + dy * dy + dz * dz);
      expect(centerDist + c.selfBound.radius).toBeLessThanOrEqual(c.parentBound.radius + 1e-3);

      // All siblings in the same group share identical parentError
      if (c.groupId > 0) {
        const prev = groupParentErrors.get(c.groupId);
        if (prev === undefined) {
          groupParentErrors.set(c.groupId, c.parentError);
        } else {
          expect(c.parentError).toBe(prev);
        }
      }
    }

    // 3. Test DAG cuts across extreme thresholds & mixed-LOD close-up camera positions!
    // At threshold = 0, MUST select all LOD 0 leaf clusters
    const cutLod0 = evaluateDagCutCPU(dag, [0, 0, 5], 800, 0);
    expect(cutLod0.every((c) => c.lodLevel === 0)).toBe(true);
    expect(cutLod0.reduce((s, c) => s + c.triangleCount, 0)).toBe(dag.lod0TriangleCount);

    // At huge threshold, MUST select only root clusters
    const cutRoot = evaluateDagCutCPU(dag, [0, 0, 1000], 800, 1e6);
    expect(cutRoot.every((c) => c.parentError >= ROOT_PARENT_ERROR * 0.5)).toBe(true);
    expect(cutRoot.length).toBe(rootLevel.clusterCount);

    // 4. ULTIMATE CRACK-FREE TEST:
    // Place camera very close to one side of the sphere so the DAG cut mixes multiple LOD levels
    // simultaneously across the SAME mesh! Verify the resulting triangle soup has ZERO open
    // boundary edges (every canonical edge is shared by an even number of triangles -> 100% watertight)!
    const posRemap = buildCanonicalPositionRemap(dag.positions, 1e-4);

    const mixedCamera: [number, number, number] = [0, 0, 2.35];
    let verifiedMixedCut = false;

    for (const threshold of [0.25, 0.5, 1.0, 2.0, 5.0, 12.0, 30.0]) {
      const cut = evaluateDagCutCPU(dag, mixedCamera, 900, threshold);
      expect(cut.length).toBeGreaterThan(0);

      const distinctLevels = new Set(cut.map((c) => c.lodLevel));
      if (distinctLevels.size >= 2) {
        verifiedMixedCut = true;
      }

      // Count canonical undirected edge incidence across the entire mixed-LOD cut
      const edgeCounts = new Map<bigint, number>();
      for (const c of cut) {
        for (let t = 0; t < c.triangleCount; t++) {
          const base = c.indexOffset + t * 3;
          const a = posRemap[dag.clusterIndices[base]];
          const b = posRemap[dag.clusterIndices[base + 1]];
          const d = posRemap[dag.clusterIndices[base + 2]];
          for (const [u, v] of [
            [a, b],
            [b, d],
            [d, a],
          ]) {
            if (u === v) continue;
            const lo = u < v ? u : v;
            const hi = u < v ? v : u;
            const key = (BigInt(lo) << 32n) | BigInt(hi);
            edgeCounts.set(key, (edgeCounts.get(key) ?? 0) + 1);
          }
        }
      }

      // Every single edge on a closed sphere MUST have count === 2 (zero cracks, zero T-junctions!)
      let openEdges = 0;
      for (const count of edgeCounts.values()) {
        if (count !== 2) openEdges++;
      }
      expect(openEdges).toBe(0);
    }

    expect(verifiedMixedCut).toBe(true);
  });

  it('round-trips ClusterDAG losslessly through binary .wnite format', async () => {
    const geom = new THREE.TorusKnotGeometry(1.5, 0.45, 128, 24);
    const dag = await buildClusterDAGFromGeometry(geom);

    const encoded = encodeWnite(dag);
    const decoded = decodeWnite(encoded);

    expect(decoded.vertexCount).toBe(dag.vertexCount);
    expect(decoded.lod0TriangleCount).toBe(dag.lod0TriangleCount);
    expect(decoded.levelCount).toBe(dag.levelCount);
    expect(decoded.clusters.length).toBe(dag.clusters.length);
    expect(decoded.clusterIndices.length).toBe(dag.clusterIndices.length);
    expect(decoded.bounds.radius).toBeCloseTo(dag.bounds.radius, 5);

    for (let i = 0; i < dag.clusters.length; i++) {
      expect(decoded.clusters[i].selfError).toBe(Math.fround(dag.clusters[i].selfError));
      expect(decoded.clusters[i].parentError).toBe(Math.fround(dag.clusters[i].parentError));
      expect(decoded.clusters[i].triangleCount).toBe(dag.clusters[i].triangleCount);
      expect(decoded.clusters[i].indexOffset).toBe(dag.clusters[i].indexOffset);
      expect(decoded.clusters[i].cone.cutoff).toBe(Math.fround(dag.clusters[i].cone.cutoff));
    }
  });
});
