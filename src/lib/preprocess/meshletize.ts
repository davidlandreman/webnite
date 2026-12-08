import { MeshoptClusterizer } from 'meshoptimizer';
import { MAX_CLUSTER_TRIANGLES, MAX_CLUSTER_VERTICES } from '../types.js';
import type { BoundingSphere, NormalCone } from '../types.js';
import { computeClusterNormalCone, computePointsBoundingSphere } from './bounds.js';

export interface BuiltCluster {
  /** Global vertex indices for triangles in this cluster (length = triangleCount * 3). */
  indices: Uint32Array;
  triangleCount: number;
  bounds: BoundingSphere;
  cone: NormalCone;
}

/**
 * Partition an indexed triangle mesh (or sub-mesh) into tight spatial/topological clusters
 * (meshlets) using meshoptimizer's WASM clusterizer.
 */
export async function meshletize(
  indices: Uint32Array,
  positions: Float32Array,
  maxTriangles = MAX_CLUSTER_TRIANGLES,
  maxVertices = MAX_CLUSTER_VERTICES
): Promise<BuiltCluster[]> {
  await MeshoptClusterizer.ready;

  const totalTris = Math.floor(indices.length / 3);
  if (totalTris === 0) return [];

  // Fast path for tiny sub-meshes that already fit in a single cluster
  if (totalTris <= maxTriangles) {
    const cleanIndices = new Uint32Array(indices.subarray(0, totalTris * 3));
    return [
      {
        indices: cleanIndices,
        triangleCount: totalTris,
        bounds: computePointsBoundingSphere(positions, cleanIndices),
        cone: computeClusterNormalCone(positions, cleanIndices),
      },
    ];
  }

  // Clamp maxVertices to 255 (meshopt Uint8 local index limit)
  const safeMaxVerts = Math.min(255, Math.max(64, maxVertices));
  const minTris = Math.max(16, Math.floor(maxTriangles * 0.5));

  const buffers = MeshoptClusterizer.buildMeshletsFlex(
    indices,
    positions,
    3,
    safeMaxVerts,
    minTris,
    maxTriangles,
    0.25, // cone_weight: favors coherent normal cones for better backface culling
    2.0 // split_factor: splits sprawling clusters into spatially tighter ones
  );

  const clusters: BuiltCluster[] = new Array(buffers.meshletCount);

  for (let m = 0; m < buffers.meshletCount; m++) {
    const meshlet = MeshoptClusterizer.extractMeshlet(buffers, m);
    const localTris = meshlet.triangles;
    const localVerts = meshlet.vertices;
    const triCount = Math.floor(localTris.length / 3);
    const globalIndices = new Uint32Array(triCount * 3);

    for (let i = 0; i < triCount * 3; i++) {
      globalIndices[i] = localVerts[localTris[i]];
    }

    clusters[m] = {
      indices: globalIndices,
      triangleCount: triCount,
      bounds: computePointsBoundingSphere(positions, localVerts),
      cone: computeClusterNormalCone(positions, globalIndices),
    };
  }

  return clusters;
}
