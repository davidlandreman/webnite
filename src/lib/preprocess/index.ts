import type * as THREE from 'three';
import type { BuildDAGOptions, ClusterDAG, RawMeshData } from '../types.js';
import { buildClusterDAG } from './buildClusterDAG.js';

export { buildClusterDAG, evaluateDagCutCPU } from './buildClusterDAG.js';
export { meshletize } from './meshletize.js';
export { partitionClusterGroups } from './clusterGraph.js';
export { simplifyClusterGroup } from './simplifyGroup.js';
export { simplifyFoliageGroup } from './simplifyFoliage.js';
export type { DynamicVertexPool, SimplifyFoliageResult } from './simplifyFoliage.js';
export { subdivideAndDisplaceMesh } from './displaceMesh.js';
export type { DisplacementMapData } from './displaceMesh.js';
export {
  computePointsBoundingSphere,
  computeClusterNormalCone,
  mergeSpheres,
  mergeTwoSpheres,
} from './bounds.js';
export { computeVertexTangents, buildCanonicalPositionRemap } from './tangents.js';
export { encodeWnite, decodeWnite, WNITE_MAGIC, WNITE_VERSION } from '../format/wniteFormat.js';

/**
 * Convenience helper to extract RawMeshData from a Three.js BufferGeometry
 * and build a Nanite-style Cluster DAG directly.
 */
export async function buildClusterDAGFromGeometry(
  geometry: THREE.BufferGeometry,
  options?: BuildDAGOptions
): Promise<ClusterDAG> {
  const posAttr = geometry.getAttribute('position');
  if (!posAttr) {
    throw new Error('BufferGeometry must have a position attribute');
  }

  const vertexCount = posAttr.count;
  const positions = new Float32Array(vertexCount * 3);
  for (let i = 0; i < vertexCount; i++) {
    positions[i * 3] = posAttr.getX(i);
    positions[i * 3 + 1] = posAttr.getY(i);
    positions[i * 3 + 2] = posAttr.getZ(i);
  }

  let normAttr = geometry.getAttribute('normal');
  if (!normAttr) {
    geometry.computeVertexNormals();
    normAttr = geometry.getAttribute('normal');
  }
  const normals = new Float32Array(vertexCount * 3);
  for (let i = 0; i < vertexCount; i++) {
    normals[i * 3] = normAttr.getX(i);
    normals[i * 3 + 1] = normAttr.getY(i);
    normals[i * 3 + 2] = normAttr.getZ(i);
  }

  const uvAttr = geometry.getAttribute('uv');
  const uvs = new Float32Array(vertexCount * 2);
  if (uvAttr) {
    for (let i = 0; i < vertexCount; i++) {
      uvs[i * 2] = uvAttr.getX(i);
      uvs[i * 2 + 1] = uvAttr.getY(i);
    }
  }

  const tanAttr = geometry.getAttribute('tangent');
  let tangents: Float32Array | undefined;
  if (tanAttr && tanAttr.itemSize === 4) {
    tangents = new Float32Array(vertexCount * 4);
    for (let i = 0; i < vertexCount; i++) {
      tangents[i * 4] = tanAttr.getX(i);
      tangents[i * 4 + 1] = tanAttr.getY(i);
      tangents[i * 4 + 2] = tanAttr.getZ(i);
      tangents[i * 4 + 3] = tanAttr.getW(i);
    }
  }

  const indexAttr = geometry.getIndex();
  let indices: Uint32Array;
  if (indexAttr) {
    indices = new Uint32Array(indexAttr.count);
    for (let i = 0; i < indexAttr.count; i++) {
      indices[i] = indexAttr.getX(i);
    }
  } else {
    indices = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) indices[i] = i;
  }

  const raw: RawMeshData = { positions, normals, uvs, tangents, indices };
  return buildClusterDAG(raw, options);
}
