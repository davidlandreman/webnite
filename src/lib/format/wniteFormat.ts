import type { BoundingSphere, ClusterDAG, ClusterDescriptor } from '../types.js';

export const WNITE_MAGIC = 0x54494e57; // 'WNIT' little-endian
export const WNITE_VERSION = 1;

/**
 * Header layout (16 x uint32 / float32 = 64 bytes):
 *  [0]  magic (u32)
 *  [1]  version (u32)
 *  [2]  vertexCount (u32)
 *  [3]  clusterCount (u32)
 *  [4]  indexCount (u32) = totalClusterTriangles * 3
 *  [5]  lod0TriangleCount (u32)
 *  [6]  levelCount (u32)
 *  [7]  flags (u32)
 *  [8]  bounds.cx (f32)
 *  [9]  bounds.cy (f32)
 *  [10] bounds.cz (f32)
 *  [11] bounds.radius (f32)
 *  [12..15] reserved (u32)
 */
const HEADER_BYTES = 64;

/**
 * Per-cluster binary record: 24 x 4 bytes = 96 bytes (6 x vec4):
 *  f32[0..3]:   bounds (cx, cy, cz, radius)
 *  f32[4..7]:   selfBound (cx, cy, cz, radius)
 *  f32[8..11]:  parentBound (cx, cy, cz, radius)
 *  f32[12..15]: cone (ax, ay, az, cutoff)
 *  f32[16..19]: (selfError, parentError, 0, 0)
 *  u32[20..23]: (indexOffset, triangleCount, lodLevel, groupId)
 */
const CLUSTER_RECORD_BYTES = 96;

/** Encode a ClusterDAG into a compact, 4-byte-aligned binary .wnite ArrayBuffer. */
export function encodeWnite(dag: ClusterDAG): ArrayBuffer {
  const vertexCount = dag.vertexCount;
  const clusterCount = dag.clusters.length;
  const indexCount = dag.clusterIndices.length;

  const positionsBytes = vertexCount * 3 * 4;
  const normalsBytes = vertexCount * 3 * 4;
  const uvsBytes = vertexCount * 2 * 4;
  const tangentsBytes = vertexCount * 4 * 4;
  const indicesBytes = indexCount * 4;
  const clustersBytes = clusterCount * CLUSTER_RECORD_BYTES;

  const totalBytes =
    HEADER_BYTES +
    positionsBytes +
    normalsBytes +
    uvsBytes +
    tangentsBytes +
    indicesBytes +
    clustersBytes;

  const buffer = new ArrayBuffer(totalBytes);
  const view = new DataView(buffer);

  // Write header
  view.setUint32(0, WNITE_MAGIC, true);
  view.setUint32(4, WNITE_VERSION, true);
  view.setUint32(8, vertexCount, true);
  view.setUint32(12, clusterCount, true);
  view.setUint32(16, indexCount, true);
  view.setUint32(20, dag.lod0TriangleCount, true);
  view.setUint32(24, dag.levelCount, true);
  view.setUint32(28, 0, true);
  view.setFloat32(32, dag.bounds.cx, true);
  view.setFloat32(36, dag.bounds.cy, true);
  view.setFloat32(40, dag.bounds.cz, true);
  view.setFloat32(44, dag.bounds.radius, true);

  let offset = HEADER_BYTES;

  new Float32Array(buffer, offset, vertexCount * 3).set(dag.positions);
  offset += positionsBytes;

  new Float32Array(buffer, offset, vertexCount * 3).set(dag.normals);
  offset += normalsBytes;

  new Float32Array(buffer, offset, vertexCount * 2).set(dag.uvs);
  offset += uvsBytes;

  new Float32Array(buffer, offset, vertexCount * 4).set(dag.tangents);
  offset += tangentsBytes;

  new Uint32Array(buffer, offset, indexCount).set(dag.clusterIndices);
  offset += indicesBytes;

  for (let i = 0; i < clusterCount; i++) {
    const c = dag.clusters[i];
    const base = offset + i * CLUSTER_RECORD_BYTES;
    view.setFloat32(base + 0, c.bounds.cx, true);
    view.setFloat32(base + 4, c.bounds.cy, true);
    view.setFloat32(base + 8, c.bounds.cz, true);
    view.setFloat32(base + 12, c.bounds.radius, true);

    view.setFloat32(base + 16, c.selfBound.cx, true);
    view.setFloat32(base + 20, c.selfBound.cy, true);
    view.setFloat32(base + 24, c.selfBound.cz, true);
    view.setFloat32(base + 28, c.selfBound.radius, true);

    view.setFloat32(base + 32, c.parentBound.cx, true);
    view.setFloat32(base + 36, c.parentBound.cy, true);
    view.setFloat32(base + 40, c.parentBound.cz, true);
    view.setFloat32(base + 44, c.parentBound.radius, true);

    view.setFloat32(base + 48, c.cone.ax, true);
    view.setFloat32(base + 52, c.cone.ay, true);
    view.setFloat32(base + 56, c.cone.az, true);
    view.setFloat32(base + 60, c.cone.cutoff, true);

    view.setFloat32(base + 64, c.selfError, true);
    view.setFloat32(base + 68, c.parentError, true);
    view.setFloat32(base + 72, 0, true);
    view.setFloat32(base + 76, 0, true);

    view.setUint32(base + 80, c.indexOffset, true);
    view.setUint32(base + 84, c.triangleCount, true);
    view.setUint32(base + 88, c.lodLevel, true);
    view.setUint32(base + 92, c.groupId, true);
  }

  return buffer;
}

/** Decode a binary .wnite ArrayBuffer into a ClusterDAG (zero-copy typed views for vertex/index pools). */
export function decodeWnite(buffer: ArrayBuffer): ClusterDAG {
  if (buffer.byteLength < HEADER_BYTES) {
    throw new Error(`Invalid .wnite buffer: too small (${buffer.byteLength} bytes)`);
  }

  const view = new DataView(buffer);
  const magic = view.getUint32(0, true);
  if (magic !== WNITE_MAGIC) {
    throw new Error(`Invalid .wnite magic: 0x${magic.toString(16)}`);
  }

  const version = view.getUint32(4, true);
  if (version !== WNITE_VERSION) {
    throw new Error(`Unsupported .wnite version: ${version}`);
  }

  const vertexCount = view.getUint32(8, true);
  const clusterCount = view.getUint32(12, true);
  const indexCount = view.getUint32(16, true);
  const lod0TriangleCount = view.getUint32(20, true);
  const levelCount = view.getUint32(24, true);

  const bounds: BoundingSphere = {
    cx: view.getFloat32(32, true),
    cy: view.getFloat32(36, true),
    cz: view.getFloat32(40, true),
    radius: view.getFloat32(44, true),
  };

  let offset = HEADER_BYTES;

  const positions = new Float32Array(buffer, offset, vertexCount * 3);
  offset += vertexCount * 3 * 4;

  const normals = new Float32Array(buffer, offset, vertexCount * 3);
  offset += vertexCount * 3 * 4;

  const uvs = new Float32Array(buffer, offset, vertexCount * 2);
  offset += vertexCount * 2 * 4;

  const tangents = new Float32Array(buffer, offset, vertexCount * 4);
  offset += vertexCount * 4 * 4;

  const clusterIndices = new Uint32Array(buffer, offset, indexCount);
  offset += indexCount * 4;

  const clusters: ClusterDescriptor[] = new Array(clusterCount);
  const levelMap = new Map<
    number,
    { clusterCount: number; triangleCount: number; minError: number; maxError: number }
  >();

  for (let i = 0; i < clusterCount; i++) {
    const base = offset + i * CLUSTER_RECORD_BYTES;
    const lodLevel = view.getUint32(base + 88, true);
    const triangleCount = view.getUint32(base + 84, true);
    const selfError = view.getFloat32(base + 64, true);

    clusters[i] = {
      id: i,
      lodLevel,
      groupId: view.getUint32(base + 92, true),
      indexOffset: view.getUint32(base + 80, true),
      triangleCount,
      bounds: {
        cx: view.getFloat32(base + 0, true),
        cy: view.getFloat32(base + 4, true),
        cz: view.getFloat32(base + 8, true),
        radius: view.getFloat32(base + 12, true),
      },
      selfBound: {
        cx: view.getFloat32(base + 16, true),
        cy: view.getFloat32(base + 20, true),
        cz: view.getFloat32(base + 24, true),
        radius: view.getFloat32(base + 28, true),
      },
      parentBound: {
        cx: view.getFloat32(base + 32, true),
        cy: view.getFloat32(base + 36, true),
        cz: view.getFloat32(base + 40, true),
        radius: view.getFloat32(base + 44, true),
      },
      cone: {
        ax: view.getFloat32(base + 48, true),
        ay: view.getFloat32(base + 52, true),
        az: view.getFloat32(base + 56, true),
        cutoff: view.getFloat32(base + 60, true),
      },
      selfError,
      parentError: view.getFloat32(base + 68, true),
    };

    let stat = levelMap.get(lodLevel);
    if (!stat) {
      stat = { clusterCount: 0, triangleCount: 0, minError: Infinity, maxError: 0 };
      levelMap.set(lodLevel, stat);
    }
    stat.clusterCount++;
    stat.triangleCount += triangleCount;
    stat.minError = Math.min(stat.minError, selfError);
    stat.maxError = Math.max(stat.maxError, selfError);
  }

  const levelStats = Array.from(levelMap.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([level, s]) => ({
      level,
      clusterCount: s.clusterCount,
      triangleCount: s.triangleCount,
      minError: s.minError === Infinity ? 0 : s.minError,
      maxError: s.maxError,
    }));

  return {
    bounds,
    levelCount,
    lod0TriangleCount,
    totalClusterTriangles: Math.floor(indexCount / 3),
    vertexCount,
    positions,
    normals,
    uvs,
    tangents,
    clusterIndices,
    clusters,
    levelStats,
  };
}
