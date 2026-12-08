import { StorageBufferAttribute } from 'three/webgpu';
import { decodeWnite } from '../format/wniteFormat.js';
import type { BoundingSphere, ClusterDAG, ClusterDescriptor } from '../types.js';

/**
 * Interleaved vec4 stride per vertex in `vertexBuffer`:
 *   [v * 3 + 0] = vec4(px, py, pz, u)
 *   [v * 3 + 1] = vec4(nx, ny, nz, v)
 *   [v * 3 + 2] = vec4(tx, ty, tz, tangentHandedness)
 */
export const VERTEX_VEC4_STRIDE = 3;

/**
 * Interleaved vec4 stride per cluster in `clusterFloatBuffer`:
 *   [c * 5 + 0] = vec4(bounds.cx, bounds.cy, bounds.cz, bounds.radius)
 *   [c * 5 + 1] = vec4(selfBound.cx, selfBound.cy, selfBound.cz, selfBound.radius)
 *   [c * 5 + 2] = vec4(parentBound.cx, parentBound.cy, parentBound.cz, parentBound.radius)
 *   [c * 5 + 3] = vec4(cone.ax, cone.ay, cone.az, cone.cutoff)
 *   [c * 5 + 4] = vec4(selfError, parentError, triangleCount, lodLevel)
 */
export const CLUSTER_VEC4_STRIDE = 5;

/**
 * GPU-ready representation of a preprocessed Webnite Cluster DAG.
 * Uses tightly interleaved 16-byte-aligned WebGPU StorageBufferAttributes so every
 * compute and render stage stays well within WebGPU's 8-storage-buffer-per-stage limit
 * while maximizing GPU L1 cache locality.
 */
export class WebniteGeometry {
  public readonly dag: ClusterDAG;
  public readonly bounds: BoundingSphere;
  public readonly vertexCount: number;
  public readonly clusterCount: number;
  public readonly lod0TriangleCount: number;
  public readonly levelCount: number;

  /** Interleaved vertex buffer (vertexCount * 3 vec4s = 48 bytes/vertex). */
  public readonly vertexBuffer: StorageBufferAttribute;

  /** Flat global vertex index buffer for all clusters (uint32). */
  public readonly clusterIndicesBuffer: StorageBufferAttribute;

  /** Interleaved float cluster descriptors (clusterCount * 5 vec4s = 80 bytes/cluster). */
  public readonly clusterFloatBuffer: StorageBufferAttribute;

  /** Per-cluster uint draw metadata: uvec4(indexOffset, triangleCount, lodLevel, groupId). */
  public readonly clusterDrawMetaBuffer: StorageBufferAttribute;

  private _rootClustersCache: readonly ClusterDescriptor[] | null = null;
  private _coarseBoundsCache: readonly BoundingSphere[] | null = null;

  constructor(dag: ClusterDAG) {
    this.dag = dag;
    this.bounds = { ...dag.bounds };
    this.vertexCount = dag.vertexCount;
    this.clusterCount = dag.clusters.length;
    this.lod0TriangleCount = dag.lod0TriangleCount;
    this.levelCount = dag.levelCount;

    // 1. Interleave position+u, normal+v, tangent.xyzw into 3 vec4s per vertex
    const verts = new Float32Array(this.vertexCount * VERTEX_VEC4_STRIDE * 4);
    for (let i = 0; i < this.vertexCount; i++) {
      const o = i * 12;
      verts[o + 0] = dag.positions[i * 3];
      verts[o + 1] = dag.positions[i * 3 + 1];
      verts[o + 2] = dag.positions[i * 3 + 2];
      verts[o + 3] = dag.uvs[i * 2];

      verts[o + 4] = dag.normals[i * 3];
      verts[o + 5] = dag.normals[i * 3 + 1];
      verts[o + 6] = dag.normals[i * 3 + 2];
      verts[o + 7] = dag.uvs[i * 2 + 1];

      verts[o + 8] = dag.tangents[i * 4];
      verts[o + 9] = dag.tangents[i * 4 + 1];
      verts[o + 10] = dag.tangents[i * 4 + 2];
      verts[o + 11] = dag.tangents[i * 4 + 3];
    }
    this.vertexBuffer = new StorageBufferAttribute(verts, 4);

    // 2. Flat cluster triangle index buffer
    this.clusterIndicesBuffer = new StorageBufferAttribute(new Uint32Array(dag.clusterIndices), 1);

    // 3. Interleave all float cluster descriptors into 5 vec4s per cluster
    const cFloats = new Float32Array(this.clusterCount * CLUSTER_VEC4_STRIDE * 4);
    const cDrawMeta = new Uint32Array(this.clusterCount * 4);

    for (let i = 0; i < this.clusterCount; i++) {
      const c = dag.clusters[i];
      const f = i * 20;

      // vec4[0]: tight frustum bounds
      cFloats[f + 0] = c.bounds.cx;
      cFloats[f + 1] = c.bounds.cy;
      cFloats[f + 2] = c.bounds.cz;
      cFloats[f + 3] = c.bounds.radius;

      // vec4[1]: monotonic self LOD bound
      cFloats[f + 4] = c.selfBound.cx;
      cFloats[f + 5] = c.selfBound.cy;
      cFloats[f + 6] = c.selfBound.cz;
      cFloats[f + 7] = c.selfBound.radius;

      // vec4[2]: monotonic parent LOD bound
      cFloats[f + 8] = c.parentBound.cx;
      cFloats[f + 9] = c.parentBound.cy;
      cFloats[f + 10] = c.parentBound.cz;
      cFloats[f + 11] = c.parentBound.radius;

      // vec4[3]: backface normal cone
      cFloats[f + 12] = c.cone.ax;
      cFloats[f + 13] = c.cone.ay;
      cFloats[f + 14] = c.cone.az;
      cFloats[f + 15] = c.cone.cutoff;

      // vec4[4]: errors & tri count
      cFloats[f + 16] = c.selfError;
      cFloats[f + 17] = c.parentError;
      cFloats[f + 18] = c.triangleCount;
      cFloats[f + 19] = c.lodLevel;

      const u = i * 4;
      cDrawMeta[u + 0] = c.indexOffset;
      cDrawMeta[u + 1] = c.triangleCount;
      cDrawMeta[u + 2] = c.lodLevel;
      cDrawMeta[u + 3] = c.groupId;
    }

    this.clusterFloatBuffer = new StorageBufferAttribute(cFloats, 4);
    this.clusterDrawMetaBuffer = new StorageBufferAttribute(cDrawMeta, 4);
  }

  /**
   * Return the coarsest (root-level) clusters of this DAG.
   * Useful for external GI / occlusion / physics systems (e.g. WebLumen) that need a
   * compact world-space proxy representation without decoding full LOD-0 geometry.
   */
  public getRootClusters(): readonly ClusterDescriptor[] {
    if (this._rootClustersCache) return this._rootClustersCache;
    let maxLevel = 0;
    for (let i = 0; i < this.dag.clusters.length; i++) {
      const lvl = this.dag.clusters[i].lodLevel;
      if (lvl > maxLevel) maxLevel = lvl;
    }
    this._rootClustersCache = this.dag.clusters.filter((c) => c.lodLevel === maxLevel);
    return this._rootClustersCache;
  }

  /**
   * Return tight local-space bounding spheres for the coarsest (root-level) clusters.
   */
  public getCoarseBounds(): readonly BoundingSphere[] {
    if (this._coarseBoundsCache) return this._coarseBoundsCache;
    const roots = this.getRootClusters();
    this._coarseBoundsCache =
      roots.length > 0 ? roots.map((c) => ({ ...c.bounds })) : [{ ...this.bounds }];
    return this._coarseBoundsCache;
  }

  /** Fetch and decode a binary `.wnite` asset from a URL. */
  static async load(url: string): Promise<WebniteGeometry> {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Failed to fetch Webnite asset ${url}: ${res.status} ${res.statusText}`);
    }
    const buf = await res.arrayBuffer();
    const dag = decodeWnite(buf);
    return new WebniteGeometry(dag);
  }
}
