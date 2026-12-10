/**
 * Core data structures and constants for Webnite — a Nanite-equivalent
 * virtualized micro-polygon Cluster-DAG geometry extension for Three.js WebGPU.
 */

/** Maximum triangles per cluster (meshlet). 128 is standard Nanite / meshlet size. */
export const MAX_CLUSTER_TRIANGLES = 128;

/** Maximum vertices referenced by a single cluster (for meshlet locality). */
export const MAX_CLUSTER_VERTICES = 192;

/** Target number of sibling clusters merged into a single simplification group.
 * 8 clusters (~1,024 tris) gives a low boundary-to-interior ratio so locked group
 * perimeters never force silhouette-distorting chords during QEM simplification. */
export const TARGET_GROUP_SIZE = 8;

/** Number of logarithmic projected-error histogram bins for exact GPU budgeting. */
export const BUDGET_HISTOGRAM_BINS = 128;

/** Minimum projected error (in screen pixels) represented by histogram bin 1. */
export const HISTOGRAM_MIN_ERROR = 0.05;

/** Maximum projected error (in screen pixels) represented by histogram bin 127. */
export const HISTOGRAM_MAX_ERROR = 512.0;

/** Sentinel error value for root clusters (guaranteed > any finite threshold). */
export const ROOT_PARENT_ERROR = 1e30;

/** Bounding sphere in local mesh space. */
export interface BoundingSphere {
  cx: number;
  cy: number;
  cz: number;
  radius: number;
}

/** Backface culling normal cone in local mesh space. */
export interface NormalCone {
  /** Normalized cone axis (average outward triangle normal). */
  ax: number;
  ay: number;
  az: number;
  /** sin(halfAngle) if halfAngle < PI/2, else 2.0 (never backface culled). */
  cutoff: number;
}

/** Input indexed triangle mesh data for preprocessing. */
export interface RawMeshData {
  /** Interleaved XYZ positions (length = vertexCount * 3). */
  positions: Float32Array;
  /** Interleaved XYZ unit normals (length = vertexCount * 3). */
  normals: Float32Array;
  /** Interleaved UV texture coordinates (length = vertexCount * 2). */
  uvs: Float32Array;
  /** Optional interleaved XYZW tangents with handedness in W (length = vertexCount * 4). */
  tangents?: Float32Array;
  /** Triangle vertex indices (length = triangleCount * 3). */
  indices: Uint32Array;
}

/** Descriptor for a single cluster (meshlet) in the DAG. */
export interface ClusterDescriptor {
  /** Unique index of this cluster in the DAG array. */
  id: number;
  /** DAG level (0 = finest leaf detail, higher = coarser). */
  lodLevel: number;
  /** Simplification group ID that this cluster belongs to (at its lodLevel). */
  groupId: number;
  /** Offset into the global cluster triangle index buffer (in uint32 elements = 3 * triOffset). */
  indexOffset: number;
  /** Number of triangles in this cluster (1..MAX_CLUSTER_TRIANGLES). */
  triangleCount: number;
  /** Tight bounding sphere of this cluster's own geometry (used for frustum culling). */
  bounds: BoundingSphere;
  /**
   * Monotonic LOD bounding sphere of the child group that generated this cluster
   * (equals bounds for LOD 0). Used with selfError in the exact DAG cut criterion.
   */
  selfBound: BoundingSphere;
  /**
   * Monotonic cumulative geometric error (world units) of this cluster.
   * 0.0 for LOD 0 leaf clusters.
   */
  selfError: number;
  /**
   * Monotonic LOD bounding sphere of this cluster's parent simplification group.
   * Encloses selfBound of all sibling clusters in the group.
   */
  parentBound: BoundingSphere;
  /**
   * Monotonic cumulative geometric error of this cluster's parent simplification group.
   * Strictly greater than selfError; ROOT_PARENT_ERROR for root clusters.
   */
  parentError: number;
  /** Backface culling normal cone. */
  cone: NormalCone;
}

/** Complete preprocessed Cluster DAG ready for binary serialization or GPU upload. */
export interface ClusterDAG {
  /** Mesh-wide bounding sphere in local space. */
  bounds: BoundingSphere;
  /** Number of LOD levels in the DAG (0 .. maxLodLevel). */
  levelCount: number;
  /** Original full-detail (LOD 0) triangle count. */
  lod0TriangleCount: number;
  /** Total triangles stored across all clusters in all levels. */
  totalClusterTriangles: number;
  /** Total unique vertices in the shared vertex pool. */
  vertexCount: number;
  /** Vertex positions (vertexCount * 3). */
  positions: Float32Array;
  /** Vertex normals (vertexCount * 3). */
  normals: Float32Array;
  /** Vertex UVs (vertexCount * 2). */
  uvs: Float32Array;
  /** Vertex tangents XYZW (vertexCount * 4). */
  tangents: Float32Array;
  /** Flat array of global vertex indices for all clusters (3 * totalClusterTriangles). */
  clusterIndices: Uint32Array;
  /** All cluster descriptors across all DAG levels. */
  clusters: ClusterDescriptor[];
  /** Per-level summary statistics. */
  levelStats: Array<{
    level: number;
    clusterCount: number;
    triangleCount: number;
    minError: number;
    maxError: number;
  }>;
}

/** Options controlling offline Cluster DAG construction. */
export interface BuildDAGOptions {
  /** Max triangles per cluster (default 128). */
  maxClusterTriangles?: number;
  /** Max vertices per cluster (default 192). */
  maxClusterVertices?: number;
  /** Target clusters per simplification group (default 4). */
  groupSize?: number;
  /** Maximum DAG depth safety cap (default 16). */
  maxLevels?: number;
  /** Weight for normal preservation during QEM simplification (default 0.5). */
  normalWeight?: number;
  /** Weight for UV preservation during QEM simplification (default 1.0). */
  uvWeight?: number;
  /**
   * Simplification strategy:
   * - `'surface'` (default): connected-surface boundary-locked QEM edge collapse.
   * - `'foliage'`: stochastic area-preserving pruning for disconnected 3D leaves/twigs;
   *   drops a fraction of disconnected leaf components per level and scales survivors
   *   around their centroids so projected canopy area and fullness hold at distance.
   */
  simplifyMode?: 'surface' | 'foliage';
  /** Fraction of leaf components retained per LOD level in `'foliage'` mode (default 0.52). */
  foliageKeepRatio?: number;
  /** Max per-level area-preserving inflation scale for surviving leaves (default 1.48). */
  foliageMaxScalePerLevel?: number;
  /** Extra world-space padding added to cluster frustum bounds (e.g. for vertex wind sway). */
  boundsInflation?: number;
  /** Disable normal-cone backface culling on all clusters (ideal for thin 3D double-sided leaves). */
  disableBackfaceCulling?: boolean;
  /** Optional progress callback. */
  onProgress?: (info: { level: number; clusters: number; triangles: number }) => void;
}

/** Single placement of a shared WebniteGeometry part inside a hierarchical Assembly. */
export interface AssemblyPartPlacement {
  /** Index into the blueprint's shared `parts` array. */
  readonly partIndex: number;
  /** Column-major 4x4 local transform (16 floats, Three.js Matrix4.elements layout). */
  readonly matrix: readonly number[] | Float32Array;
  /**
   * Optional pruning survival priority in [0, 1] (default 0.5).
   * Higher values survive when `WebniteAssembly.pruningDensity < 1.0`.
   */
  readonly keepPriority?: number;
  /**
   * Optional per-part scalar hint (e.g. normalized height [0..1] for hierarchical wind sway).
   */
  readonly partParam?: number;
  /**
   * Optional per-placement tint color multiplied with `WebniteAssembly.color` when
   * `useInstanceColor` is enabled on the part's material. Accepts a hex number, CSS string,
   * or linear `[r, g, b]` tuple.
   */
  readonly color?: number | string | readonly [number, number, number];
}

/** Serializable descriptor for a hierarchical Webnite Assembly (e.g. a structural tree variant). */
export interface AssemblyBlueprintData {
  readonly id: string;
  readonly bounds: BoundingSphere;
  readonly placements: readonly AssemblyPartPlacement[];
}

/** Runtime complexity budgeting mode. */
export type BudgetMode = 'triangle-budget' | 'adaptive-fps' | 'fixed-error';

/** Visualization / debug shading modes for Webnite materials. */
export type VisualizationMode =
  | 'pbr'
  | 'clusters'
  | 'lod-level'
  | 'triangles'
  | 'normals'
  | 'error-heatmap';

/** Real-time telemetry read back asynchronously from GPU counters. */
export interface WebniteStats {
  /** Total raw LOD-0 triangles across all active instances in the scene. */
  virtualizedTriangles: number;
  /** Total clusters across all active instances evaluated on GPU. */
  totalInstanceClusters: number;
  /** Clusters surviving frustum, backface, and DAG-cut selection. */
  renderedClusters: number;
  /** Exact triangles rendered this frame across all Webnite assets. */
  renderedTriangles: number;
  /** Clusters discarded by GPU frustum culling. */
  culledFrustum: number;
  /** Clusters discarded by GPU normal-cone backface culling. */
  culledBackface: number;
  /** Clusters discarded by GPU Hi-Z depth-pyramid occlusion culling. */
  culledOcclusion: number;
  /** Clusters discarded by whole-instance sub-pixel / small-feature culling. */
  culledSmallFeature: number;
  /** Resolved projected pixel-error threshold chosen by the GPU budget solver. */
  resolvedErrorThreshold: number;
  /** Full LOD-0 triangles currently inside the frustum (before DAG simplification). */
  lod0VisibleTriangles: number;
  /** Active triangle budget target. */
  targetTriangleBudget: number;
  /** Number of indirect draw calls submitted for all Webnite geometry. */
  drawCalls: number;
}
