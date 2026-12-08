import { MeshoptSimplifier } from 'meshoptimizer';
import {
  MAX_CLUSTER_TRIANGLES,
  MAX_CLUSTER_VERTICES,
  ROOT_PARENT_ERROR,
  TARGET_GROUP_SIZE,
} from '../types.js';
import type {
  BoundingSphere,
  BuildDAGOptions,
  ClusterDAG,
  ClusterDescriptor,
  RawMeshData,
} from '../types.js';
import { computePointsBoundingSphere, mergeSpheres } from './bounds.js';
import { partitionClusterGroups } from './clusterGraph.js';
import { meshletize } from './meshletize.js';
import { simplifyFoliageGroup } from './simplifyFoliage.js';
import type { DynamicVertexPool } from './simplifyFoliage.js';
import { simplifyClusterGroup } from './simplifyGroup.js';
import { buildCanonicalPositionRemap, computeVertexTangents } from './tangents.js';

interface WorkingCluster {
  id: number;
  lodLevel: number;
  groupId: number;
  indices: Uint32Array;
  triangleCount: number;
  bounds: BoundingSphere;
  selfBound: BoundingSphere;
  selfError: number;
  parentBound: BoundingSphere;
  parentError: number;
  cone: { ax: number; ay: number; az: number; cutoff: number };
}

/**
 * Build a Nanite-equivalent crack-free Cluster DAG from an indexed triangle mesh.
 *
 * Guarantees:
 * 1. Every cluster has 1..maxClusterTriangles triangles.
 * 2. Sibling clusters in the same simplification group share the exact same
 *    `(parentBound, parentError)`, and every parent cluster created from that group
 *    receives the exact same `(selfBound, selfError)`.
 * 3. `parentBound` strictly encloses `selfBound` of all child clusters in the group,
 *    and `parentError > selfError` strictly (monotonic up the DAG).
 * 4. Inter-group boundary vertices (canonical position welded across UV seams) are
 *    locked during simplification so any DAG cut is 100% crack-free.
 * 5. Root clusters have `parentError = ROOT_PARENT_ERROR` (+Infinity sentinel) and
 *    LOD 0 leaf clusters have `selfError = 0`.
 */
export async function buildClusterDAG(
  mesh: RawMeshData,
  options: BuildDAGOptions = {}
): Promise<ClusterDAG> {
  await MeshoptSimplifier.ready;

  const maxClusterTriangles = options.maxClusterTriangles ?? MAX_CLUSTER_TRIANGLES;
  const maxClusterVertices = options.maxClusterVertices ?? MAX_CLUSTER_VERTICES;
  const baseGroupSize = options.groupSize ?? TARGET_GROUP_SIZE;
  const maxLevels = options.maxLevels ?? 16;
  const normalWeight = options.normalWeight ?? 0.2;
  const uvWeight = options.uvWeight ?? 0.05;
  const simplifyMode = options.simplifyMode ?? 'surface';
  const foliageKeepRatio = options.foliageKeepRatio ?? 0.52;
  const foliageMaxScalePerLevel = options.foliageMaxScalePerLevel ?? 1.48;
  const boundsInflation = Math.max(0, options.boundsInflation ?? 0);
  const disableBackfaceCulling = options.disableBackfaceCulling ?? simplifyMode === 'foliage';

  const vertexCount = Math.floor(mesh.positions.length / 3);
  if (vertexCount === 0 || mesh.indices.length < 3) {
    throw new Error('buildClusterDAG: input mesh has no geometry');
  }

  // Ensure normals exist and are normalized
  const normals = new Float32Array(mesh.normals);
  for (let i = 0; i < vertexCount; i++) {
    const nx = normals[i * 3];
    const ny = normals[i * 3 + 1];
    const nz = normals[i * 3 + 2];
    const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-8) {
      normals[i * 3] = nx / len;
      normals[i * 3 + 1] = ny / len;
      normals[i * 3 + 2] = nz / len;
    } else {
      normals[i * 3] = 0;
      normals[i * 3 + 1] = 1;
      normals[i * 3 + 2] = 0;
    }
  }

  // Generate tangents if not supplied
  let tangents: Float32Array;
  if (mesh.tangents && mesh.tangents.length === vertexCount * 4) {
    tangents = new Float32Array(mesh.tangents);
  } else {
    tangents = computeVertexTangents(mesh.positions, normals, mesh.uvs, mesh.indices);
  }

  // Compute canonical position remap so UV seam duplicates share topological identity
  const meshBounds = computePointsBoundingSphere(mesh.positions);
  const weldEpsilon = Math.max(meshBounds.radius * 1e-5, 1e-6);
  const positionRemap = buildCanonicalPositionRemap(mesh.positions, weldEpsilon);
  const minErrorEpsilon = Math.max(meshBounds.radius * 1e-5, 1e-6);

  // Dynamic vertex pool used only in `'foliage'` mode so coarser LODs can append
  // area-preserving scaled survivor leaf vertices cleanly.
  const foliagePool: DynamicVertexPool | null =
    simplifyMode === 'foliage'
      ? {
          positions: Array.from(mesh.positions),
          normals: Array.from(normals),
          uvs: Array.from(mesh.uvs),
          tangents: Array.from(tangents),
          positionRemap: Array.from(positionRemap),
          vertexCount,
        }
      : null;

  // --- Level 0: Partition full-detail source mesh into leaf clusters ---
  const lod0Built = await meshletize(
    mesh.indices,
    mesh.positions,
    maxClusterTriangles,
    maxClusterVertices
  );

  const allClusters: WorkingCluster[] = [];
  let currentLevel: WorkingCluster[] = lod0Built.map((bc) => {
    const id = allClusters.length;
    const wc: WorkingCluster = {
      id,
      lodLevel: 0,
      groupId: 0,
      indices: bc.indices,
      triangleCount: bc.triangleCount,
      bounds: bc.bounds,
      selfBound: bc.bounds,
      selfError: 0,
      parentBound: bc.bounds,
      parentError: ROOT_PARENT_ERROR,
      cone: bc.cone,
    };
    allClusters.push(wc);
    return wc;
  });

  const lod0TriangleCount = currentLevel.reduce((acc, c) => acc + c.triangleCount, 0);
  options.onProgress?.({
    level: 0,
    clusters: currentLevel.length,
    triangles: lod0TriangleCount,
  });

  // --- Bottom-up iterative DAG construction ---
  let nextGlobalGroupId = 1;
  let activeGroupSize = baseGroupSize;
  let level = 0;

  const canReduceFoliageRoot = () =>
    simplifyMode === 'foliage' &&
    currentLevel.length === 1 &&
    currentLevel[0].triangleCount > 28;

  while ((currentLevel.length > 1 || canReduceFoliageRoot()) && level < maxLevels - 1) {
    const activeVertCount = foliagePool ? foliagePool.vertexCount : vertexCount;
    const activeRemap = foliagePool ? Uint32Array.from(foliagePool.positionRemap) : positionRemap;
    const groups = partitionClusterGroups(currentLevel, activeRemap, activeGroupSize);

    // Identify inter-group boundary canonical positions:
    // Any canonical position referenced by >1 group at this level MUST be locked!
    const posSeenByGroup = new Int32Array(activeVertCount).fill(-1);
    const lockedCanonical = new Uint8Array(activeVertCount);

    for (let gIdx = 0; gIdx < groups.length; gIdx++) {
      for (const localC of groups[gIdx]) {
        const idx = currentLevel[localC].indices;
        for (let i = 0; i < idx.length; i++) {
          const canon = activeRemap[idx[i]];
          const prev = posSeenByGroup[canon];
          if (prev === -1) {
            posSeenByGroup[canon] = gIdx;
          } else if (prev !== gIdx) {
            lockedCanonical[canon] = 1;
          }
        }
      }
    }

    const nextLevel: WorkingCluster[] = [];
    const currentTris = currentLevel.reduce((acc, c) => acc + c.triangleCount, 0);
    let nextTris = 0;

    // Track pending assignments so if this entire level stalls, we can retry with larger groups
    // without mutating currentLevel prematurely
    interface GroupProposal {
      memberClusters: WorkingCluster[];
      groupId: number;
      groupBound: BoundingSphere;
      groupError: number;
      parentClusters: Array<{
        indices: Uint32Array;
        triangleCount: number;
        bounds: BoundingSphere;
        cone: { ax: number; ay: number; az: number; cutoff: number };
      }>;
    }

    const proposals: GroupProposal[] = [];
    // Snapshot foliage pool size so retries (if group size escalates) roll back cleanly
    const foliagePoolStartVerts = foliagePool ? foliagePool.vertexCount : 0;

    for (let gIdx = 0; gIdx < groups.length; gIdx++) {
      const memberLocalIds = groups[gIdx];
      const memberClusters = memberLocalIds.map((idx) => currentLevel[idx]);
      const groupId = nextGlobalGroupId++;

      // Concatenate indices of all clusters in this group
      let totalIdxLen = 0;
      for (const mc of memberClusters) totalIdxLen += mc.indices.length;
      const mergedIndices = new Uint32Array(totalIdxLen);
      let cursor = 0;
      for (const mc of memberClusters) {
        mergedIndices.set(mc.indices, cursor);
        cursor += mc.indices.length;
      }

      // Simplify merged group: area-preserving stochastic pruning for foliage, or boundary-locked QEM for surfaces
      let simplifiedIndices: Uint32Array;
      let simplifiedError: number;
      let activePositions: Float32Array;

      if (foliagePool) {
        const foliageRes = simplifyFoliageGroup(
          mergedIndices,
          foliagePool,
          foliageKeepRatio,
          foliageMaxScalePerLevel,
          level * 31 + gIdx
        );
        simplifiedIndices = foliageRes.indices;
        simplifiedError = foliageRes.error;
        activePositions = new Float32Array(foliagePool.positions);
      } else {
        const simplified = await simplifyClusterGroup(
          mergedIndices,
          mesh.positions,
          normals,
          mesh.uvs,
          positionRemap,
          lockedCanonical,
          0.5,
          normalWeight,
          uvWeight
        );
        simplifiedIndices = simplified.indices;
        simplifiedError = simplified.error;
        activePositions = mesh.positions;
      }

      // Re-partition simplified geometry into parent clusters (1..2 clusters typically)
      const parentBuilt = await meshletize(
        simplifiedIndices,
        activePositions,
        maxClusterTriangles,
        maxClusterVertices
      );

      // Compute monotonic group bounding sphere enclosing:
      //  - all child clusters' selfBound spheres
      //  - all child clusters' tight bounds
      //  - all parent clusters' tight bounds
      const spheresToEnclose: BoundingSphere[] = [];
      let maxChildSelfError = 0;
      for (const mc of memberClusters) {
        spheresToEnclose.push(mc.selfBound);
        spheresToEnclose.push(mc.bounds);
        if (mc.selfError > maxChildSelfError) {
          maxChildSelfError = mc.selfError;
        }
      }
      for (const pb of parentBuilt) {
        spheresToEnclose.push(pb.bounds);
      }

      const groupBound = mergeSpheres(spheresToEnclose);

      // Monotonic cumulative error: strictly greater than every child's selfError
      const rawNextError = maxChildSelfError + simplifiedError;
      const groupError = Math.max(
        rawNextError,
        maxChildSelfError * 1.05 + minErrorEpsilon
      );

      proposals.push({
        memberClusters,
        groupId,
        groupBound,
        groupError,
        parentClusters: parentBuilt,
      });

      for (const pb of parentBuilt) {
        nextTris += pb.triangleCount;
      }
    }

    const nextClusterCount = proposals.reduce((acc, p) => acc + p.parentClusters.length, 0);

    // Check progress: if we didn't reduce cluster count or triangles meaningfully and have >1 group,
    // escalate group size (unlocking internal boundaries between adjacent groups) and retry this level!
    if (
      groups.length > 1 &&
      nextClusterCount >= currentLevel.length &&
      nextTris > currentTris * 0.85 &&
      activeGroupSize < currentLevel.length
    ) {
      if (foliagePool) {
        foliagePool.positions.length = foliagePoolStartVerts * 3;
        foliagePool.normals.length = foliagePoolStartVerts * 3;
        foliagePool.uvs.length = foliagePoolStartVerts * 2;
        foliagePool.tangents.length = foliagePoolStartVerts * 4;
        foliagePool.positionRemap.length = foliagePoolStartVerts;
        foliagePool.vertexCount = foliagePoolStartVerts;
      }
      activeGroupSize = Math.min(currentLevel.length, activeGroupSize * 2);
      continue;
    }

    // If all remaining clusters are already in 1 single group and made no further reduction,
    // stop BEFORE committing a redundant duplicate root level.
    if (
      groups.length === 1 &&
      nextTris >= currentTris * 0.95 &&
      nextClusterCount >= currentLevel.length
    ) {
      if (foliagePool) {
        foliagePool.positions.length = foliagePoolStartVerts * 3;
        foliagePool.normals.length = foliagePoolStartVerts * 3;
        foliagePool.uvs.length = foliagePoolStartVerts * 2;
        foliagePool.tangents.length = foliagePoolStartVerts * 4;
        foliagePool.positionRemap.length = foliagePoolStartVerts;
        foliagePool.vertexCount = foliagePoolStartVerts;
      }
      break;
    }

    // Commit this level's proposals
    level++;
    for (const prop of proposals) {
      for (const mc of prop.memberClusters) {
        mc.groupId = prop.groupId;
        mc.parentBound = prop.groupBound;
        mc.parentError = prop.groupError;
      }

      for (const pb of prop.parentClusters) {
        const id = allClusters.length;
        const parentCluster: WorkingCluster = {
          id,
          lodLevel: level,
          groupId: 0,
          indices: pb.indices,
          triangleCount: pb.triangleCount,
          bounds: pb.bounds,
          selfBound: prop.groupBound,
          selfError: prop.groupError,
          parentBound: prop.groupBound,
          parentError: ROOT_PARENT_ERROR,
          cone: pb.cone,
        };
        allClusters.push(parentCluster);
        nextLevel.push(parentCluster);
      }
    }

    currentLevel = nextLevel;
    activeGroupSize = baseGroupSize;

    options.onProgress?.({
      level,
      clusters: currentLevel.length,
      triangles: nextTris,
    });

    // If a single group already collapsed to 1 cluster, we reached the root
    // (except in 'foliage' mode, which keeps pruning down to a compact far-LOD root cluster <= 28 tris).
    if (currentLevel.length <= 1 && !canReduceFoliageRoot()) {
      break;
    }
    // If all remaining clusters were already in 1 single group and still >1 cluster,
    // stop if no further reduction happened
    if (groups.length === 1 && nextTris >= currentTris * 0.95) {
      break;
    }
  }

  // --- Pack flat cluster index buffer & final descriptors ---
  let totalIndices = 0;
  for (const c of allClusters) {
    totalIndices += c.indices.length;
  }

  const clusterIndices = new Uint32Array(totalIndices);
  const descriptors: ClusterDescriptor[] = new Array(allClusters.length);
  const levelMap = new Map<
    number,
    { clusterCount: number; triangleCount: number; minError: number; maxError: number }
  >();

  let indexOffset = 0;
  for (let i = 0; i < allClusters.length; i++) {
    const c = allClusters[i];
    clusterIndices.set(c.indices, indexOffset);

    descriptors[i] = {
      id: c.id,
      lodLevel: c.lodLevel,
      groupId: c.groupId,
      indexOffset,
      triangleCount: c.triangleCount,
      bounds:
        boundsInflation > 0
          ? {
              cx: c.bounds.cx,
              cy: c.bounds.cy,
              cz: c.bounds.cz,
              radius: c.bounds.radius + boundsInflation,
            }
          : c.bounds,
      selfBound: c.selfBound,
      selfError: c.selfError,
      parentBound: c.parentBound,
      parentError: c.parentError,
      cone: disableBackfaceCulling
        ? { ax: c.cone.ax, ay: c.cone.ay, az: c.cone.az, cutoff: 2.0 }
        : c.cone,
    };

    indexOffset += c.indices.length;

    let st = levelMap.get(c.lodLevel);
    if (!st) {
      st = { clusterCount: 0, triangleCount: 0, minError: Infinity, maxError: 0 };
      levelMap.set(c.lodLevel, st);
    }
    st.clusterCount++;
    st.triangleCount += c.triangleCount;
    st.minError = Math.min(st.minError, c.selfError);
    st.maxError = Math.max(st.maxError, c.selfError);
  }

  const levelStats = Array.from(levelMap.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([lvl, s]) => ({
      level: lvl,
      clusterCount: s.clusterCount,
      triangleCount: s.triangleCount,
      minError: s.minError === Infinity ? 0 : s.minError,
      maxError: s.maxError,
    }));

  const finalPositions = foliagePool
    ? new Float32Array(foliagePool.positions)
    : new Float32Array(mesh.positions);
  const finalNormals = foliagePool ? new Float32Array(foliagePool.normals) : normals;
  const finalUvs = foliagePool ? new Float32Array(foliagePool.uvs) : new Float32Array(mesh.uvs);
  const finalTangents = foliagePool ? new Float32Array(foliagePool.tangents) : tangents;
  const finalVertexCount = foliagePool ? foliagePool.vertexCount : vertexCount;
  const finalMeshBounds =
    boundsInflation > 0
      ? {
          cx: meshBounds.cx,
          cy: meshBounds.cy,
          cz: meshBounds.cz,
          radius: meshBounds.radius + boundsInflation,
        }
      : meshBounds;

  return {
    bounds: finalMeshBounds,
    levelCount: levelStats.length,
    lod0TriangleCount,
    totalClusterTriangles: Math.floor(totalIndices / 3),
    vertexCount: finalVertexCount,
    positions: finalPositions,
    normals: finalNormals,
    uvs: finalUvs,
    tangents: finalTangents,
    clusterIndices,
    clusters: descriptors,
    levelStats,
  };
}

/**
 * Reference CPU implementation of the exact Nanite DAG cut evaluator.
 * Used both for unit-testing crack-free cut completeness and for verifying
 * bit-for-bit parity with the WebGPU compute shader.
 */
export function evaluateDagCutCPU(
  dag: ClusterDAG,
  cameraPos: [number, number, number],
  projScale: number,
  errorThresholdPx: number
): ClusterDescriptor[] {
  const projectError = (sphere: BoundingSphere, error: number): number => {
    if (error <= 0) return 0;
    if (error >= ROOT_PARENT_ERROR * 0.5) return Infinity;
    const dx = sphere.cx - cameraPos[0];
    const dy = sphere.cy - cameraPos[1];
    const dz = sphere.cz - cameraPos[2];
    const dist = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz) - sphere.radius, 0.001);
    return (error / dist) * projScale;
  };

  const selected: ClusterDescriptor[] = [];
  for (const c of dag.clusters) {
    const eSelf = projectError(c.selfBound, c.selfError);
    const eParent = projectError(c.parentBound, c.parentError);
    if (eSelf <= errorThresholdPx && eParent > errorThresholdPx) {
      selected.push(c);
    }
  }
  return selected;
}
