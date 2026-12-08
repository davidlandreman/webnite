import { MeshoptSimplifier } from 'meshoptimizer';

export interface SimplifyGroupResult {
  /** Simplified triangle indices referencing global vertex IDs. */
  indices: Uint32Array;
  /** World-space absolute simplification error returned by meshoptimizer. */
  error: number;
}

/**
 * Simplify a merged cluster group using boundary-locked, attribute-preserving QEM
 * (meshoptimizer WASM) on a compacted local vertex subset for O(|group|) speed.
 *
 * Every vertex whose canonical position is shared with any external group at the
 * same LOD level is strictly locked (`vertexLock[v] = 1`), guaranteeing crack-free
 * transitions across all DAG cuts.
 */
export async function simplifyClusterGroup(
  groupGlobalIndices: Uint32Array,
  positions: Float32Array,
  normals: Float32Array,
  uvs: Float32Array,
  positionRemap: Uint32Array,
  lockedCanonicalPositions: Uint8Array,
  targetRatio = 0.5,
  normalWeight = 0.5,
  uvWeight = 1.0
): Promise<SimplifyGroupResult> {
  await MeshoptSimplifier.ready;

  const inputIndexCount = groupGlobalIndices.length;
  if (inputIndexCount <= 3) {
    return { indices: new Uint32Array(groupGlobalIndices), error: 0 };
  }

  // 1. Compact global vertices referenced by this group into a small local vertex buffer
  const globalToLocal = new Map<number, number>();
  const localToGlobal: number[] = [];
  const localIndices = new Uint32Array(inputIndexCount);

  for (let i = 0; i < inputIndexCount; i++) {
    const g = groupGlobalIndices[i];
    let l = globalToLocal.get(g);
    if (l === undefined) {
      l = localToGlobal.length;
      globalToLocal.set(g, l);
      localToGlobal.push(g);
    }
    localIndices[i] = l;
  }

  const localVertCount = localToGlobal.length;
  const localPositions = new Float32Array(localVertCount * 3);
  const localAttributes = new Float32Array(localVertCount * 5); // nx, ny, nz, u, v
  const vertexLock = new Uint8Array(localVertCount);

  for (let l = 0; l < localVertCount; l++) {
    const g = localToGlobal[l];
    // Use canonical welded position so float-jittered UV seams (e.g. sin(2*PI) = -2.4e-16)
    // share bit-identical coordinates inside meshoptimizer's topological welder.
    const canon = positionRemap[g];
    localPositions[l * 3] = positions[canon * 3];
    localPositions[l * 3 + 1] = positions[canon * 3 + 1];
    localPositions[l * 3 + 2] = positions[canon * 3 + 2];

    localAttributes[l * 5] = normals[g * 3];
    localAttributes[l * 5 + 1] = normals[g * 3 + 1];
    localAttributes[l * 5 + 2] = normals[g * 3 + 2];
    localAttributes[l * 5 + 3] = uvs[g * 2];
    localAttributes[l * 5 + 4] = uvs[g * 2 + 1];

    if (lockedCanonicalPositions[canon]) {
      vertexLock[l] = 1;
    }
  }

  // Target ~50% triangle count (must be a multiple of 3, at least 3)
  const targetTriCount = Math.max(1, Math.floor((inputIndexCount / 3) * targetRatio));
  const targetIndexCount = targetTriCount * 3;

  const attrWeights = [normalWeight, normalWeight, normalWeight, uvWeight, uvWeight];

  // Primary attribute-preserving simplification with strict inter-group boundary lock.
  // Note: We use explicit `vertexLock` (canonical-position welded across UV seams) rather
  // than 'LockBorder' so interior open borders of photogrammetry scans (e.g. cliff base skirts
  // or detached lichen patches) can simplify cleanly once completely inside a single group,
  // while inter-group boundaries remain 100% frozen and crack-free.
  let [simplifiedLocal, absError] = MeshoptSimplifier.simplifyWithAttributes(
    localIndices,
    localPositions,
    3,
    localAttributes,
    5,
    attrWeights,
    vertexLock,
    targetIndexCount,
    1e6, // allow full reduction to targetIndexCount and report true absolute error
    ['ErrorAbsolute', 'Regularize']
  );

  // Only fall back to 'Permissive' + 'Prune' when simplification truly stalls (>88% retained),
  // e.g. on heavily fragmented photogrammetry UV-island rocks, while STILL strictly preserving
  // locked inter-group boundary vertices (`vertexLock`).
  if (simplifiedLocal.length > Math.max(targetIndexCount * 1.5, inputIndexCount * 0.88)) {
    const [relaxedLocal, relaxedError] = MeshoptSimplifier.simplifyWithAttributes(
      localIndices,
      localPositions,
      3,
      localAttributes,
      5,
      [normalWeight * 0.1, normalWeight * 0.1, normalWeight * 0.1, uvWeight * 0.1, uvWeight * 0.1],
      vertexLock,
      targetIndexCount,
      1e6,
      ['ErrorAbsolute', 'Prune', 'Permissive']
    );
    if (relaxedLocal.length < simplifiedLocal.length && relaxedLocal.length >= 3) {
      simplifiedLocal = relaxedLocal;
      absError = Math.max(absError, relaxedError);
    }
  }

  // Guard against empty collapse on degenerate patches
  if (simplifiedLocal.length < 3) {
    return {
      indices: new Uint32Array(groupGlobalIndices),
      error: Math.max(absError, 0),
    };
  }

  // 2. Remap simplified local indices back to global vertex indices
  const simplifiedGlobal = new Uint32Array(simplifiedLocal.length);
  for (let i = 0; i < simplifiedLocal.length; i++) {
    simplifiedGlobal[i] = localToGlobal[simplifiedLocal[i]];
  }

  return {
    indices: simplifiedGlobal,
    error: Number.isFinite(absError) && absError >= 0 ? absError : 0,
  };
}
