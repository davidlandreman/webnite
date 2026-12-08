import type { BoundingSphere } from '../types.js';

export interface GroupableCluster {
  indices: Uint32Array;
  bounds: BoundingSphere;
}

/**
 * Partition clusters at the current LOD level into balanced simplification groups
 * of ~`targetGroupSize` clusters (e.g. 4), maximizing internal shared canonical edges
 * between clusters in the same group so boundary locks don't impede simplification.
 *
 * Uses canonical position IDs (`positionRemap`) so UV seams are treated as connected edges.
 */
export function partitionClusterGroups(
  clusters: GroupableCluster[],
  positionRemap: Uint32Array,
  targetGroupSize = 4
): number[][] {
  const n = clusters.length;
  if (n === 0) return [];
  if (n <= targetGroupSize) {
    return [Array.from({ length: n }, (_, i) => i)];
  }

  // 1. Build canonical undirected edge -> list of incident clusters
  const edgeToClusters = new Map<bigint, number[]>();

  for (let c = 0; c < n; c++) {
    const idx = clusters[c].indices;
    const seenEdges = new Set<bigint>();
    for (let t = 0; t < idx.length; t += 3) {
      const a = positionRemap[idx[t]];
      const b = positionRemap[idx[t + 1]];
      const d = positionRemap[idx[t + 2]];

      addClusterEdge(a, b, c, seenEdges, edgeToClusters);
      addClusterEdge(b, d, c, seenEdges, edgeToClusters);
      addClusterEdge(d, a, c, seenEdges, edgeToClusters);
    }
  }

  // 2. Build weighted cluster adjacency graph: adj[c] = Map<neighborCluster, sharedEdgeCount>
  const adj: Array<Map<number, number>> = Array.from({ length: n }, () => new Map());
  const totalDegree = new Uint32Array(n);

  for (const list of edgeToClusters.values()) {
    if (list.length < 2) continue;
    for (let i = 0; i < list.length; i++) {
      for (let j = i + 1; j < list.length; j++) {
        const u = list[i];
        const v = list[j];
        if (u === v) continue;
        adj[u].set(v, (adj[u].get(v) ?? 0) + 1);
        adj[v].set(u, (adj[v].get(u) ?? 0) + 1);
        totalDegree[u]++;
        totalDegree[v]++;
      }
    }
  }

  // 3. Greedy heavy-edge graph partitioning (METIS-inspired local region growing)
  // Order seeds from lowest external degree to highest to avoid stranding perimeter clusters
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => {
    const degDiff = totalDegree[a] - totalDegree[b];
    if (degDiff !== 0) return degDiff;
    // Spatial tie-breaker along X+Y+Z
    const ba = clusters[a].bounds;
    const bb = clusters[b].bounds;
    return ba.cx + ba.cy + ba.cz - (bb.cx + bb.cy + bb.cz);
  });

  const assigned = new Uint8Array(n);
  const groups: number[][] = [];
  const maxGroupSize = Math.max(targetGroupSize + 2, 6);

  for (const seed of order) {
    if (assigned[seed]) continue;
    assigned[seed] = 1;
    const group = [seed];

    // Grow group up to targetGroupSize by adding the unassigned neighbor
    // with the highest total shared edges with the current group
    while (group.length < targetGroupSize) {
      let bestNeighbor = -1;
      let bestScore = -1;

      const candidateWeights = new Map<number, number>();
      for (const member of group) {
        for (const [nb, w] of adj[member]) {
          if (assigned[nb]) continue;
          candidateWeights.set(nb, (candidateWeights.get(nb) ?? 0) + w);
        }
      }

      for (const [cand, sharedW] of candidateWeights) {
        // Favor high shared edge count & lower total degree (keeps regions round)
        const score = sharedW * 100 - totalDegree[cand];
        if (score > bestScore) {
          bestScore = score;
          bestNeighbor = cand;
        }
      }

      if (bestNeighbor === -1) break;
      assigned[bestNeighbor] = 1;
      group.push(bestNeighbor);
    }

    groups.push(group);
  }

  // 4. Absorb singleton groups into their best-connected neighboring group if small enough
  // (avoids 1-cluster groups whose entire perimeter would be locked!)
  const clusterToGroup = new Int32Array(n).fill(-1);
  for (let g = 0; g < groups.length; g++) {
    for (const c of groups[g]) clusterToGroup[c] = g;
  }

  for (let g = 0; g < groups.length; g++) {
    if (groups[g].length !== 1) continue;
    const c = groups[g][0];
    let bestTargetGroup = -1;
    let bestWeight = 0;

    for (const [nb, w] of adj[c]) {
      const ng = clusterToGroup[nb];
      if (ng !== g && ng >= 0 && groups[ng].length < maxGroupSize && w > bestWeight) {
        bestWeight = w;
        bestTargetGroup = ng;
      }
    }

    if (bestTargetGroup >= 0) {
      groups[bestTargetGroup].push(c);
      clusterToGroup[c] = bestTargetGroup;
      groups[g] = [];
    }
  }

  const nonEmpty = groups.filter((g) => g.length > 0);

  // 5. Merge remaining disconnected singletons spatially (for multi-island meshes)
  const singletons: number[] = [];
  const multiGroups: number[][] = [];
  for (const g of nonEmpty) {
    if (g.length === 1) singletons.push(g[0]);
    else multiGroups.push(g);
  }

  if (singletons.length > 1) {
    // Sort singletons spatially along principal axis and pair into groups of targetGroupSize
    singletons.sort((a, b) => {
      const ba = clusters[a].bounds;
      const bb = clusters[b].bounds;
      return ba.cx - bb.cx || ba.cy - bb.cy || ba.cz - bb.cz;
    });
    for (let i = 0; i < singletons.length; i += targetGroupSize) {
      multiGroups.push(singletons.slice(i, i + targetGroupSize));
    }
  } else if (singletons.length === 1) {
    if (multiGroups.length > 0) {
      // Attach lone singleton to nearest group spatially
      const sBound = clusters[singletons[0]].bounds;
      let nearestIdx = 0;
      let nearestDist = Infinity;
      for (let i = 0; i < multiGroups.length; i++) {
        const b = clusters[multiGroups[i][0]].bounds;
        const dx = b.cx - sBound.cx;
        const dy = b.cy - sBound.cy;
        const dz = b.cz - sBound.cz;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < nearestDist) {
          nearestDist = d2;
          nearestIdx = i;
        }
      }
      multiGroups[nearestIdx].push(singletons[0]);
    } else {
      multiGroups.push(singletons);
    }
  }

  return multiGroups;
}

function addClusterEdge(
  a: number,
  b: number,
  clusterIdx: number,
  seenEdges: Set<bigint>,
  edgeToClusters: Map<bigint, number[]>
): void {
  if (a === b) return;
  const lo = a < b ? a : b;
  const hi = a < b ? b : a;
  const key = (BigInt(lo) << 32n) | BigInt(hi);
  if (seenEdges.has(key)) return;
  seenEdges.add(key);
  let list = edgeToClusters.get(key);
  if (!list) {
    list = [];
    edgeToClusters.set(key, list);
  }
  list.push(clusterIdx);
}
