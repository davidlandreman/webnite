export interface DynamicVertexPool {
  positions: number[];
  normals: number[];
  uvs: number[];
  tangents: number[];
  positionRemap: number[];
  vertexCount: number;
}

export interface SimplifyFoliageResult {
  indices: Uint32Array;
  error: number;
  keptComponents: number;
  totalComponents: number;
  areaScale: number;
}

interface LeafComponent {
  readonly triIndices: number[]; // triples of global vertex indices
  readonly uniqueVerts: number[];
  cx: number;
  cy: number;
  cz: number;
  area: number;
  radius: number;
  spatialKey: number;
}

/**
 * Stochastic Area-Preserving Foliage Simplifier for disconnected 3D leaf/twig geometry.
 *
 * Instead of running connected-surface edge collapse (which either stalls on tiny
 * disconnected leaves or deletes them and thins out the tree canopy with distance),
 * this extracts individual connected leaf components inside a cluster group,
 * spatially stratifies and drops ~(1 - keepRatio) of them, and scales the surviving
 * components around their centroids by `sqrt(totalArea / keptArea)` so total projected
 * canopy area, silhouette fullness, and color hold cleanly all the way to aerial zoom.
 */
export function simplifyFoliageGroup(
  groupGlobalIndices: Uint32Array,
  pool: DynamicVertexPool,
  keepRatio = 0.52,
  maxScalePerLevel = 1.48,
  levelSeed = 0
): SimplifyFoliageResult {
  const triCount = Math.floor(groupGlobalIndices.length / 3);
  if (triCount <= 2) {
    return {
      indices: new Uint32Array(groupGlobalIndices),
      error: 0,
      keptComponents: 1,
      totalComponents: 1,
      areaScale: 1,
    };
  }

  // 1. Extract connected components using union-find over canonical vertex positions
  const localCanonToIdx = new Map<number, number>();
  const triVertsCanon = new Int32Array(triCount * 3);
  for (let i = 0; i < triCount * 3; i++) {
    const gv = groupGlobalIndices[i];
    const canon = pool.positionRemap[gv] ?? gv;
    let id = localCanonToIdx.get(canon);
    if (id === undefined) {
      id = localCanonToIdx.size;
      localCanonToIdx.set(canon, id);
    }
    triVertsCanon[i] = id;
  }

  const numCanon = localCanonToIdx.size;
  const parent = new Int32Array(numCanon);
  for (let i = 0; i < numCanon; i++) parent[i] = i;

  const find = (x: number): number => {
    let r = x;
    while (parent[r] !== r) r = parent[r];
    let cur = x;
    while (cur !== r) {
      const next = parent[cur];
      parent[cur] = r;
      cur = next;
    }
    return r;
  };
  const union = (a: number, b: number): void => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[rb] = ra;
  };

  for (let t = 0; t < triCount; t++) {
    const a = triVertsCanon[t * 3];
    const b = triVertsCanon[t * 3 + 1];
    const c = triVertsCanon[t * 3 + 2];
    union(a, b);
    union(b, c);
  }

  // Group triangles by component root
  const compMap = new Map<number, number[]>();
  for (let t = 0; t < triCount; t++) {
    const root = find(triVertsCanon[t * 3]);
    let list = compMap.get(root);
    if (!list) {
      list = [];
      compMap.set(root, list);
    }
    list.push(
      groupGlobalIndices[t * 3],
      groupGlobalIndices[t * 3 + 1],
      groupGlobalIndices[t * 3 + 2]
    );
  }

  // 2. Measure each component's centroid, area, and radius
  const components: LeafComponent[] = [];
  let groupCx = 0;
  let groupCy = 0;
  let groupCz = 0;
  let totalArea = 0;

  for (const triIndices of compMap.values()) {
    const vertSet = new Set<number>();
    let area = 0;
    let wx = 0;
    let wy = 0;
    let wz = 0;

    for (let i = 0; i < triIndices.length; i += 3) {
      const ia = triIndices[i];
      const ib = triIndices[i + 1];
      const ic = triIndices[i + 2];
      vertSet.add(ia);
      vertSet.add(ib);
      vertSet.add(ic);

      const ax = pool.positions[ia * 3];
      const ay = pool.positions[ia * 3 + 1];
      const az = pool.positions[ia * 3 + 2];
      const bx = pool.positions[ib * 3];
      const by = pool.positions[ib * 3 + 1];
      const bz = pool.positions[ib * 3 + 2];
      const cx = pool.positions[ic * 3];
      const cy = pool.positions[ic * 3 + 1];
      const cz = pool.positions[ic * 3 + 2];

      const e1x = bx - ax;
      const e1y = by - ay;
      const e1z = bz - az;
      const e2x = cx - ax;
      const e2y = cy - ay;
      const e2z = cz - az;
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      const triArea = 0.5 * Math.hypot(nx, ny, nz);

      const tcx = (ax + bx + cx) / 3;
      const tcy = (ay + by + cy) / 3;
      const tcz = (az + bz + cz) / 3;
      area += triArea;
      wx += tcx * triArea;
      wy += tcy * triArea;
      wz += tcz * triArea;
    }

    const uniqueVerts = Array.from(vertSet);
    let ccx = 0;
    let ccy = 0;
    let ccz = 0;
    if (area > 1e-10) {
      ccx = wx / area;
      ccy = wy / area;
      ccz = wz / area;
    } else if (uniqueVerts.length > 0) {
      for (const v of uniqueVerts) {
        ccx += pool.positions[v * 3];
        ccy += pool.positions[v * 3 + 1];
        ccz += pool.positions[v * 3 + 2];
      }
      ccx /= uniqueVerts.length;
      ccy /= uniqueVerts.length;
      ccz /= uniqueVerts.length;
    }

    let maxR2 = 0;
    for (const v of uniqueVerts) {
      const dx = pool.positions[v * 3] - ccx;
      const dy = pool.positions[v * 3 + 1] - ccy;
      const dz = pool.positions[v * 3 + 2] - ccz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > maxR2) maxR2 = d2;
    }

    totalArea += area;
    groupCx += ccx * Math.max(area, 1e-6);
    groupCy += ccy * Math.max(area, 1e-6);
    groupCz += ccz * Math.max(area, 1e-6);

    components.push({
      triIndices,
      uniqueVerts,
      cx: ccx,
      cy: ccy,
      cz: ccz,
      area,
      radius: Math.sqrt(maxR2),
      spatialKey: 0,
    });
  }

  const totalComponents = components.length;
  if (totalComponents <= 1) {
    return {
      indices: new Uint32Array(groupGlobalIndices),
      error: 0,
      keptComponents: totalComponents,
      totalComponents,
      areaScale: 1,
    };
  }

  const denom = Math.max(totalArea, 1e-6);
  groupCx /= denom;
  groupCy /= denom;
  groupCz /= denom;

  // 3. Spatially stratify components along dominant PCA-like axis + deterministic spatial hash
  // so pruning removes leaves uniformly across the volume without creating bald spots.
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (const c of components) {
    if (c.cx < minX) minX = c.cx;
    if (c.cx > maxX) maxX = c.cx;
    if (c.cy < minY) minY = c.cy;
    if (c.cy > maxY) maxY = c.cy;
    if (c.cz < minZ) minZ = c.cz;
    if (c.cz > maxZ) maxZ = c.cz;
  }
  const spanX = Math.max(maxX - minX, 1e-4);
  const spanY = Math.max(maxY - minY, 1e-4);
  const spanZ = Math.max(maxZ - minZ, 1e-4);

  const expandBits10 = (v: number): number => {
    let x = Math.max(0, Math.min(1023, Math.floor(v)));
    x = (x | (x << 16)) & 0x030000ff;
    x = (x | (x << 8)) & 0x0300f00f;
    x = (x | (x << 4)) & 0x030c30c3;
    x = (x | (x << 2)) & 0x09249249;
    return x;
  };

  for (const c of components) {
    const qx = ((c.cx - minX) / spanX) * 1023;
    const qy = ((c.cy - minY) / spanY) * 1023;
    const qz = ((c.cz - minZ) / spanZ) * 1023;
    // Rotate bit interleaving by levelSeed so consecutive LOD levels prune orthogonally
    const m =
      levelSeed % 3 === 0
        ? (expandBits10(qx) << 2) | (expandBits10(qy) << 1) | expandBits10(qz)
        : levelSeed % 3 === 1
          ? (expandBits10(qy) << 2) | (expandBits10(qz) << 1) | expandBits10(qx)
          : (expandBits10(qz) << 2) | (expandBits10(qx) << 1) | expandBits10(qy);
    c.spatialKey = m;
  }
  components.sort((a, b) => a.spatialKey - b.spatialKey);

  // Stratified selection: keep ~keepRatio evenly along Morton space-filling curve
  const clampedKeep = Math.max(0.25, Math.min(0.85, keepRatio));
  const targetKeepCount = Math.max(1, Math.min(totalComponents - 1, Math.round(totalComponents * clampedKeep)));
  const kept: LeafComponent[] = [];
  let droppedRadiusSum = 0;
  let droppedCount = 0;

  let accum = 0;
  const step = targetKeepCount / totalComponents;
  for (let i = 0; i < totalComponents; i++) {
    const prev = Math.floor(accum);
    accum += step;
    const next = Math.floor(accum);
    if (next > prev && kept.length < targetKeepCount) {
      kept.push(components[i]);
    } else {
      droppedRadiusSum += components[i].radius;
      droppedCount++;
    }
  }
  if (kept.length === 0) {
    kept.push(components[0]);
  }

  let keptArea = 0;
  for (const c of kept) keptArea += c.area;

  // 4. Area-preserving scale factor: sqrt(totalArea / keptArea)
  const rawScale = keptArea > 1e-10 ? Math.sqrt(totalArea / keptArea) : 1.35;
  const areaScale = Math.max(1.05, Math.min(maxScalePerLevel, rawScale));

  // 5. Clone surviving components into DynamicVertexPool with area-preserving inflation
  // around each component centroid + gentle 6% pull toward group centroid to hold silhouette.
  const outIndices: number[] = [];
  const pullIn = 0.06;

  for (const c of kept) {
    const localMap = new Map<number, number>();
    const newCx = c.cx + (groupCx - c.cx) * pullIn;
    const newCy = c.cy + (groupCy - c.cy) * pullIn;
    const newCz = c.cz + (groupCz - c.cz) * pullIn;

    for (const oldV of c.uniqueVerts) {
      const newV = pool.vertexCount++;
      localMap.set(oldV, newV);

      const ox = pool.positions[oldV * 3];
      const oy = pool.positions[oldV * 3 + 1];
      const oz = pool.positions[oldV * 3 + 2];

      pool.positions.push(
        newCx + (ox - c.cx) * areaScale,
        newCy + (oy - c.cy) * areaScale,
        newCz + (oz - c.cz) * areaScale
      );
      pool.normals.push(
        pool.normals[oldV * 3],
        pool.normals[oldV * 3 + 1],
        pool.normals[oldV * 3 + 2]
      );
      pool.uvs.push(pool.uvs[oldV * 2], pool.uvs[oldV * 2 + 1]);
      pool.tangents.push(
        pool.tangents[oldV * 4],
        pool.tangents[oldV * 4 + 1],
        pool.tangents[oldV * 4 + 2],
        pool.tangents[oldV * 4 + 3]
      );
      // Newly cloned leaf component vertices stay connected inside this component
      pool.positionRemap.push(newV);
    }

    // Re-weld canonical positions strictly within this cloned component so the NEXT
    // LOD level still recognizes all triangles of this leaf blade as one component!
    const canonToNew = new Map<number, number>();
    for (const oldV of c.uniqueVerts) {
      const oldCanon = pool.positionRemap[oldV] ?? oldV;
      const mapped = localMap.get(oldV)!;
      let newCanon = canonToNew.get(oldCanon);
      if (newCanon === undefined) {
        newCanon = mapped;
        canonToNew.set(oldCanon, newCanon);
      }
      pool.positionRemap[mapped] = newCanon;
    }

    for (let i = 0; i < c.triIndices.length; i++) {
      outIndices.push(localMap.get(c.triIndices[i])!);
    }
  }

  const avgDroppedRadius = droppedCount > 0 ? droppedRadiusSum / droppedCount : 0.05;
  const approxError = Math.max(avgDroppedRadius * 0.45 * areaScale, 1e-4);

  return {
    indices: new Uint32Array(outIndices),
    error: approxError,
    keptComponents: kept.length,
    totalComponents,
    areaScale,
  };
}
