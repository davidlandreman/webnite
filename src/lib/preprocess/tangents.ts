/**
 * Compute per-vertex orthonormalized tangent vectors (XYZW, with bitangent handedness in W)
 * using Eric Lengyel's standard tangent-space algorithm.
 */
export function computeVertexTangents(
  positions: Float32Array,
  normals: Float32Array,
  uvs: Float32Array,
  indices: Uint32Array
): Float32Array {
  const vertexCount = Math.floor(positions.length / 3);
  const tan1 = new Float32Array(vertexCount * 3);
  const tan2 = new Float32Array(vertexCount * 3);

  for (let i = 0; i < indices.length; i += 3) {
    const i0 = indices[i];
    const i1 = indices[i + 1];
    const i2 = indices[i + 2];

    const x1 = positions[i1 * 3] - positions[i0 * 3];
    const y1 = positions[i1 * 3 + 1] - positions[i0 * 3 + 1];
    const z1 = positions[i1 * 3 + 2] - positions[i0 * 3 + 2];

    const x2 = positions[i2 * 3] - positions[i0 * 3];
    const y2 = positions[i2 * 3 + 1] - positions[i0 * 3 + 1];
    const z2 = positions[i2 * 3 + 2] - positions[i0 * 3 + 2];

    const s1 = uvs[i1 * 2] - uvs[i0 * 2];
    const t1 = uvs[i1 * 2 + 1] - uvs[i0 * 2 + 1];
    const s2 = uvs[i2 * 2] - uvs[i0 * 2];
    const t2 = uvs[i2 * 2 + 1] - uvs[i0 * 2 + 1];

    const denom = s1 * t2 - s2 * t1;
    if (Math.abs(denom) < 1e-10) continue;
    const r = 1.0 / denom;

    const sdirX = (t2 * x1 - t1 * x2) * r;
    const sdirY = (t2 * y1 - t1 * y2) * r;
    const sdirZ = (t2 * z1 - t1 * z2) * r;

    const tdirX = (s1 * x2 - s2 * x1) * r;
    const tdirY = (s1 * y2 - s2 * y1) * r;
    const tdirZ = (s1 * z2 - s2 * z1) * r;

    for (const v of [i0, i1, i2]) {
      tan1[v * 3] += sdirX;
      tan1[v * 3 + 1] += sdirY;
      tan1[v * 3 + 2] += sdirZ;
      tan2[v * 3] += tdirX;
      tan2[v * 3 + 1] += tdirY;
      tan2[v * 3 + 2] += tdirZ;
    }
  }

  const tangents = new Float32Array(vertexCount * 4);
  for (let v = 0; v < vertexCount; v++) {
    const nx = normals[v * 3];
    const ny = normals[v * 3 + 1];
    const nz = normals[v * 3 + 2];

    const tx = tan1[v * 3];
    const ty = tan1[v * 3 + 1];
    const tz = tan1[v * 3 + 2];

    // Gram-Schmidt orthogonalize T against N
    const dotNT = nx * tx + ny * ty + nz * tz;
    let ox = tx - nx * dotNT;
    let oy = ty - ny * dotNT;
    let oz = tz - nz * dotNT;
    const len = Math.sqrt(ox * ox + oy * oy + oz * oz);

    if (len > 1e-8) {
      ox /= len;
      oy /= len;
      oz /= len;
      // Compute handedness: sign(dot(cross(N, T), B))
      const cx = ny * tz - nz * ty;
      const cy = nz * tx - nx * tz;
      const cz = nx * ty - ny * tx;
      const w = cx * tan2[v * 3] + cy * tan2[v * 3 + 1] + cz * tan2[v * 3 + 2] < 0 ? -1.0 : 1.0;

      tangents[v * 4] = ox;
      tangents[v * 4 + 1] = oy;
      tangents[v * 4 + 2] = oz;
      tangents[v * 4 + 3] = w;
    } else {
      // Degenerate UV fallback: pick any vector perpendicular to N
      let fx = 1;
      let fy = 0;
      let fz = 0;
      if (Math.abs(nx) > 0.9) {
        fx = 0;
        fy = 1;
        fz = 0;
      }
      const cx = ny * fz - nz * fy;
      const cy = nz * fx - nx * fz;
      const cz = nx * fy - ny * fx;
      const clen = Math.sqrt(cx * cx + cy * cy + cz * cz) || 1;
      tangents[v * 4] = cx / clen;
      tangents[v * 4 + 1] = cy / clen;
      tangents[v * 4 + 2] = cz / clen;
      tangents[v * 4 + 3] = 1.0;
    }
  }

  return tangents;
}

/**
 * Build a canonical position equivalence map welding duplicate vertices
 * (such as UV seam vertices or minor floating-point seam jitter like sin(2*PI) = -2.4e-16)
 * within `epsilon`.
 */
export function buildCanonicalPositionRemap(
  positions: Float32Array,
  epsilon: number
): Uint32Array {
  const vertexCount = Math.floor(positions.length / 3);
  const remap = new Uint32Array(vertexCount);
  const invEps = 1.0 / Math.max(epsilon, 1e-7);
  const buckets = new Map<string, number>();

  for (let v = 0; v < vertexCount; v++) {
    const qx = Math.round(positions[v * 3] * invEps);
    const qy = Math.round(positions[v * 3 + 1] * invEps);
    const qz = Math.round(positions[v * 3 + 2] * invEps);
    const key = `${qx},${qy},${qz}`;
    const existing = buckets.get(key);
    if (existing !== undefined) {
      remap[v] = existing;
    } else {
      buckets.set(key, v);
      remap[v] = v;
    }
  }

  return remap;
}
