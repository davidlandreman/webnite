import type { RawMeshData } from '../types.js';
import { computeVertexTangents } from './tangents.js';

export interface DisplacementMapData {
  /** Grayscale height values in [0, 1] (length = width * height). */
  data: Float32Array;
  width: number;
  height: number;
  /** World-space peak displacement amplitude. */
  scale: number;
  /** Mid-level height (default 0.5, i.e., values > 0.5 push outward, < 0.5 inward). */
  midLevel?: number;
}

/**
 * Midpoint 1-to-4 triangle subdivision with optional displacement-map relief baking.
 * Turns a medium/high-poly photogrammetry scan with a real scanned displacement map
 * into a true micro-polygon Nanite asset with authentic geometric silhouette detail.
 *
 * Preserves UV seams cleanly by splitting edges on `(v0, v1)` vertex index pairs
 * (while welding displacement heights smoothly using canonical normals).
 */
export async function subdivideAndDisplaceMesh(
  mesh: RawMeshData,
  subdivisions: number,
  displacement?: DisplacementMapData
): Promise<RawMeshData> {
  let positions = Array.from(mesh.positions);
  let normals = Array.from(mesh.normals);
  let uvs = Array.from(mesh.uvs);
  let indices = mesh.indices;

  for (let step = 0; step < subdivisions; step++) {
    const edgeMidpoints = new Map<bigint, number>();
    const nextIndices = new Uint32Array(indices.length * 4);

    const getMidpoint = (a: number, b: number): number => {
      const lo = a < b ? a : b;
      const hi = a < b ? b : a;
      const key = (BigInt(lo) << 32n) | BigInt(hi);
      const existing = edgeMidpoints.get(key);
      if (existing !== undefined) return existing;

      const idx = positions.length / 3;
      positions.push(
        (positions[a * 3] + positions[b * 3]) * 0.5,
        (positions[a * 3 + 1] + positions[b * 3 + 1]) * 0.5,
        (positions[a * 3 + 2] + positions[b * 3 + 2]) * 0.5
      );

      let nx = (normals[a * 3] + normals[b * 3]) * 0.5;
      let ny = (normals[a * 3 + 1] + normals[b * 3 + 1]) * 0.5;
      let nz = (normals[a * 3 + 2] + normals[b * 3 + 2]) * 0.5;
      const nLen = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
      normals.push(nx / nLen, ny / nLen, nz / nLen);

      uvs.push(
        (uvs[a * 2] + uvs[b * 2]) * 0.5,
        (uvs[a * 2 + 1] + uvs[b * 2 + 1]) * 0.5
      );

      edgeMidpoints.set(key, idx);
      return idx;
    };

    let out = 0;
    for (let t = 0; t < indices.length; t += 3) {
      const i0 = indices[t];
      const i1 = indices[t + 1];
      const i2 = indices[t + 2];

      const m01 = getMidpoint(i0, i1);
      const m12 = getMidpoint(i1, i2);
      const m20 = getMidpoint(i2, i0);

      nextIndices[out++] = i0;
      nextIndices[out++] = m01;
      nextIndices[out++] = m20;

      nextIndices[out++] = m01;
      nextIndices[out++] = i1;
      nextIndices[out++] = m12;

      nextIndices[out++] = m20;
      nextIndices[out++] = m12;
      nextIndices[out++] = i2;

      nextIndices[out++] = m01;
      nextIndices[out++] = m12;
      nextIndices[out++] = m20;
    }

    indices = nextIndices;
  }

  const posArr = new Float32Array(positions);
  let normArr: Float32Array = new Float32Array(normals);
  const uvArr = new Float32Array(uvs);
  const vertCount = posArr.length / 3;

  if (displacement && displacement.scale !== 0) {
    const { data, width, height, scale, midLevel = 0.5 } = displacement;

    // Group vertices sharing identical 3D positions (UV seams) so both sides of a UV seam
    // receive the EXACT same averaged displacement vector -> zero cracks along UV seams!
    const posBucket = new Map<string, number[]>();
    for (let v = 0; v < vertCount; v++) {
      const key = `${Math.round(posArr[v * 3] * 1e4)},${Math.round(posArr[v * 3 + 1] * 1e4)},${Math.round(posArr[v * 3 + 2] * 1e4)}`;
      let list = posBucket.get(key);
      if (!list) {
        list = [];
        posBucket.set(key, list);
      }
      list.push(v);
    }

    const sampleBilinear = (u: number, v: number): number => {
      const uu = ((u % 1) + 1) % 1;
      const vv = ((v % 1) + 1) % 1;
      const fx = uu * (width - 1);
      const fy = vv * (height - 1);
      const x0 = Math.floor(fx);
      const y0 = Math.floor(fy);
      const x1 = Math.min(x0 + 1, width - 1);
      const y1 = Math.min(y0 + 1, height - 1);
      const tx = fx - x0;
      const ty = fy - y0;
      const h00 = data[y0 * width + x0];
      const h10 = data[y0 * width + x1];
      const h01 = data[y1 * width + x0];
      const h11 = data[y1 * width + x1];
      return (h00 * (1 - tx) + h10 * tx) * (1 - ty) + (h01 * (1 - tx) + h11 * tx) * ty;
    };

    for (const group of posBucket.values()) {
      let avgNx = 0;
      let avgNy = 0;
      let avgNz = 0;
      let avgH = 0;
      for (const v of group) {
        avgNx += normArr[v * 3];
        avgNy += normArr[v * 3 + 1];
        avgNz += normArr[v * 3 + 2];
        avgH += sampleBilinear(uvArr[v * 2], uvArr[v * 2 + 1]);
      }
      avgH /= group.length;
      const nLen = Math.sqrt(avgNx * avgNx + avgNy * avgNy + avgNz * avgNz) || 1;
      const disp = (avgH - midLevel) * scale;
      const dx = (avgNx / nLen) * disp;
      const dy = (avgNy / nLen) * disp;
      const dz = (avgNz / nLen) * disp;

      for (const v of group) {
        posArr[v * 3] += dx;
        posArr[v * 3 + 1] += dy;
        posArr[v * 3 + 2] += dz;
      }
    }

    // Recompute smooth vertex normals after geometric displacement
    normArr = recomputeVertexNormals(posArr, indices);
  }

  const tangents = computeVertexTangents(posArr, normArr, uvArr, indices);

  return {
    positions: posArr,
    normals: normArr,
    uvs: uvArr,
    tangents,
    indices,
  };
}

function recomputeVertexNormals(positions: Float32Array, indices: Uint32Array): Float32Array {
  const vertCount = positions.length / 3;
  const out = new Float32Array(positions.length);

  for (let t = 0; t < indices.length; t += 3) {
    const i0 = indices[t];
    const i1 = indices[t + 1];
    const i2 = indices[t + 2];

    const e1x = positions[i1 * 3] - positions[i0 * 3];
    const e1y = positions[i1 * 3 + 1] - positions[i0 * 3 + 1];
    const e1z = positions[i1 * 3 + 2] - positions[i0 * 3 + 2];

    const e2x = positions[i2 * 3] - positions[i0 * 3];
    const e2y = positions[i2 * 3 + 1] - positions[i0 * 3 + 1];
    const e2z = positions[i2 * 3 + 2] - positions[i0 * 3 + 2];

    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;

    out[i0 * 3] += nx;
    out[i0 * 3 + 1] += ny;
    out[i0 * 3 + 2] += nz;
    out[i1 * 3] += nx;
    out[i1 * 3 + 1] += ny;
    out[i1 * 3 + 2] += nz;
    out[i2 * 3] += nx;
    out[i2 * 3 + 1] += ny;
    out[i2 * 3 + 2] += nz;
  }

  for (let v = 0; v < vertCount; v++) {
    const nx = out[v * 3];
    const ny = out[v * 3 + 1];
    const nz = out[v * 3 + 2];
    const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-12) {
      out[v * 3] = nx / len;
      out[v * 3 + 1] = ny / len;
      out[v * 3 + 2] = nz / len;
    } else {
      out[v * 3] = 0;
      out[v * 3 + 1] = 1;
      out[v * 3 + 2] = 0;
    }
  }
  return out;
}
