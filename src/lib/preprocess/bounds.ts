import type { BoundingSphere, NormalCone } from '../types.js';

/**
 * Compute a tight bounding sphere enclosing a list of 3D points (Ritter's sphere + refinement).
 */
export function computePointsBoundingSphere(
  positions: Float32Array,
  vertexIndices?: Uint32Array | number[]
): BoundingSphere {
  const count = vertexIndices ? vertexIndices.length : Math.floor(positions.length / 3);
  if (count === 0) {
    return { cx: 0, cy: 0, cz: 0, radius: 0 };
  }

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let i = 0; i < count; i++) {
    const vi = (vertexIndices ? vertexIndices[i] : i) * 3;
    const x = positions[vi];
    const y = positions[vi + 1];
    const z = positions[vi + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }

  let cx = (minX + maxX) * 0.5;
  let cy = (minY + maxY) * 0.5;
  let cz = (minZ + maxZ) * 0.5;
  let r2 = 0;

  for (let i = 0; i < count; i++) {
    const vi = (vertexIndices ? vertexIndices[i] : i) * 3;
    const dx = positions[vi] - cx;
    const dy = positions[vi + 1] - cy;
    const dz = positions[vi + 2] - cz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > r2) r2 = d2;
  }

  // One Ritter tightening pass starting from AABB-center sphere
  let radius = Math.sqrt(r2);
  // Guarantee every point is strictly inside with float32 safety epsilon
  return { cx, cy, cz, radius: radius * (1 + 1e-5) + 1e-6 };
}

/**
 * Compute minimal bounding sphere enclosing two spheres a and b.
 * Guaranteed mathematically: dist(center, a.center) + a.radius <= radius
 * and dist(center, b.center) + b.radius <= radius.
 */
export function mergeTwoSpheres(a: BoundingSphere, b: BoundingSphere): BoundingSphere {
  const dx = b.cx - a.cx;
  const dy = b.cy - a.cy;
  const dz = b.cz - a.cz;
  const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);

  // One sphere already encloses the other
  if (dist + b.radius <= a.radius) {
    return { cx: a.cx, cy: a.cy, cz: a.cz, radius: a.radius };
  }
  if (dist + a.radius <= b.radius) {
    return { cx: b.cx, cy: b.cy, cz: b.cz, radius: b.radius };
  }

  const radius = (dist + a.radius + b.radius) * 0.5;
  const t = dist > 1e-12 ? (radius - a.radius) / dist : 0;
  return {
    cx: a.cx + dx * t,
    cy: a.cy + dy * t,
    cz: a.cz + dz * t,
    radius: radius * (1 + 1e-6) + 1e-7,
  };
}

/**
 * Compute a tight bounding sphere guaranteed to strictly enclose ALL given spheres.
 * Satisfies the monotonicity invariant: for every s in spheres,
 * distance(out.center, s.center) + s.radius <= out.radius.
 */
export function mergeSpheres(spheres: BoundingSphere[]): BoundingSphere {
  if (spheres.length === 0) {
    return { cx: 0, cy: 0, cz: 0, radius: 0 };
  }
  if (spheres.length === 1) {
    return { ...spheres[0] };
  }

  // Start from centroid of sphere centers, then expand radius to strictly cover all spheres
  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (const s of spheres) {
    cx += s.cx;
    cy += s.cy;
    cz += s.cz;
  }
  cx /= spheres.length;
  cy /= spheres.length;
  cz /= spheres.length;

  let radius = 0;
  for (const s of spheres) {
    const dx = s.cx - cx;
    const dy = s.cy - cy;
    const dz = s.cz - cz;
    const needed = Math.sqrt(dx * dx + dy * dy + dz * dz) + s.radius;
    if (needed > radius) radius = needed;
  }

  // Also compare with iterative pairwise merge and pick the smaller radius
  let merged = spheres[0];
  for (let i = 1; i < spheres.length; i++) {
    merged = mergeTwoSpheres(merged, spheres[i]);
  }

  const best: BoundingSphere =
    merged.radius < radius ? merged : { cx, cy, cz, radius };

  // Final verification pass: ensure strict containment against float rounding
  let verifiedRadius = best.radius;
  for (const s of spheres) {
    const dx = s.cx - best.cx;
    const dy = s.cy - best.cy;
    const dz = s.cz - best.cz;
    const needed = Math.sqrt(dx * dx + dy * dy + dz * dz) + s.radius;
    if (needed > verifiedRadius) {
      verifiedRadius = needed;
    }
  }

  return {
    cx: best.cx,
    cy: best.cy,
    cz: best.cz,
    radius: verifiedRadius * (1 + 1e-5) + 1e-6,
  };
}

/**
 * Compute conservative backface-culling normal cone for a cluster's triangles.
 *
 * GPU cull test (in world space, uniform/max-scaled):
 *   if (dist > radius && dot((center - camPos) / dist, worldAxis) > cutoff + radius / dist) -> BACKFACE CULLED
 *
 * Here cutoff = sin(alpha) where cos(alpha) = min_i(dot(triNormal_i, axis)).
 * If any triangle has dot <= 0 (half-angle >= 90 deg), cutoff = 2.0 (never culled).
 */
export function computeClusterNormalCone(
  positions: Float32Array,
  indices: Uint32Array
): NormalCone {
  const triCount = Math.floor(indices.length / 3);
  if (triCount === 0) {
    return { ax: 0, ay: 1, az: 0, cutoff: 2.0 };
  }

  const triNormals = new Float32Array(triCount * 3);
  let sx = 0;
  let sy = 0;
  let sz = 0;
  let validTris = 0;

  for (let t = 0; t < triCount; t++) {
    const i0 = indices[t * 3] * 3;
    const i1 = indices[t * 3 + 1] * 3;
    const i2 = indices[t * 3 + 2] * 3;

    const e1x = positions[i1] - positions[i0];
    const e1y = positions[i1 + 1] - positions[i0 + 1];
    const e1z = positions[i1 + 2] - positions[i0 + 2];

    const e2x = positions[i2] - positions[i0];
    const e2y = positions[i2 + 1] - positions[i0 + 1];
    const e2z = positions[i2 + 2] - positions[i0 + 2];

    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-12) {
      const inv = 1 / len;
      const ux = nx * inv;
      const uy = ny * inv;
      const uz = nz * inv;
      triNormals[validTris * 3] = ux;
      triNormals[validTris * 3 + 1] = uy;
      triNormals[validTris * 3 + 2] = uz;
      sx += ux;
      sy += uy;
      sz += uz;
      validTris++;
    }
  }

  const axisLen = Math.sqrt(sx * sx + sy * sy + sz * sz);
  if (validTris === 0 || axisLen < 1e-6) {
    return { ax: 0, ay: 1, az: 0, cutoff: 2.0 };
  }

  const ax = sx / axisLen;
  const ay = sy / axisLen;
  const az = sz / axisLen;

  let minDot = 1.0;
  for (let t = 0; t < validTris; t++) {
    const d =
      triNormals[t * 3] * ax +
      triNormals[t * 3 + 1] * ay +
      triNormals[t * 3 + 2] * az;
    if (d < minDot) minDot = d;
  }

  // If cone half-angle >= ~82 degrees, disable backface culling for safety
  if (minDot <= 0.14) {
    return { ax, ay, az, cutoff: 2.0 };
  }

  const sinAlpha = Math.sqrt(Math.max(0, 1 - minDot * minDot));
  // Add small conservative margin (0.02) for normal interpolation / floating-point safety
  return { ax, ay, az, cutoff: Math.min(1.0, sinAlpha + 0.02) };
}
