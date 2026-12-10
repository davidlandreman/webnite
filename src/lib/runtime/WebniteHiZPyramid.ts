import * as THREE from 'three';
import { StorageBufferAttribute } from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  float,
  instanceIndex,
  int,
  ivec2,
  max,
  min,
  select,
  storage,
  textureLoad,
  uint,
  uniform,
} from 'three/tsl';

/** Base resolution of the conservative GPU Hi-Z depth pyramid (Mip 0). */
export const HIZ_BASE_WIDTH = 512;
export const HIZ_BASE_HEIGHT = 256;
/** Total mip levels from 512x256 (Mip 0) down to 1x1 (Mip 9). */
export const HIZ_MIP_COUNT = 10;

export const HIZ_MIP_WIDTHS: readonly number[] = Array.from({ length: HIZ_MIP_COUNT }, (_, m) =>
  Math.max(1, HIZ_BASE_WIDTH >> m)
);
export const HIZ_MIP_HEIGHTS: readonly number[] = Array.from({ length: HIZ_MIP_COUNT }, (_, m) =>
  Math.max(1, HIZ_BASE_HEIGHT >> m)
);

const _mipOffsets: number[] = [];
let _runningOffset = 0;
for (let m = 0; m < HIZ_MIP_COUNT; m++) {
  _mipOffsets.push(_runningOffset);
  _runningOffset += HIZ_MIP_WIDTHS[m] * HIZ_MIP_HEIGHTS[m];
}

/** Starting float index of each mip level inside the flattened Hi-Z storage buffer. */
export const HIZ_MIP_OFFSETS: readonly number[] = _mipOffsets;
/** Total float elements across all 10 Hi-Z mip levels (174,763 floats ≈ 682 KB). */
export const HIZ_TOTAL_FLOATS = _runningOffset;

const umin = (a: any, b: any): any => select(a.lessThan(b), a, b);
const umax = (a: any, b: any): any => select(a.greaterThan(b), a, b);

/**
 * Pure TSL helper: map integer Hi-Z mip index `[0..9]` to its flat base offset
 * inside the flattened `StorageBufferAttribute`.
 */
export function getHiZMipOffsetTSL(mip: any): any {
  let out: any = uint(HIZ_MIP_OFFSETS[HIZ_MIP_COUNT - 1]);
  for (let m = HIZ_MIP_COUNT - 2; m >= 0; m--) {
    out = select(mip.equal(uint(m)), uint(HIZ_MIP_OFFSETS[m]), out);
  }
  return out;
}

/**
 * GPU-driven conservative Hierarchical-Z (Hi-Z) Depth Pyramid for occlusion culling.
 *
 * Stores all 10 mip levels (`512×256` → `1×1`) in a single flattened `StorageBufferAttribute`
 * so compute shaders can sample arbitrary mip levels in 1 storage-buffer slot without relying
 * on multi-mip `StorageTexture` views.
 *
 * For standard WebGPU `[0..1]` depth (`0 = near, 1 = far`), each texel stores the **maximum**
 * (farthest) depth of all covered screen pixels so an object is only culled when its closest
 * point is strictly behind every pixel in its projected footprint. For reversed-Z depth
 * (`1 = near, 0 = far`), each texel stores the conservative **minimum**.
 */
export class WebniteHiZPyramid {
  public readonly hizBuffer: StorageBufferAttribute;

  public readonly uSrcWidth = uniform(1, 'uint');
  public readonly uSrcHeight = uniform(1, 'uint');
  public readonly uReversedDepth = uniform(0, 'uint');

  private readonly _mipReduceComputes: any[] = [];
  private _boundDepthTexture: THREE.DepthTexture | null = null;
  private _buildMip0Compute: any = null;

  constructor() {
    const initial = new Float32Array(HIZ_TOTAL_FLOATS);
    initial.fill(1.0);
    this.hizBuffer = new StorageBufferAttribute(initial, 1);

    const hizRW = storage(this.hizBuffer, 'float', HIZ_TOTAL_FLOATS);

    // Build mip levels 1..9 via exact 2×2 conservative reduction from previous level
    for (let m = 1; m < HIZ_MIP_COUNT; m++) {
      const dstW = HIZ_MIP_WIDTHS[m];
      const dstH = HIZ_MIP_HEIGHTS[m];
      const dstOff = HIZ_MIP_OFFSETS[m];
      const srcW = HIZ_MIP_WIDTHS[m - 1];
      const srcH = HIZ_MIP_HEIGHTS[m - 1];
      const srcOff = HIZ_MIP_OFFSETS[m - 1];
      const totalDst = dstW * dstH;

      const passCompute = Fn(() => {
        const idx = instanceIndex;
        If(idx.lessThan(uint(totalDst)), () => {
          const dx = idx.mod(uint(dstW));
          const dy = idx.div(uint(dstW));
          const sx0 = dx.mul(uint(2));
          const sy0 = dy.mul(uint(2));
          const sx1 = umin(sx0.add(uint(1)), uint(srcW - 1));
          const sy1 = umin(sy0.add(uint(1)), uint(srcH - 1));

          const row0 = uint(srcOff).add(sy0.mul(uint(srcW)));
          const row1 = uint(srcOff).add(sy1.mul(uint(srcW)));

          const d00 = hizRW.element(row0.add(sx0));
          const d10 = hizRW.element(row0.add(sx1));
          const d01 = hizRW.element(row1.add(sx0));
          const d11 = hizRW.element(row1.add(sx1));

          const maxD = max(max(d00, d10), max(d01, d11));
          const minD = min(min(d00, d10), min(d01, d11));
          const outD = select(this.uReversedDepth.equal(uint(1)), minD, maxD);
          hizRW.element(uint(dstOff).add(idx)).assign(outD);
        });
      })().compute(totalDst);

      this._mipReduceComputes.push(passCompute);
    }
  }

  /**
   * Bind (or update) the opaque scene `DepthTexture` feeding Mip 0 of the Hi-Z pyramid.
   * Recompiles the Mip-0 downsample kernel only when the texture instance changes.
   */
  public setDepthTexture(
    depthTexture: THREE.DepthTexture | null,
    srcWidth?: number,
    srcHeight?: number,
    reversedDepth = false
  ): void {
    this.uReversedDepth.value = reversedDepth ? 1 : 0;

    if (!depthTexture) {
      this._boundDepthTexture = null;
      this._buildMip0Compute = null;
      return;
    }

    const imgW = Number((depthTexture.image as { width?: number } | null)?.width ?? 0);
    const imgH = Number((depthTexture.image as { height?: number } | null)?.height ?? 0);
    const w = Math.max(1, Math.round(srcWidth ?? imgW));
    const h = Math.max(1, Math.round(srcHeight ?? imgH));
    this.uSrcWidth.value = w;
    this.uSrcHeight.value = h;

    if (depthTexture !== this._boundDepthTexture) {
      this._boundDepthTexture = depthTexture;
      this._buildMip0Compute = this._createMip0Compute(depthTexture);
    }
  }

  public get depthTexture(): THREE.DepthTexture | null {
    return this._boundDepthTexture;
  }

  /** Returns the ordered compute passes `[mip0, mip1, ..., mip9]`, or `null` if no depth source is bound. */
  public getBuildComputePasses(): readonly any[] | null {
    if (!this._buildMip0Compute) return null;
    return [this._buildMip0Compute, ...this._mipReduceComputes];
  }

  /** Returns prewarmable static mip-reduction compute passes (Mip 1..9). */
  public getPrewarmComputes(): readonly any[] {
    return this._buildMip0Compute
      ? [this._buildMip0Compute, ...this._mipReduceComputes]
      : this._mipReduceComputes;
  }

  private _createMip0Compute(depthTexture: THREE.DepthTexture): any {
    const hizOut = storage(this.hizBuffer, 'float', HIZ_TOTAL_FLOATS);
    const totalMip0 = HIZ_BASE_WIDTH * HIZ_BASE_HEIGHT;

    return Fn(() => {
      const idx = instanceIndex;
      If(idx.lessThan(uint(totalMip0)), () => {
        const hx = idx.mod(uint(HIZ_BASE_WIDTH));
        const hy = idx.div(uint(HIZ_BASE_WIDTH));

        const srcW = umax(this.uSrcWidth, uint(1));
        const srcH = umax(this.uSrcHeight, uint(1));
        const maxSrcX = srcW.sub(uint(1));
        const maxSrcY = srcH.sub(uint(1));

        // Exact conservative source texel footprint covered by Hi-Z texel (hx, hy)
        const x0 = hx.mul(srcW).div(uint(HIZ_BASE_WIDTH));
        const y0 = hy.mul(srcH).div(uint(HIZ_BASE_HEIGHT));
        const x1Ceil = hx
          .add(uint(1))
          .mul(srcW)
          .add(uint(HIZ_BASE_WIDTH - 1))
          .div(uint(HIZ_BASE_WIDTH));
        const y1Ceil = hy
          .add(uint(1))
          .mul(srcH)
          .add(uint(HIZ_BASE_HEIGHT - 1))
          .div(uint(HIZ_BASE_HEIGHT));
        const x1 = umin(umax(x1Ceil, x0.add(uint(1))), srcW);
        const y1 = umin(umax(y1Ceil, y0.add(uint(1))), srcH);

        const rawSpanX = umax(x1.sub(x0), uint(1));
        const rawSpanY = umax(y1.sub(y0), uint(1));
        const stepsX = umin(rawSpanX, uint(10));
        const stepsY = umin(rawSpanY, uint(10));
        const strideX = umax(rawSpanX.div(stepsX), uint(1));
        const strideY = umax(rawSpanY.div(stepsY), uint(1));

        const isRev = this.uReversedDepth.equal(uint(1));
        const acc = select(isRev, float(1.0), float(0.0)).toVar();

        Loop({ start: uint(0), end: stepsY, type: 'uint', condition: '<' }, ({ i: iy }: any) => {
          const py = umin(y0.add(iy.mul(strideY)), maxSrcY);
          Loop({ start: uint(0), end: stepsX, type: 'uint', condition: '<' }, ({ i: ix }: any) => {
            const px = umin(x0.add(ix.mul(strideX)), maxSrcX);
            const d = float(textureLoad(depthTexture, ivec2(int(px), int(py)), int(0)) as any);
            acc.assign(select(isRev, min(acc, d), max(acc, d)));
          });
        });

        // Also sample the exact bottom-right corner texel when strided (> 10px/cell on 8K screens)
        const dCorner = float(
          textureLoad(
            depthTexture,
            ivec2(int(umin(x1.sub(uint(1)), maxSrcX)), int(umin(y1.sub(uint(1)), maxSrcY))),
            int(0)
          ) as any
        );
        acc.assign(select(isRev, min(acc, dCorner), max(acc, dCorner)));

        hizOut.element(idx).assign(acc);
      });
    })().compute(totalMip0);
  }
}
