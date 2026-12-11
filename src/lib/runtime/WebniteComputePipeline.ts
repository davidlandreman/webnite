import * as THREE from 'three';
import { IndirectStorageBufferAttribute, StorageBufferAttribute } from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  atomicAdd,
  atomicLoad,
  atomicStore,
  ceil,
  clamp,
  dot,
  float,
  floor,
  instanceIndex,
  length,
  log2,
  max,
  min,
  normalize,
  pow,
  select,
  storage,
  uint,
  uniform,
  uvec2,
  vec4,
} from 'three/tsl';
import {
  BUDGET_HISTOGRAM_BINS,
  HISTOGRAM_MIN_ERROR,
  MAX_CLUSTER_TRIANGLES,
} from '../types.js';
import {
  SOLVER_LOG_MIN,
  SOLVER_LOG_RANGE,
  SOLVER_MAX_ERROR,
  SOLVER_NUM_LOG_STEPS,
} from './WebniteBudgetController.js';
import { CLUSTER_VEC4_STRIDE } from './WebniteGeometry.js';
import type { WebniteGeometry } from './WebniteGeometry.js';
import {
  HIZ_BASE_HEIGHT,
  HIZ_BASE_WIDTH,
  HIZ_MIP_COUNT,
  HIZ_MIP_HEIGHTS,
  HIZ_MIP_WIDTHS,
  HIZ_TOTAL_FLOATS,
  WebniteHiZPyramid,
  getHiZMipOffsetTSL,
} from './WebniteHiZPyramid.js';
import { INSTANCE_VEC4_STRIDE } from './WebniteMaterial.js';

const TOTAL_HISTOGRAM_UINTS = BUDGET_HISTOGRAM_BINS * 2; // [0..127] addTris, [128..255] subTris
export const GLOBAL_STATS_UINTS = 6; // [renderedClusters, renderedTriangles, culledFrustum, culledBackface, culledOcclusion, culledSmallFeature]

/**
 * Shared global GPU state for the 3-pass Webnite compute pipeline across all
 * asset batches in a scene. Every compute stage stays <= 6 storage buffers
 * (well under WebGPU's 8-storage-buffer-per-stage default limit).
 */
export class WebniteGlobalComputeState {
  /** Combined atomic histogram: [0..127] = addTris, [128..255] = subTris. */
  public readonly histogramBuffer: StorageBufferAttribute;
  /** [renderedClusters, renderedTriangles, culledFrustum, culledBackface, culledOcclusion, culledSmallFeature] */
  public readonly globalStatsBuffer: StorageBufferAttribute;
  /** [resolvedThresholdPx, 0, 0, 0] */
  public readonly budgetResultFloatBuffer: StorageBufferAttribute;
  /** [chosenBin, predictedTriangles, lod0VisibleTriangles, coarsestTriangles] */
  public readonly budgetResultUintBuffer: StorageBufferAttribute;
  /** Conservative 10-mip GPU Hi-Z max-depth pyramid for previous-frame occlusion culling. */
  public readonly hizPyramid: WebniteHiZPyramid;

  // Shared camera & frustum uniforms
  public readonly uCameraPos = uniform(new THREE.Vector3());
  public readonly uProjScale = uniform(800.0);
  public readonly uFrustumPlanes = [
    uniform(new THREE.Vector4(0, 0, 1, 1e6)),
    uniform(new THREE.Vector4(0, 0, 1, 1e6)),
    uniform(new THREE.Vector4(0, 0, 1, 1e6)),
    uniform(new THREE.Vector4(0, 0, 1, 1e6)),
    uniform(new THREE.Vector4(0, 0, 1, 1e6)),
    uniform(new THREE.Vector4(0, 0, 1, 1e6)),
  ];

  // Previous-frame Hi-Z occlusion reprojection uniforms
  public readonly uPrevViewProj = uniform(new THREE.Matrix4());
  public readonly uPrevCameraPos = uniform(new THREE.Vector3());
  /** (abs(proj[0]) * 0.5, abs(proj[5]) * 0.5) mapping world radius / clipW -> conservative UV half-extent. */
  public readonly uPrevProjScaleUV = uniform(new THREE.Vector2(0.5, 0.5));
  public readonly uHizDepthBias = uniform(0.0003);
  public readonly uReversedDepth = uniform(0, 'uint');

  // Budget & culling controls
  public readonly uTriangleBudget = uniform(250_000, 'uint');
  public readonly uMinErrorBin = uniform(0, 'uint');
  public readonly uBudgetMode = uniform(0, 'uint'); // 0 = budget/adaptive, 1 = fixed-error
  public readonly uFixedErrorPx = uniform(1.0);
  public readonly uEnableFrustumCull = uniform(1, 'uint');
  public readonly uEnableBackfaceCull = uniform(1, 'uint');
  public readonly uEnableOcclusionCull = uniform(0, 'uint');
  /** Whole-instance projected screen diameter below which tiny distant objects are culled (0 = disabled). */
  public readonly uMinScreenSizePx = uniform(0.0);
  /**
   * World-space radius (meters) around the camera within which shadow-casting batches bypass
   * main-camera frustum, normal-cone backface, and Hi-Z occlusion culling so nearby off-screen
   * objects still cast solid, flicker-free shadows into the viewport (0 = disabled).
   */
  public readonly uShadowGuardRadius = uniform(0.0);

  // Shared compute nodes
  public readonly resetGlobalCompute: any;
  public readonly solveBudgetCompute: any;

  constructor() {
    this.histogramBuffer = new StorageBufferAttribute(new Uint32Array(TOTAL_HISTOGRAM_UINTS), 1);
    this.globalStatsBuffer = new StorageBufferAttribute(new Uint32Array(GLOBAL_STATS_UINTS), 1);
    this.budgetResultFloatBuffer = new StorageBufferAttribute(new Float32Array(4), 1);
    this.budgetResultUintBuffer = new StorageBufferAttribute(new Uint32Array(4), 1);
    this.hizPyramid = new WebniteHiZPyramid();

    const histAtomic = storage(this.histogramBuffer, 'uint', TOTAL_HISTOGRAM_UINTS).toAtomic();
    const statsAtomic = storage(this.globalStatsBuffer, 'uint', GLOBAL_STATS_UINTS).toAtomic();
    const budgetResFloat = storage(this.budgetResultFloatBuffer, 'float', 4);
    const budgetResUint = storage(this.budgetResultUintBuffer, 'uint', 4);

    // Pass 0a (2 storage buffers): Reset 256-uint histogram + 6 global stat counters
    this.resetGlobalCompute = Fn(() => {
      const idx = instanceIndex;
      If(idx.lessThan(uint(TOTAL_HISTOGRAM_UINTS)), () => {
        atomicStore(histAtomic.element(idx), uint(0));
      });
      If(idx.lessThan(uint(GLOBAL_STATS_UINTS)), () => {
        atomicStore(statsAtomic.element(idx), uint(0));
      });
    })().compute(TOTAL_HISTOGRAM_UINTS);

    // Pass 2 (3 storage buffers): Single-thread exact prefix-sum complexity budget solver on GPU
    this.solveBudgetCompute = Fn(() => {
      const running = uint(0).toVar();
      const lod0Tris = uint(0).toVar();
      const chosenBin = uint(BUDGET_HISTOGRAM_BINS - 1).toVar();
      const chosenTris = uint(0).toVar();
      const found = uint(0).toVar();

      Loop(BUDGET_HISTOGRAM_BINS, ({ i }) => {
        const k = uint(i);
        const addVal = atomicLoad(histAtomic.element(k));
        const subVal = atomicLoad(histAtomic.element(k.add(uint(BUDGET_HISTOGRAM_BINS))));
        running.assign(running.add(addVal).sub(subVal));

        If(k.equal(uint(0)), () => {
          lod0Tris.assign(running);
        });

        If(
          found
            .equal(uint(0))
            .and(k.greaterThanEqual(this.uMinErrorBin))
            .and(running.lessThanEqual(this.uTriangleBudget)),
          () => {
            chosenBin.assign(k);
            chosenTris.assign(running);
            found.assign(uint(1));
          }
        );
      });

      If(found.equal(uint(0)), () => {
        chosenTris.assign(running);
      });

      const logExp = float(SOLVER_LOG_MIN).add(
        float(chosenBin.sub(uint(1)))
          .div(float(SOLVER_NUM_LOG_STEPS))
          .mul(float(SOLVER_LOG_RANGE))
      );
      const binErr = select(chosenBin.equal(uint(0)), float(0.0), pow(float(2.0), logExp));
      const resolvedThreshold = select(
        this.uBudgetMode.equal(uint(1)),
        this.uFixedErrorPx,
        binErr
      );

      budgetResFloat.element(0).assign(resolvedThreshold);
      budgetResUint.element(0).assign(chosenBin);
      budgetResUint.element(1).assign(chosenTris);
      budgetResUint.element(2).assign(lod0Tris);
      budgetResUint.element(3).assign(running);
    })().compute(1);
  }
}

export interface AssetBatchComputeKernels {
  indirectDrawBuffer: IndirectStorageBufferAttribute;
  visibleClustersBuffer: StorageBufferAttribute;
  maxVisibleClusters: number;
  resetBatchCompute: any;
  histogramPassCompute: any;
  selectPassCompute: any;
  uActiveWorkItems: ReturnType<typeof uniform>;
}

/** TSL helper: map finite projected pixel error to histogram bin [0..127]. */
const errorToBinTSL = Fn(([errPx]: [any]) => {
  const outBin = uint(0).toVar();
  If(errPx.greaterThanEqual(float(SOLVER_MAX_ERROR)), () => {
    outBin.assign(uint(BUDGET_HISTOGRAM_BINS - 1));
  }).ElseIf(errPx.greaterThan(float(0.0)), () => {
    const clamped = max(errPx, float(HISTOGRAM_MIN_ERROR));
    const t = log2(clamped)
      .sub(float(SOLVER_LOG_MIN))
      .div(float(SOLVER_LOG_RANGE))
      .mul(float(SOLVER_NUM_LOG_STEPS));
    const b = clamp(ceil(t).add(float(1.0)), float(1.0), float(BUDGET_HISTOGRAM_BINS - 1));
    outBin.assign(uint(b));
  });
  return outBin;
});

export interface AssetBatchComputeOptions {
  /** Skip GPU normal-cone backface cluster culling when the batch renders double-sided geometry. */
  readonly doubleSided?: boolean;
  /** True when this batch casts shadows into the scene shadow map (enables near-camera shadow guard). */
  readonly castShadow?: boolean;
}

/**
 * Create per-batch GPU compute kernels for a WebniteGeometry + packed instance pool.
 *  - Pass 0b: 1 storage buffer
 *  - Pass 1 (Histogram): 4 storage buffers
 *  - Pass 3 (Select & Compact): 6 storage buffers
 */
export function createAssetBatchComputeKernels(
  globalState: WebniteGlobalComputeState,
  geometry: WebniteGeometry,
  instanceBuffer: StorageBufferAttribute,
  maxInstances: number,
  options: AssetBatchComputeOptions = {}
): AssetBatchComputeKernels {
  const skipBackfaceCull = options.doubleSided === true;
  const isShadowCaster = options.castShadow === true;
  const clusterCount = geometry.clusterCount;
  const maxWorkItems = Math.max(1, maxInstances * clusterCount);
  const maxVisibleClusters = Math.min(maxWorkItems, 262_144);

  const indirectDrawBuffer = new IndirectStorageBufferAttribute(
    new Uint32Array([MAX_CLUSTER_TRIANGLES * 3, 0, 0, 0]),
    1
  );
  const visibleClustersBuffer = new StorageBufferAttribute(
    new Uint32Array(maxVisibleClusters * 2),
    2
  );

  const uActiveWorkItems = uniform(maxWorkItems, 'uint');
  const uBatchBounds = uniform(
    new THREE.Vector4(
      geometry.bounds.cx,
      geometry.bounds.cy,
      geometry.bounds.cz,
      Math.max(0.01, geometry.bounds.radius)
    )
  );

  // Packed read-only storage nodes (1 for clusters + 1 for instances + 1 for Hi-Z!)
  const clusterPoolNode = storage(
    geometry.clusterFloatBuffer,
    'vec4',
    clusterCount * CLUSTER_VEC4_STRIDE
  ).toReadOnly();
  const instancePoolNode = storage(
    instanceBuffer,
    'vec4',
    maxInstances * INSTANCE_VEC4_STRIDE
  ).toReadOnly();
  const hizRO = storage(
    globalState.hizPyramid.hizBuffer,
    'float',
    HIZ_TOTAL_FLOATS
  ).toReadOnly();

  // Atomic & output nodes
  const indirectAtomic = storage(indirectDrawBuffer, 'uint', 4).toAtomic();
  const visibleOutNode = storage(visibleClustersBuffer, 'uvec2', maxVisibleClusters);
  const histAtomic = storage(
    globalState.histogramBuffer,
    'uint',
    TOTAL_HISTOGRAM_UINTS
  ).toAtomic();
  const statsAtomic = storage(
    globalState.globalStatsBuffer,
    'uint',
    GLOBAL_STATS_UINTS
  ).toAtomic();
  const budgetResUintRO = storage(globalState.budgetResultUintBuffer, 'uint', 4).toReadOnly();

  const getMipWidth = (mip: any) => {
    let w: any = uint(HIZ_MIP_WIDTHS[HIZ_MIP_COUNT - 1]);
    for (let m = HIZ_MIP_COUNT - 2; m >= 0; m--) {
      w = select(mip.equal(uint(m)), uint(HIZ_MIP_WIDTHS[m]), w);
    }
    return w;
  };
  const getMipHeight = (mip: any) => {
    let h: any = uint(HIZ_MIP_HEIGHTS[HIZ_MIP_COUNT - 1]);
    for (let m = HIZ_MIP_COUNT - 2; m >= 0; m--) {
      h = select(mip.equal(uint(m)), uint(HIZ_MIP_HEIGHTS[m]), h);
    }
    return h;
  };

  const transformPoint = (mBase: any, p: any) => {
    const c0 = instancePoolNode.element(mBase).xyz;
    const c1 = instancePoolNode.element(mBase.add(uint(1))).xyz;
    const c2 = instancePoolNode.element(mBase.add(uint(2))).xyz;
    const c3 = instancePoolNode.element(mBase.add(uint(3))).xyz;
    return c0.mul(p.x).add(c1.mul(p.y)).add(c2.mul(p.z)).add(c3);
  };

  const transformNormalDir = (mBase: any, n: any) => {
    const c0 = normalize(instancePoolNode.element(mBase).xyz);
    const c1 = normalize(instancePoolNode.element(mBase.add(uint(1))).xyz);
    const c2 = normalize(instancePoolNode.element(mBase.add(uint(2))).xyz);
    return normalize(c0.mul(n.x).add(c1.mul(n.y)).add(c2.mul(n.z)));
  };

  const evaluateVisibility = (
    mBase: any,
    cBase: any,
    instScale: any,
    importance: any,
    recordStats: boolean
  ) => {
    const survived = uint(1).toVar();

    // 0. Whole-instance small-feature / sub-pixel culling (culls distant microscopic props/trim
    //    before they can force a minimum root-cluster floor across huge cities!)
    If(globalState.uMinScreenSizePx.greaterThan(float(0.0)), () => {
      const instWC = transformPoint(mBase, uBatchBounds.xyz);
      const instWR = float(uBatchBounds.w).mul(float(instScale));
      const instDist = max(length(instWC.sub(globalState.uCameraPos)).sub(instWR), float(0.001));
      const instScreenDiamPx = instWR
        .mul(float(2.0))
        .div(instDist)
        .mul(globalState.uProjScale)
        .mul(float(importance));
      If(instScreenDiamPx.lessThan(globalState.uMinScreenSizePx), () => {
        survived.assign(uint(0));
        if (recordStats) {
          atomicAdd(statsAtomic.element(5), uint(1));
        }
      });
    });

    const tightB = clusterPoolNode.element(cBase); // [0] bounds
    const wCenter = transformPoint(mBase, tightB.xyz);
    const wRadius = float(tightB.w).mul(float(instScale));

    // Near-camera shadow caster guard: keep shadow-casting clusters within `uShadowGuardRadius`
    // of the camera alive regardless of main-camera frustum, backface cone, or Hi-Z occlusion
    // so nearby off-screen objects cast solid, flicker-free shadows into the camera view!
    const inShadowGuard = uint(0).toVar();
    if (isShadowCaster) {
      If(survived.equal(uint(1)).and(globalState.uShadowGuardRadius.greaterThan(float(0.0))), () => {
        const distToCam = max(length(wCenter.sub(globalState.uCameraPos)).sub(wRadius), float(0.0));
        If(distToCam.lessThan(globalState.uShadowGuardRadius), () => {
          inShadowGuard.assign(uint(1));
        });
      });
    }

    // 1. Frustum sphere test against 6 world-space frustum planes
    If(
      survived
        .equal(uint(1))
        .and(inShadowGuard.equal(uint(0)))
        .and(globalState.uEnableFrustumCull.equal(uint(1))),
      () => {
      const outside = uint(0).toVar();
      for (let p = 0; p < 6; p++) {
        const plane = globalState.uFrustumPlanes[p];
        const signedDist = dot(plane.xyz, wCenter).add(plane.w);
        If(signedDist.lessThan(wRadius.negate()), () => {
          outside.assign(uint(1));
        });
      }
      If(outside.equal(uint(1)), () => {
        survived.assign(uint(0));
        if (recordStats) {
          atomicAdd(statsAtomic.element(2), uint(1));
        }
      });
    });

    // 2. Conservative normal-cone backface cluster culling (skipped for double-sided batches)
    if (!skipBackfaceCull) {
      If(
        survived
          .equal(uint(1))
          .and(inShadowGuard.equal(uint(0)))
          .and(globalState.uEnableBackfaceCull.equal(uint(1))),
        () => {
        const cone = clusterPoolNode.element(cBase.add(uint(3))); // [3] cone
        const cutoff = float(cone.w);
        If(cutoff.lessThan(float(1.5)), () => {
          const toCenter = wCenter.sub(globalState.uCameraPos);
          const dist = length(toCenter);
          If(dist.greaterThan(wRadius), () => {
            const wAxis = transformNormalDir(mBase, cone.xyz);
            const dir = toCenter.div(dist);
            const threshold = cutoff.add(wRadius.div(dist));
            If(dot(dir, wAxis).greaterThan(threshold), () => {
              survived.assign(uint(0));
              if (recordStats) {
                atomicAdd(statsAtomic.element(3), uint(1));
              }
            });
          });
        });
      });
    }

    // 3. Conservative GPU Hi-Z Depth-Pyramid Occlusion Culling (reprojected into previous frame)
    //    Uses a tight <= 4x4 texel footprint at `mip = max(0, ceil(log2(span)) - 2)` so hidden
    //    objects behind 2-3 story buildings never bleed up into sky texels!
    If(
      survived
        .equal(uint(1))
        .and(inShadowGuard.equal(uint(0)))
        .and(globalState.uEnableOcclusionCull.equal(uint(1))),
      () => {
      const toSphere = wCenter.sub(globalState.uPrevCameraPos);
      const distPrev = length(toSphere);
      const safeR = wRadius.mul(float(1.05));

      If(distPrev.greaterThan(safeR.mul(float(1.12))), () => {
        const dirToSphere = toSphere.div(distPrev);
        const nearPt = wCenter.sub(dirToSphere.mul(safeR));
        const clipNear = globalState.uPrevViewProj.mul(vec4(nearPt, float(1.0)));
        const clipCenter = globalState.uPrevViewProj.mul(vec4(wCenter, float(1.0)));

        If(clipNear.w.greaterThan(float(0.05)).and(clipCenter.w.greaterThan(float(0.05))), () => {
          const sphereMinZ = clipNear.z.div(clipNear.w);
          If(sphereMinZ.greaterThan(float(0.0)).and(sphereMinZ.lessThan(float(1.0))), () => {
            // Exact WebGPU / Three.js getScreenPosition UV convention: uv.y = 0 at top, 1 at bottom
            const centerUvX = clipCenter.x.div(clipCenter.w).mul(float(0.5)).add(float(0.5));
            const centerUvY = float(0.5).sub(clipCenter.y.div(clipCenter.w).mul(float(0.5)));
            const uvHalfX = safeR.mul(globalState.uPrevProjScaleUV.x).div(clipNear.w);
            const uvHalfY = safeR.mul(globalState.uPrevProjScaleUV.y).div(clipNear.w);

            const minU = centerUvX.sub(uvHalfX);
            const maxU = centerUvX.add(uvHalfX);
            const minV = centerUvY.sub(uvHalfY);
            const maxV = centerUvY.add(uvHalfY);

            // Never occlusion-cull spheres partially outside the previous frame's viewport (zero pan pop-in!)
            const fullyInPrevScreen = minU
              .greaterThanEqual(float(0.0))
              .and(maxU.lessThanEqual(float(1.0)))
              .and(minV.greaterThanEqual(float(0.0)))
              .and(maxV.lessThanEqual(float(1.0)));

            If(fullyInPrevScreen, () => {
              const spanTexels = max(
                maxU.sub(minU).mul(float(HIZ_BASE_WIDTH)),
                maxV.sub(minV).mul(float(HIZ_BASE_HEIGHT))
              );
              // Drop 2 mip levels below full-span cell size so the rect spans <= 4x4 tight texels
              const mip = uint(
                clamp(
                  ceil(log2(max(spanTexels, float(1.0)))).sub(float(2.0)),
                  float(0.0),
                  float(HIZ_MIP_COUNT - 1)
                )
              );
              const mipW = getMipWidth(mip);
              const mipH = getMipHeight(mip);
              const mipOff = getHiZMipOffsetTSL(mip);

              const fW = float(mipW);
              const fH = float(mipH);
              const maxX = fW.sub(float(1.0));
              const maxY = fH.sub(float(1.0));

              const x0 = uint(clamp(floor(minU.mul(fW)), float(0.0), maxX));
              const x1 = uint(clamp(floor(maxU.mul(fW)), float(0.0), maxX));
              const y0 = uint(clamp(floor(minV.mul(fH)), float(0.0), maxY));
              const y1 = uint(clamp(floor(maxV.mul(fH)), float(0.0), maxY));

              const isRev = globalState.uReversedDepth.equal(uint(1));
              const hizFarZ = select(isRev, float(1.0), float(0.0)).toVar();
              const countX = x1.sub(x0).add(uint(1));
              const countY = y1.sub(y0).add(uint(1));
              const stepsX = select(countX.lessThan(uint(5)), countX, uint(5));
              const stepsY = select(countY.lessThan(uint(5)), countY, uint(5));

              Loop({ start: uint(0), end: stepsY, type: 'uint', condition: '<' }, ({ i: iy }: any) => {
                const rowBase = mipOff.add(y0.add(iy).mul(mipW));
                Loop({ start: uint(0), end: stepsX, type: 'uint', condition: '<' }, ({ i: ix }: any) => {
                  const d = hizRO.element(rowBase.add(x0.add(ix)));
                  hizFarZ.assign(select(isRev, min(hizFarZ, d), max(hizFarZ, d)));
                });
              });

              const occluded = select(
                isRev,
                sphereMinZ.lessThan(hizFarZ.sub(globalState.uHizDepthBias)),
                sphereMinZ.greaterThan(hizFarZ.add(globalState.uHizDepthBias))
              );

              If(occluded, () => {
                survived.assign(uint(0));
                if (recordStats) {
                  atomicAdd(statsAtomic.element(4), uint(1));
                }
              });
            });
          });
        });
      });
    });

    return survived;
  };

  const computeProjectedErrors = (
    mBase: any,
    cBase: any,
    instScale: any,
    importance: any
  ) => {
    const errMeta = clusterPoolNode.element(cBase.add(uint(4))); // [4] errors + triCount
    const rawSelfErr = float(errMeta.x);
    const rawParentErr = float(errMeta.y);
    const triCount = uint(errMeta.z);
    const isRoot = rawParentErr.greaterThanEqual(float(1e20));
    const fScale = float(instScale);
    const fImp = float(importance);

    const selfB = clusterPoolNode.element(cBase.add(uint(1))); // [1] selfBound
    const selfWC = transformPoint(mBase, selfB.xyz);
    const selfWR = float(selfB.w).mul(fScale);
    const selfDist = max(length(selfWC.sub(globalState.uCameraPos)).sub(selfWR), float(0.001));
    const eSelf = float(
      select(
        rawSelfErr.lessThanEqual(float(0.0)),
        float(0.0),
        rawSelfErr.mul(fScale).mul(fImp).div(selfDist).mul(globalState.uProjScale)
      )
    );

    const parentB = clusterPoolNode.element(cBase.add(uint(2))); // [2] parentBound
    const parentWC = transformPoint(mBase, parentB.xyz);
    const parentWR = float(parentB.w).mul(fScale);
    const parentDist = max(
      length(parentWC.sub(globalState.uCameraPos)).sub(parentWR),
      float(0.001)
    );
    const eParent = float(
      select(
        isRoot,
        float(1e30),
        rawParentErr.mul(fScale).mul(fImp).div(parentDist).mul(globalState.uProjScale)
      )
    );

    return { eSelf, eParent, isRoot, triCount };
  };

  // Pass 0b (1 storage buffer): Reset batch indirect draw args
  const resetBatchCompute = Fn(() => {
    atomicStore(indirectAtomic.element(0), uint(MAX_CLUSTER_TRIANGLES * 3));
    atomicStore(indirectAtomic.element(1), uint(0));
    atomicStore(indirectAtomic.element(2), uint(0));
    atomicStore(indirectAtomic.element(3), uint(0));
  })().compute(1);

  // Pass 1 (4 storage buffers): Frustum + Backface Cull + Projected-Error Histogram
  const histogramPassCompute = Fn(() => {
    const workIdx = instanceIndex;
    If(workIdx.lessThan(uActiveWorkItems), () => {
      const instIdx = workIdx.div(uint(clusterCount));
      const clusterId = workIdx.mod(uint(clusterCount));
      const mBase = instIdx.mul(uint(INSTANCE_VEC4_STRIDE));
      const cBase = clusterId.mul(uint(CLUSTER_VEC4_STRIDE));

      const params = instancePoolNode.element(mBase.add(uint(4)));
      const instScale = params.x;
      const importance = params.y;
      const isVisible = params.z;

      If(isVisible.greaterThan(float(0.5)), () => {
        const survived = evaluateVisibility(mBase, cBase, instScale, importance, true);

        If(survived.equal(uint(1)), () => {
          const { eSelf, eParent, isRoot, triCount } = computeProjectedErrors(
            mBase,
            cBase,
            instScale,
            importance
          );

          const rawBStart = errorToBinTSL(eSelf);
          const maxBin = uint(BUDGET_HISTOGRAM_BINS - 1);
          const clampedRootStart = select(rawBStart.lessThan(maxBin), rawBStart, maxBin);
          const bStart = select(isRoot, clampedRootStart, rawBStart);
          const bEnd = select(isRoot, uint(BUDGET_HISTOGRAM_BINS), errorToBinTSL(eParent));

          If(bStart.lessThan(bEnd), () => {
            atomicAdd(histAtomic.element(bStart), triCount);
            If(bEnd.lessThan(uint(BUDGET_HISTOGRAM_BINS)), () => {
              atomicAdd(histAtomic.element(bEnd.add(uint(BUDGET_HISTOGRAM_BINS))), triCount);
            });
          });
        });
      });
    });
  })().compute(maxWorkItems);

  // Pass 3 (6 storage buffers): Exact Crack-Free DAG Cut Selection + Indirect Compaction
  const selectPassCompute = Fn(() => {
    const workIdx = instanceIndex;
    If(workIdx.lessThan(uActiveWorkItems), () => {
      const instIdx = workIdx.div(uint(clusterCount));
      const clusterId = workIdx.mod(uint(clusterCount));
      const mBase = instIdx.mul(uint(INSTANCE_VEC4_STRIDE));
      const cBase = clusterId.mul(uint(CLUSTER_VEC4_STRIDE));

      const params = instancePoolNode.element(mBase.add(uint(4)));
      const instScale = params.x;
      const importance = params.y;
      const isVisible = params.z;

      If(isVisible.greaterThan(float(0.5)), () => {
        const survived = evaluateVisibility(mBase, cBase, instScale, importance, false);

        If(survived.equal(uint(1)), () => {
          const { eSelf, eParent, isRoot, triCount } = computeProjectedErrors(
            mBase,
            cBase,
            instScale,
            importance
          );

          const isSelected = uint(0).toVar();

          If(globalState.uBudgetMode.equal(uint(1)), () => {
            const thresh = globalState.uFixedErrorPx;
            If(eSelf.lessThanEqual(thresh).and(eParent.greaterThan(thresh)), () => {
              isSelected.assign(uint(1));
            });
          }).Else(() => {
            const chosenBin = budgetResUintRO.element(0);
            const rawBStart = errorToBinTSL(eSelf);
            const maxBin = uint(BUDGET_HISTOGRAM_BINS - 1);
            const clampedRootStart = select(rawBStart.lessThan(maxBin), rawBStart, maxBin);
            const bStart = select(isRoot, clampedRootStart, rawBStart);
            const bEnd = select(isRoot, uint(BUDGET_HISTOGRAM_BINS), errorToBinTSL(eParent));

            If(bStart.lessThanEqual(chosenBin).and(bEnd.greaterThan(chosenBin)), () => {
              isSelected.assign(uint(1));
            });
          });

          If(isSelected.equal(uint(1)), () => {
            const slot = atomicAdd(indirectAtomic.element(1), uint(1));
            If(slot.lessThan(uint(maxVisibleClusters)), () => {
              visibleOutNode.element(slot).assign(uvec2(clusterId, instIdx));
              atomicAdd(statsAtomic.element(0), uint(1));
              atomicAdd(statsAtomic.element(1), triCount);
            });
          });
        });
      });
    });
  })().compute(maxWorkItems);

  return {
    indirectDrawBuffer,
    visibleClustersBuffer,
    maxVisibleClusters,
    resetBatchCompute,
    histogramPassCompute,
    selectPassCompute,
    uActiveWorkItems,
  };
}
