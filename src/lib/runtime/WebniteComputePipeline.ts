import * as THREE from 'three';
import { IndirectStorageBufferAttribute, StorageBufferAttribute } from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  atomicAdd,
  atomicLoad,
  atomicMin,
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
import { CLUSTER_VEC4_STRIDE, VERTEX_VEC4_STRIDE } from './WebniteGeometry.js';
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
import { INSTANCE_VEC4_STRIDE, type WebniteGeometrySource } from './WebniteMaterial.js';

const TOTAL_HISTOGRAM_UINTS = BUDGET_HISTOGRAM_BINS * 2; // [0..127] addTris, [128..255] subTris

/**
 * Packed global stats & solver output buffer (10 uints):
 *   [0] renderedClusters
 *   [1] renderedTriangles
 *   [2] culledFrustum
 *   [3] culledBackface
 *   [4] culledOcclusion
 *   [5] culledSmallFeature
 *   [6] chosenBin
 *   [7] chosenTris
 *   [8] lod0Tris
 *   [9] coarsestTris
 */
export const GLOBAL_STATS_UINTS = 10;

/** Maximum simultaneous asset batches supported in the unified mega-buffer compute pipeline. */
export const MAX_MEGA_BATCHES = 1024;
/** Maximum packed vec4s in the global cluster metadata pool (~200k clusters across all assets). */
export const MAX_MEGA_CLUSTER_VEC4S = 1_048_576;
/** Maximum simultaneous WebniteMesh instances across all batches. */
export const MAX_MEGA_INSTANCES = 131_072;
/** Maximum total compacted visible clusters across all active batches in a single frame. */
export const MAX_MEGA_VISIBLE_CLUSTERS = 1_048_576;
/** Maximum vertices in the unified mega-geometry vertex pool (2.4M * 48 B = 109.9 MB < 128 MB WebGPU limit). */
export const MAX_MEGA_VERTICES = 2_400_000;
/** Maximum triangle corner indices in the unified mega-geometry index pool (15M * 4 B = 57.2 MB). */
export const MAX_MEGA_CLUSTER_INDICES = 15_000_000;
/** Maximum cluster draw metadata records in the unified mega-geometry pool (131k * 16 B = 2.0 MB). */
export const MAX_MEGA_DRAW_CLUSTERS = 131_072;
/** Stride (in uvec4s) per active batch record in `batchMetaBuffer` (3 uvec4s = 12 uints). */
export const BATCH_META_UVEC4_STRIDE = 3;

const MEGA_WORKGROUP_SIZE = 64;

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

/**
 * Unified Mega-Buffer Global GPU Compute Pipeline for Webnite.
 *
 * Replaces O(N_batches) per-batch compute passes (e.g., 1,035 serialized compute encoders!)
 * with **4 global compute passes total** regardless of batch count:
 *   - Pass 0 (`resetAllCompute`):     3 / 8 storage buffers — clears histogram, stats & all indirect args
 *   - Pass 1 (`histogramAllCompute`): 6 / 8 storage buffers — culls & histograms ALL batches in 1 dispatch
 *   - Pass 2 (`solveBudgetCompute`):  3 / 8 storage buffers — solves exact global triangle budget bin
 *   - Pass 3 (`selectAllCompute`):    7 / 8 storage buffers — compacts ALL batches' visible clusters in 1 dispatch
 */
export class WebniteGlobalComputeState {
  /** Combined atomic histogram: [0..127] = addTris, [128..255] = subTris. */
  public readonly histogramBuffer: StorageBufferAttribute;
  /** Packed stats [0..5] + budget solver uint outputs [6..9]. */
  public readonly globalStatsBuffer: StorageBufferAttribute;
  /** [resolvedThresholdPx, 0, 0, 0] */
  public readonly budgetResultFloatBuffer: StorageBufferAttribute;
  /** Conservative 10-mip GPU Hi-Z max-depth pyramid for previous-frame occlusion culling. */
  public readonly hizPyramid: WebniteHiZPyramid;

  // Unified mega-buffers shared across every batch in the scene
  public readonly globalClusterDataArray: Float32Array;
  public readonly globalClusterBuffer: StorageBufferAttribute;
  public readonly globalInstanceDataArray: Float32Array;
  public readonly globalInstanceBuffer: StorageBufferAttribute;
  public readonly globalPrevInstanceDataArray: Float32Array | null;
  public readonly globalPrevInstanceBuffer: StorageBufferAttribute | null;
  public readonly globalIndirectBuffer: IndirectStorageBufferAttribute;
  public readonly globalVisibleClustersBuffer: StorageBufferAttribute;
  public readonly batchMetaDataArray: Uint32Array;
  public readonly batchMetaBuffer: StorageBufferAttribute;

  // Unified mega-geometry pools enabling multiple geometries with matching materials to share 1 draw call
  public readonly maxMegaVertices: number;
  public readonly maxMegaClusterIndices: number;
  public readonly maxMegaDrawClusters: number;
  public readonly globalVertexDataArray: Float32Array;
  public readonly globalVertexBuffer: StorageBufferAttribute;
  public readonly globalClusterIndicesDataArray: Uint32Array;
  public readonly globalClusterIndicesBuffer: StorageBufferAttribute;
  public readonly globalDrawMetaDataArray: Uint32Array;
  public readonly globalDrawMetaBuffer: StorageBufferAttribute;
  public readonly megaGeometrySource: WebniteGeometrySource;

  // Dynamic dispatch uniforms
  public readonly uActiveBatchCount = uniform(0, 'uint');
  public readonly uMaxBatchSlot = uniform(0, 'uint');
  public readonly uTotalWorkItems = uniform(0, 'uint');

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

  // The 4 global compute passes (replaces 3*N + 2 per-batch passes!)
  public readonly resetAllCompute: any;
  public readonly histogramAllCompute: any;
  public readonly solveBudgetCompute: any;
  public readonly selectAllCompute: any;

  constructor(
    enableVelocity = false,
    megaGeometryCapacity?: {
      readonly maxVertices?: number;
      readonly maxIndices?: number;
      readonly maxClusters?: number;
    }
  ) {
    this.histogramBuffer = new StorageBufferAttribute(new Uint32Array(TOTAL_HISTOGRAM_UINTS), 1);
    this.globalStatsBuffer = new StorageBufferAttribute(new Uint32Array(GLOBAL_STATS_UINTS), 1);
    this.budgetResultFloatBuffer = new StorageBufferAttribute(new Float32Array(4), 1);
    this.hizPyramid = new WebniteHiZPyramid();

    this.globalClusterDataArray = new Float32Array(MAX_MEGA_CLUSTER_VEC4S * 4);
    this.globalClusterBuffer = new StorageBufferAttribute(this.globalClusterDataArray, 4);

    this.globalInstanceDataArray = new Float32Array(MAX_MEGA_INSTANCES * INSTANCE_VEC4_STRIDE * 4);
    this.globalInstanceBuffer = new StorageBufferAttribute(this.globalInstanceDataArray, 4);

    this.globalPrevInstanceDataArray = enableVelocity
      ? new Float32Array(MAX_MEGA_INSTANCES * 4 * 4)
      : null;
    this.globalPrevInstanceBuffer = this.globalPrevInstanceDataArray
      ? new StorageBufferAttribute(this.globalPrevInstanceDataArray, 4)
      : null;

    const initialIndirect = new Uint32Array(MAX_MEGA_BATCHES * 4);
    for (let b = 0; b < MAX_MEGA_BATCHES; b++) {
      initialIndirect[b * 4] = MAX_CLUSTER_TRIANGLES * 3;
    }
    this.globalIndirectBuffer = new IndirectStorageBufferAttribute(initialIndirect, 1);

    this.globalVisibleClustersBuffer = new StorageBufferAttribute(
      new Uint32Array(MAX_MEGA_VISIBLE_CLUSTERS * 2),
      2
    );

    this.batchMetaDataArray = new Uint32Array(MAX_MEGA_BATCHES * BATCH_META_UVEC4_STRIDE * 4);
    this.batchMetaBuffer = new StorageBufferAttribute(this.batchMetaDataArray, 4);

    this.maxMegaVertices = Math.max(1024, megaGeometryCapacity?.maxVertices ?? MAX_MEGA_VERTICES);
    this.maxMegaClusterIndices = Math.max(
      3072,
      megaGeometryCapacity?.maxIndices ?? MAX_MEGA_CLUSTER_INDICES
    );
    this.maxMegaDrawClusters = Math.max(
      64,
      megaGeometryCapacity?.maxClusters ?? MAX_MEGA_DRAW_CLUSTERS
    );

    this.globalVertexDataArray = new Float32Array(this.maxMegaVertices * VERTEX_VEC4_STRIDE * 4);
    this.globalVertexBuffer = new StorageBufferAttribute(this.globalVertexDataArray, 4);
    this.globalClusterIndicesDataArray = new Uint32Array(this.maxMegaClusterIndices);
    this.globalClusterIndicesBuffer = new StorageBufferAttribute(
      this.globalClusterIndicesDataArray,
      1
    );
    this.globalDrawMetaDataArray = new Uint32Array(this.maxMegaDrawClusters * 4);
    this.globalDrawMetaBuffer = new StorageBufferAttribute(this.globalDrawMetaDataArray, 4);

    this.megaGeometrySource = {
      vertexBuffer: this.globalVertexBuffer,
      vertexCount: this.maxMegaVertices,
      clusterIndicesBuffer: this.globalClusterIndicesBuffer,
      clusterDrawMetaBuffer: this.globalDrawMetaBuffer,
      clusterCount: this.maxMegaDrawClusters,
    };

    // Storage views
    const histAtomic = storage(this.histogramBuffer, 'uint', TOTAL_HISTOGRAM_UINTS).toAtomic();
    const statsAtomic = storage(this.globalStatsBuffer, 'uint', GLOBAL_STATS_UINTS).toAtomic();
    const budgetResFloat = storage(this.budgetResultFloatBuffer, 'float', 4);
    const indirectAtomic = storage(
      this.globalIndirectBuffer,
      'uint',
      MAX_MEGA_BATCHES * 4
    ).toAtomic();

    const clusterPoolRO = storage(
      this.globalClusterBuffer,
      'vec4',
      MAX_MEGA_CLUSTER_VEC4S
    ).toReadOnly();
    const instancePoolRO = storage(
      this.globalInstanceBuffer,
      'vec4',
      MAX_MEGA_INSTANCES * INSTANCE_VEC4_STRIDE
    ).toReadOnly();
    const batchMetaRO = storage(
      this.batchMetaBuffer,
      'uvec4',
      MAX_MEGA_BATCHES * BATCH_META_UVEC4_STRIDE
    ).toReadOnly();
    const hizRO = storage(this.hizPyramid.hizBuffer, 'float', HIZ_TOTAL_FLOATS).toReadOnly();
    const visibleOutNode = storage(
      this.globalVisibleClustersBuffer,
      'uvec2',
      MAX_MEGA_VISIBLE_CLUSTERS
    );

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
      const c0 = instancePoolRO.element(mBase).xyz;
      const c1 = instancePoolRO.element(mBase.add(uint(1))).xyz;
      const c2 = instancePoolRO.element(mBase.add(uint(2))).xyz;
      const c3 = instancePoolRO.element(mBase.add(uint(3))).xyz;
      return c0.mul(p.x).add(c1.mul(p.y)).add(c2.mul(p.z)).add(c3);
    };

    const transformNormalDir = (mBase: any, n: any) => {
      const c0 = normalize(instancePoolRO.element(mBase).xyz);
      const c1 = normalize(instancePoolRO.element(mBase.add(uint(1))).xyz);
      const c2 = normalize(instancePoolRO.element(mBase.add(uint(2))).xyz);
      return normalize(c0.mul(n.x).add(c1.mul(n.y)).add(c2.mul(n.z)));
    };

    /**
     * Branchless-length 10-step binary search over active batches [0..uActiveBatchCount-1]
     * to map a flat global `workIdx` -> `(activeBatchIdx, localClusterId, globalInstIdx, ...)`.
     */
    const lookupWorkItem = (workIdx: any) => {
      const lo = uint(0).toVar();
      const hi = this.uActiveBatchCount.sub(uint(1)).toVar();
      Loop(10, () => {
        const mid = lo.add(hi).shiftRight(uint(1));
        const midWorkEnd = batchMetaRO.element(mid.mul(uint(BATCH_META_UVEC4_STRIDE))).y;
        If(workIdx.lessThan(midWorkEnd), () => {
          hi.assign(mid);
        }).Else(() => {
          lo.assign(mid.add(uint(1)));
        });
      });

      const metaBase = lo.mul(uint(BATCH_META_UVEC4_STRIDE));
      const meta0 = batchMetaRO.element(metaBase);
      const meta1 = batchMetaRO.element(metaBase.add(uint(1)));
      const meta2 = batchMetaRO.element(metaBase.add(uint(2)));

      const workStart = meta0.x;
      const clusterVec4Start = meta0.z; // [0] = batchBounds vec4, [1..] = clusters * 5 vec4s
      const clusterCount = meta0.w;

      const instStart = meta1.x;
      const visStart = meta1.y;
      const visCap = meta1.z;
      const packedFlags = meta1.w;
      const drawMetaStart = meta2.x;

      const batchSlot = packedFlags.bitAnd(uint(0xffff));
      const skipBackface = packedFlags.shiftRight(uint(16)).bitAnd(uint(1));
      const isShadowCaster = packedFlags.shiftRight(uint(17)).bitAnd(uint(1));

      const localWork = workIdx.sub(workStart);
      const localInst = localWork.div(clusterCount);
      const localCluster = localWork.mod(clusterCount);
      const globalInst = instStart.add(localInst);
      const mBase = globalInst.mul(uint(INSTANCE_VEC4_STRIDE));
      const cBase = clusterVec4Start
        .add(uint(1))
        .add(localCluster.mul(uint(CLUSTER_VEC4_STRIDE)));

      return {
        clusterVec4Start,
        localCluster,
        drawMetaStart,
        globalInst,
        mBase,
        cBase,
        visStart,
        visCap,
        batchSlot,
        skipBackface,
        isShadowCaster,
      };
    };

    const evaluateVisibility = (
      clusterVec4Start: any,
      mBase: any,
      cBase: any,
      instScale: any,
      importance: any,
      skipBackface: any,
      isShadowCaster: any,
      recordStats: boolean
    ) => {
      const survived = uint(1).toVar();

      // 0. Whole-instance small-feature / sub-pixel culling
      If(this.uMinScreenSizePx.greaterThan(float(0.0)), () => {
        const batchBounds = clusterPoolRO.element(clusterVec4Start);
        const instWC = transformPoint(mBase, batchBounds.xyz);
        const instWR = float(batchBounds.w).mul(float(instScale));
        const instDist = max(length(instWC.sub(this.uCameraPos)).sub(instWR), float(0.001));
        const instScreenDiamPx = instWR
          .mul(float(2.0))
          .div(instDist)
          .mul(this.uProjScale)
          .mul(float(importance));
        If(instScreenDiamPx.lessThan(this.uMinScreenSizePx), () => {
          survived.assign(uint(0));
          if (recordStats) {
            atomicAdd(statsAtomic.element(5), uint(1));
          }
        });
      });

      const tightB = clusterPoolRO.element(cBase); // [0] bounds
      const wCenter = transformPoint(mBase, tightB.xyz);
      const wRadius = float(tightB.w).mul(float(instScale));

      // Near-camera shadow caster guard for shadow-casting batches
      const inShadowGuard = uint(0).toVar();
      If(
        survived
          .equal(uint(1))
          .and(isShadowCaster.equal(uint(1)))
          .and(this.uShadowGuardRadius.greaterThan(float(0.0))),
        () => {
          const distToCam = max(length(wCenter.sub(this.uCameraPos)).sub(wRadius), float(0.0));
          If(distToCam.lessThan(this.uShadowGuardRadius), () => {
            inShadowGuard.assign(uint(1));
          });
        }
      );

      // 1. Frustum sphere test against 6 world-space frustum planes
      If(
        survived
          .equal(uint(1))
          .and(inShadowGuard.equal(uint(0)))
          .and(this.uEnableFrustumCull.equal(uint(1))),
        () => {
          const outside = uint(0).toVar();
          for (let p = 0; p < 6; p++) {
            const plane = this.uFrustumPlanes[p];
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
        }
      );

      // 2. Conservative normal-cone backface cluster culling (skipped for double-sided batches)
      If(
        survived
          .equal(uint(1))
          .and(inShadowGuard.equal(uint(0)))
          .and(skipBackface.equal(uint(0)))
          .and(this.uEnableBackfaceCull.equal(uint(1))),
        () => {
          const cone = clusterPoolRO.element(cBase.add(uint(3))); // [3] cone
          const cutoff = float(cone.w);
          If(cutoff.lessThan(float(1.5)), () => {
            const toCenter = wCenter.sub(this.uCameraPos);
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
        }
      );

      // 3. Conservative GPU Hi-Z Depth-Pyramid Occlusion Culling
      If(
        survived
          .equal(uint(1))
          .and(inShadowGuard.equal(uint(0)))
          .and(this.uEnableOcclusionCull.equal(uint(1))),
        () => {
          const toSphere = wCenter.sub(this.uPrevCameraPos);
          const distPrev = length(toSphere);
          const safeR = wRadius.mul(float(1.05));

          If(distPrev.greaterThan(safeR.mul(float(1.12))), () => {
            const dirToSphere = toSphere.div(distPrev);
            const nearPt = wCenter.sub(dirToSphere.mul(safeR));
            const clipNear = this.uPrevViewProj.mul(vec4(nearPt, float(1.0)));
            const clipCenter = this.uPrevViewProj.mul(vec4(wCenter, float(1.0)));

            If(clipNear.w.greaterThan(float(0.05)).and(clipCenter.w.greaterThan(float(0.05))), () => {
              const sphereMinZ = clipNear.z.div(clipNear.w);
              If(sphereMinZ.greaterThan(float(0.0)).and(sphereMinZ.lessThan(float(1.0))), () => {
                const centerUvX = clipCenter.x.div(clipCenter.w).mul(float(0.5)).add(float(0.5));
                const centerUvY = float(0.5).sub(clipCenter.y.div(clipCenter.w).mul(float(0.5)));
                const uvHalfX = safeR.mul(this.uPrevProjScaleUV.x).div(clipNear.w);
                const uvHalfY = safeR.mul(this.uPrevProjScaleUV.y).div(clipNear.w);

                const minU = centerUvX.sub(uvHalfX);
                const maxU = centerUvX.add(uvHalfX);
                const minV = centerUvY.sub(uvHalfY);
                const maxV = centerUvY.add(uvHalfY);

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

                  const isRev = this.uReversedDepth.equal(uint(1));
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
                    sphereMinZ.lessThan(hizFarZ.sub(this.uHizDepthBias)),
                    sphereMinZ.greaterThan(hizFarZ.add(this.uHizDepthBias))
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
        }
      );

      return survived;
    };

    const computeProjectedErrors = (
      mBase: any,
      cBase: any,
      instScale: any,
      importance: any
    ) => {
      const errMeta = clusterPoolRO.element(cBase.add(uint(4))); // [4] errors + triCount
      const rawSelfErr = float(errMeta.x);
      const rawParentErr = float(errMeta.y);
      const triCount = uint(errMeta.z);
      const isRoot = rawParentErr.greaterThanEqual(float(1e20));
      const fScale = float(instScale);
      const fImp = float(importance);

      const selfB = clusterPoolRO.element(cBase.add(uint(1))); // [1] selfBound
      const selfWC = transformPoint(mBase, selfB.xyz);
      const selfWR = float(selfB.w).mul(fScale);
      const selfDist = max(length(selfWC.sub(this.uCameraPos)).sub(selfWR), float(0.001));
      const eSelf = float(
        select(
          rawSelfErr.lessThanEqual(float(0.0)),
          float(0.0),
          rawSelfErr.mul(fScale).mul(fImp).div(selfDist).mul(this.uProjScale)
        )
      );

      const parentB = clusterPoolRO.element(cBase.add(uint(2))); // [2] parentBound
      const parentWC = transformPoint(mBase, parentB.xyz);
      const parentWR = float(parentB.w).mul(fScale);
      const parentDist = max(length(parentWC.sub(this.uCameraPos)).sub(parentWR), float(0.001));
      const eParent = float(
        select(
          isRoot,
          float(1e30),
          rawParentErr.mul(fScale).mul(fImp).div(parentDist).mul(this.uProjScale)
        )
      );

      return { eSelf, eParent, isRoot, triCount };
    };

    // Pass 0 (3 storage buffers): Reset 256-uint histogram, 6 stat counters & ALL indirect draw args in 1 dispatch!
    this.resetAllCompute = Fn(() => {
      const idx = instanceIndex;
      If(idx.lessThan(uint(TOTAL_HISTOGRAM_UINTS)), () => {
        atomicStore(histAtomic.element(idx), uint(0));
      });
      If(idx.lessThan(uint(6)), () => {
        atomicStore(statsAtomic.element(idx), uint(0));
      });
      If(idx.lessThan(this.uMaxBatchSlot), () => {
        const base = idx.mul(uint(4));
        atomicStore(indirectAtomic.element(base), uint(MAX_CLUSTER_TRIANGLES * 3));
        atomicStore(indirectAtomic.element(base.add(uint(1))), uint(0));
        atomicStore(indirectAtomic.element(base.add(uint(2))), uint(0));
        atomicStore(indirectAtomic.element(base.add(uint(3))), uint(0));
      });
    })().compute(TOTAL_HISTOGRAM_UINTS, [MEGA_WORKGROUP_SIZE]);

    // Pass 1 (6 storage buffers): Unified Global Culling + Projected-Error Histogram across ALL batches!
    this.histogramAllCompute = Fn(() => {
      const workIdx = instanceIndex;
      If(workIdx.lessThan(this.uTotalWorkItems).and(this.uActiveBatchCount.greaterThan(uint(0))), () => {
        const {
          clusterVec4Start,
          mBase,
          cBase,
          skipBackface,
          isShadowCaster,
        } = lookupWorkItem(workIdx);

        const params = instancePoolRO.element(mBase.add(uint(4)));
        const instScale = params.x;
        const importance = params.y;
        const isVisible = params.z;

        If(isVisible.greaterThan(float(0.5)), () => {
          const survived = evaluateVisibility(
            clusterVec4Start,
            mBase,
            cBase,
            instScale,
            importance,
            skipBackface,
            isShadowCaster,
            true
          );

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
    })().compute(1, [MEGA_WORKGROUP_SIZE]);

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
      atomicStore(statsAtomic.element(6), chosenBin);
      atomicStore(statsAtomic.element(7), chosenTris);
      atomicStore(statsAtomic.element(8), lod0Tris);
      atomicStore(statsAtomic.element(9), running);
    })().compute(1);

    // Pass 3 (7 storage buffers): Unified Global DAG Cut Selection + Per-Batch Indirect Compaction!
    this.selectAllCompute = Fn(() => {
      const workIdx = instanceIndex;
      If(workIdx.lessThan(this.uTotalWorkItems).and(this.uActiveBatchCount.greaterThan(uint(0))), () => {
        const {
          clusterVec4Start,
          localCluster,
          drawMetaStart,
          globalInst,
          mBase,
          cBase,
          visStart,
          visCap,
          batchSlot,
          skipBackface,
          isShadowCaster,
        } = lookupWorkItem(workIdx);

        const params = instancePoolRO.element(mBase.add(uint(4)));
        const instScale = params.x;
        const importance = params.y;
        const isVisible = params.z;

        If(isVisible.greaterThan(float(0.5)), () => {
          const survived = evaluateVisibility(
            clusterVec4Start,
            mBase,
            cBase,
            instScale,
            importance,
            skipBackface,
            isShadowCaster,
            false
          );

          If(survived.equal(uint(1)), () => {
            const { eSelf, eParent, isRoot, triCount } = computeProjectedErrors(
              mBase,
              cBase,
              instScale,
              importance
            );

            const isSelected = uint(0).toVar();

            If(this.uBudgetMode.equal(uint(1)), () => {
              const thresh = this.uFixedErrorPx;
              If(eSelf.lessThanEqual(thresh).and(eParent.greaterThan(thresh)), () => {
                isSelected.assign(uint(1));
              });
            }).Else(() => {
              const chosenBin = atomicLoad(statsAtomic.element(6));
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
              const indirectCountIdx = batchSlot.mul(uint(4)).add(uint(1));
              const slot = atomicAdd(indirectAtomic.element(indirectCountIdx), uint(1));
              If(slot.lessThan(visCap), () => {
                visibleOutNode
                  .element(visStart.add(slot))
                  .assign(uvec2(drawMetaStart.add(localCluster), globalInst));
                atomicAdd(statsAtomic.element(0), uint(1));
                atomicAdd(statsAtomic.element(1), triCount);
              }).Else(() => {
                atomicMin(indirectAtomic.element(indirectCountIdx), visCap);
              });
            });
          });
        });
      });
    })().compute(1, [MEGA_WORKGROUP_SIZE]);
  }
}
