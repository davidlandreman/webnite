import * as THREE from 'three';
import type { WebGPURenderer } from 'three/webgpu';
import { MAX_CLUSTER_TRIANGLES } from '../types.js';
import type { BoundingSphere, VisualizationMode, WebniteStats } from '../types.js';
import {
  WebniteBudgetController,
  errorToBin,
} from './WebniteBudgetController.js';
import type { BudgetControllerConfig } from './WebniteBudgetController.js';
import {
  BATCH_META_UVEC4_STRIDE,
  MAX_MEGA_BATCHES,
  MAX_MEGA_CLUSTER_VEC4S,
  MAX_MEGA_INSTANCES,
  MAX_MEGA_VISIBLE_CLUSTERS,
  WebniteGlobalComputeState,
} from './WebniteComputePipeline.js';
import type { WebniteAssembly, WebniteAssemblyBlueprint } from './WebniteAssembly.js';
import { CLUSTER_VEC4_STRIDE, VERTEX_VEC4_STRIDE } from './WebniteGeometry.js';
import type { WebniteGeometry } from './WebniteGeometry.js';
import {
  INSTANCE_VEC4_STRIDE,
  PREV_INSTANCE_VEC4_STRIDE,
  createWebniteMaterial,
} from './WebniteMaterial.js';
import type { WebniteMaterialHandle, WebniteMaterialOptions } from './WebniteMaterial.js';
import type { WebniteMesh } from './WebniteMesh.js';

const _sigColor = new THREE.Color();
const _customizerIds = new WeakMap<Function, number>();
let _nextCustomizerId = 1;

function getCustomizerId(fn: Function | undefined): number {
  if (!fn) return 0;
  let id = _customizerIds.get(fn);
  if (id === undefined) {
    id = _nextCustomizerId++;
    _customizerIds.set(fn, id);
  }
  return id;
}

function formatNormalScaleSig(ns: WebniteMaterialOptions['normalScale']): string {
  if (ns === undefined) return '1.000,1.000';
  if (typeof ns === 'number') return `${ns.toFixed(3)},${ns.toFixed(3)}`;
  if (Array.isArray(ns)) return `${ns[0].toFixed(3)},${ns[1].toFixed(3)}`;
  return `${ns.x.toFixed(3)},${ns.y.toFixed(3)}`;
}

/**
 * Computes a deterministic material consolidation signature so multiple distinct Webnite
 * geometries sharing identical PBR textures, parameters, and TSL customizers automatically
 * merge into a single shared GPU indirect `DrawGroup` (1 draw call!).
 */
function computeMaterialGroupSignature(options: WebniteMaterialOptions): string {
  const colorHex = options.color !== undefined ? _sigColor.set(options.color).getHexString() : 'ffffff';
  const emissiveHex =
    options.emissive !== undefined ? _sigColor.set(options.emissive).getHexString() : 'none';
  const defaultRough = options.map || options.armMap || options.roughnessMap ? 1.0 : 0.75;
  const rough = (options.roughness ?? defaultRough).toFixed(3);
  const metal = (options.metalness ?? 0.0).toFixed(3);
  const envI = (options.envMapIntensity ?? 1.0).toFixed(3);
  const emI = (options.emissiveIntensity ?? 1.0).toFixed(3);
  const usePhys =
    options.physical === true ||
    options.clearcoat !== undefined ||
    options.clearcoatRoughness !== undefined ||
    options.ior !== undefined ||
    options.reflectivity !== undefined;
  const customPart =
    options.materialGroupKey !== undefined
      ? `k:${options.materialGroupKey}`
      : options.customizeMaterial
        ? `f:${getCustomizerId(options.customizeMaterial)}`
        : '0';

  return [
    options.map?.uuid ?? '',
    options.normalMap?.uuid ?? '',
    formatNormalScaleSig(options.normalScale),
    options.armMap?.uuid ?? '',
    options.roughnessMap?.uuid ?? '',
    options.aoMap?.uuid ?? '',
    colorHex,
    options.useInstanceColor ? '1' : '0',
    rough,
    metal,
    envI,
    options.doubleSided ? '1' : '0',
    usePhys ? '1' : '0',
    options.clearcoat !== undefined ? options.clearcoat.toFixed(3) : '',
    options.clearcoatRoughness !== undefined ? options.clearcoatRoughness.toFixed(3) : '',
    options.ior !== undefined ? options.ior.toFixed(3) : '',
    options.reflectivity !== undefined ? options.reflectivity.toFixed(3) : '',
    emissiveHex,
    emI,
    options.castShadow ? '1' : '0',
    options.receiveShadow ? '1' : '0',
    customPart,
  ].join('|');
}

interface DrawGroup {
  signature: string;
  drawSlot: number;
  isMega: boolean;
  materialHandle: WebniteMaterialHandle;
  proxyGeometry: THREE.BufferGeometry;
  proxyMesh: THREE.Mesh;
  batches: Set<AssetBatch>;
}

interface AssetBatch {
  key: string;
  drawGroup: DrawGroup;
  drawMetaStart: number;
  geometry: WebniteGeometry;
  clusterVec4Start: number;
  materialOptions: WebniteMaterialOptions;
  packedFlags: number;
  instances: WebniteMesh[];
  capacity: number;
  instStart: number;
  preRegistered: boolean;
  /** Convenience reference to the owning `DrawGroup`'s indirect proxy mesh. */
  proxyMesh: THREE.Mesh;
  albedoTint: THREE.Color;
  emissiveColor: THREE.Color;
  /** True when instance transforms/visibility/colors must be re-packed & uploaded to GPU. */
  dirty: boolean;
  /** True when every instance in this batch has `staticTransform === true`. */
  allStatic: boolean;
  /** Counts consecutive clean frames after upload so velocity prevBuffer settles in 2 frames. */
  prevSyncedFrames: number;
  cachedVisibleCount: number;
  cachedVirtualizedTris: number;
  cachedInstanceClusters: number;
}

/** Snapshot of a single Webnite instance exposed to external GI / occlusion / physics systems. */
export interface WebniteCoarseProxyInstance {
  readonly mesh: WebniteMesh;
  readonly matrixWorld: THREE.Matrix4;
  readonly color: THREE.Color;
  readonly visible: boolean;
  readonly customParam: number;
}

/** Coarse world-space proxy snapshot of an active Webnite asset batch (e.g. for WebLumen GI). */
export interface WebniteCoarseProxyBatch {
  readonly batchKey: string;
  readonly geometry: WebniteGeometry;
  readonly localBounds: BoundingSphere;
  readonly coarseClusterBounds: readonly BoundingSphere[];
  readonly albedoTint: THREE.Color;
  readonly emissiveColor: THREE.Color;
  readonly emissiveIntensity: number;
  readonly useInstanceColor: boolean;
  readonly castShadow: boolean;
  readonly giProxy: boolean;
  /** True when every instance in this batch has `staticTransform === true`. */
  readonly allStatic: boolean;
  readonly instances: readonly WebniteCoarseProxyInstance[];
}

export interface WebnitePrewarmProgress {
  readonly stage: 'compute' | 'render';
  readonly completed: number;
  readonly total: number;
}

export interface WebniteSystemOptions {
  /** Budget controller configuration. */
  budget?: BudgetControllerConfig;
  /** Enable GPU frustum culling (default true). */
  frustumCulling?: boolean;
  /** Enable GPU normal-cone backface cluster culling (default true). */
  backfaceCulling?: boolean;
  /**
   * Enable conservative GPU Hi-Z depth-pyramid occlusion culling whenever an opaque scene
   * `DepthTexture` is provided via `setOcclusionDepthTexture(...)` (default true).
   */
  occlusionCulling?: boolean;
  /**
   * Whole-instance minimum projected screen diameter in pixels (default 0 = disabled).
   * Setting e.g. `1.5–2.5` culls distant sub-pixel trim/props cleanly so massive scenes never
   * hit an O(N) root-cluster triangle floor.
   */
  minScreenSizePx?: number;
  /** Conservative depth bias for Hi-Z occlusion tests in NDC depth units (default 0.0003). */
  hizDepthBias?: number;
  /**
   * World-space radius (meters) around the camera within which shadow-casting batches bypass
   * main-camera frustum, backface, and Hi-Z occlusion culling so nearby off-screen geometry
   * casts complete, flicker-free shadows into the viewport (default 0 = disabled).
   */
  shadowCasterGuardRadius?: number;
  /** Initial visualization mode (default 'pbr'). */
  visualizationMode?: VisualizationMode;
  /** How often (in frames) to schedule non-blocking GPU stats readback (default 8). */
  statsReadbackInterval?: number;
  /** Default instance capacity allocated per new asset batch (default 16). */
  initialBatchCapacity?: number;
  /**
   * Track previous-frame per-instance world matrices in a dedicated GPU storage buffer so
   * Three.js MRT `velocity` passes (TRAA, MotionBlur, WebLumen temporal GI) produce exact
   * motion vectors for moving Webnite instances (default false; uses 6/8 vertex storage slots).
   */
  enableVelocity?: boolean;
  /**
   * Optional custom capacities for the unified mega-geometry pools (vertices, cluster indices,
   * cluster draw metadata) that allow distinct geometries with matching materials to share 1 draw call.
   */
  megaGeometryCapacity?: {
    readonly maxVertices?: number;
    readonly maxIndices?: number;
    readonly maxClusters?: number;
  };
}

/**
 * High-level Three.js WebGPU extension manager for Webnite virtualized geometry.
 *
 * Uses a Unified Mega-Buffer Compute Pipeline so **hundreds of asset batches** cull, solve
 * global complexity budgets, and compact indirect draw lists in **4 global GPU compute passes**
 * total (zero per-batch compute encoders or barrier serialization).
 */
export class WebniteSystem {
  public readonly scene: THREE.Scene;
  public readonly budget: WebniteBudgetController;
  public frustumCulling: boolean;
  public backfaceCulling: boolean;
  public occlusionCulling: boolean;
  /** Whole-instance minimum projected screen diameter in pixels (0 = disabled). */
  public minScreenSizePx: number;
  /** Conservative depth bias for Hi-Z occlusion tests in NDC depth units. */
  public hizDepthBias: number;
  /** World-space radius (meters) around camera preserving off-screen shadow casters (0 = disabled). */
  public shadowCasterGuardRadius: number;
  /** When true, locks the culling/DAG camera pose so you can fly around and inspect the frozen cut! */
  public freezeCulling = false;
  public statsReadbackInterval: number;

  private readonly _globalState: WebniteGlobalComputeState;
  private readonly _batches = new Map<string, AssetBatch>();
  private readonly _drawGroups = new Map<string, DrawGroup>();
  private readonly _meshToBatchKey = new Map<WebniteMesh, string>();
  private readonly _assemblies = new Set<WebniteAssembly>();
  private readonly _prevWorldMatrices = new WeakMap<WebniteMesh, Float32Array>();
  private readonly _geometryClusterOffsets = new Map<WebniteGeometry, number>();
  private readonly _geometryMegaDrawMetaOffsets = new Map<WebniteGeometry, number | null>();
  private _clusterVec4Cursor = 0;
  private _megaVertexCursor = 0;
  private _megaIndexCursor = 0;
  private _megaDrawClusterCursor = 0;
  private _warnedMegaGeoOverflow = false;
  private _nextDrawSlot = 0;
  private readonly _freeDrawSlots: number[] = [];
  private _instanceLayoutDirty = true;
  private _megaMetaDirty = true;
  private _cachedActiveBatchCount = 0;
  private _cachedTotalWorkItems = 0;
  private readonly _activeDrawGroupsScratch = new Set<DrawGroup>();

  private readonly _initialBatchCapacity: number;
  private readonly _enableVelocity: boolean;
  private _vizMode: VisualizationMode;
  private _enabled = true;
  private _revision = 0;
  private _staticProxyRevision = 0;
  private _hasDynamicProxyCache: boolean | null = null;

  private readonly _frustum = new THREE.Frustum();
  private readonly _projScreenMatrix = new THREE.Matrix4();
  private readonly _currCamPos = new THREE.Vector3();
  private readonly _currCamDir = new THREE.Vector3();
  private readonly _currProjScaleUV = new THREE.Vector2(0.5, 0.5);
  private readonly _renderSize = new THREE.Vector2();
  private readonly _frozenCamPos = new THREE.Vector3();
  private readonly _frozenFrustumPlanes = Array.from({ length: 6 }, () => new THREE.Vector4());
  private _frozenProjScale = 800;
  private _hasFrozenPose = false;
  private _frozenOcclusionActive = false;

  // Previous-frame Hi-Z occlusion reprojection state
  private _occlusionDepthTex: THREE.DepthTexture | null = null;
  private _occlusionDepthW = 0;
  private _occlusionDepthH = 0;
  private readonly _prevHiZViewProj = new THREE.Matrix4();
  private readonly _prevHiZCamPos = new THREE.Vector3();
  private readonly _prevHiZCamDir = new THREE.Vector3(0, 0, -1);
  private readonly _prevHiZProjScaleUV = new THREE.Vector2(0.5, 0.5);
  private _prevHiZW = 0;
  private _prevHiZH = 0;
  private _hasPrevHiZPose = false;

  private _frameCounter = 0;
  private _readbackInFlight = false;
  private _stats: WebniteStats;

  constructor(scene: THREE.Scene, options: WebniteSystemOptions = {}) {
    this.scene = scene;
    this.budget = new WebniteBudgetController(options.budget);
    this.frustumCulling = options.frustumCulling ?? true;
    this.backfaceCulling = options.backfaceCulling ?? true;
    this.occlusionCulling = options.occlusionCulling ?? true;
    this.minScreenSizePx = Math.max(0, options.minScreenSizePx ?? 0);
    this.hizDepthBias = Math.max(0, options.hizDepthBias ?? 0.0003);
    this.shadowCasterGuardRadius = Math.max(0, options.shadowCasterGuardRadius ?? 0);
    this._vizMode = options.visualizationMode ?? 'pbr';
    this.statsReadbackInterval = options.statsReadbackInterval ?? 8;
    this._initialBatchCapacity = Math.max(1, options.initialBatchCapacity ?? 16);
    this._enableVelocity = Boolean(options.enableVelocity);

    this._globalState = new WebniteGlobalComputeState(
      this._enableVelocity,
      options.megaGeometryCapacity
    );
    this._stats = {
      virtualizedTriangles: 0,
      totalInstanceClusters: 0,
      renderedClusters: 0,
      renderedTriangles: 0,
      culledFrustum: 0,
      culledBackface: 0,
      culledOcclusion: 0,
      culledSmallFeature: 0,
      resolvedErrorThreshold: 1.0,
      lod0VisibleTriangles: 0,
      targetTriangleBudget: this.budget.effectiveTriangleBudget,
      drawCalls: 0,
    };
  }

  /**
   * Bind an opaque scene `DepthTexture` (e.g. from `WebLumenSystem.getSceneDepthTarget()`)
   * for GPU Hi-Z occlusion culling. Pass `null` to disable depth-based occlusion culling.
   */
  public setOcclusionDepthTexture(
    depthTexture: THREE.DepthTexture | null,
    width?: number,
    height?: number
  ): this {
    const imgW = Number((depthTexture?.image as { width?: number } | null)?.width ?? 0);
    const imgH = Number((depthTexture?.image as { height?: number } | null)?.height ?? 0);
    const nextW = depthTexture ? Math.max(0, Math.round(width ?? imgW)) : 0;
    const nextH = depthTexture ? Math.max(0, Math.round(height ?? imgH)) : 0;
    const changed =
      depthTexture !== this._occlusionDepthTex ||
      nextW !== this._occlusionDepthW ||
      nextH !== this._occlusionDepthH;

    this._occlusionDepthTex = depthTexture;
    this._occlusionDepthW = nextW;
    this._occlusionDepthH = nextH;

    if (!depthTexture) {
      this._globalState.hizPyramid.setDepthTexture(null);
      this._hasPrevHiZPose = false;
    } else if (changed && nextW > 0 && nextH > 0) {
      this._hasPrevHiZPose = false;
    }
    return this;
  }

  /**
   * Mark static batch instance buffers dirty after mutating `staticTransform = true` meshes
   * (e.g., changing visibility, scale, or tint). Omit `batchKey` to mark all batches dirty.
   */
  public markStaticDirty(batchKey?: string): this {
    if (batchKey !== undefined) {
      const batch = this._batches.get(batchKey);
      if (batch) {
        batch.dirty = true;
        batch.prevSyncedFrames = 0;
        if (batch.materialOptions.giProxy !== false) {
          this._staticProxyRevision++;
          this._hasDynamicProxyCache = null;
        }
      }
      return this;
    }
    for (const batch of this._batches.values()) {
      batch.dirty = true;
      batch.prevSyncedFrames = 0;
    }
    this._staticProxyRevision++;
    this._hasDynamicProxyCache = null;
    return this;
  }

  /**
   * Pre-register an asset batch with a fixed initial instance capacity before any instances
   * are added. Combined with `prewarm()`, this lets WebGPU compile all compute, PBR, and shadow
   * pipelines asynchronously during startup so dynamically spawning instances mid-session
   * incurs zero GPU pipeline compilation hitches.
   */
  public registerBatch(
    batchKey: string,
    geometry: WebniteGeometry,
    materialOptions: WebniteMaterialOptions = {},
    capacity = this._initialBatchCapacity
  ): this {
    const targetCap = Math.max(1, capacity);
    const existing = this._batches.get(batchKey);
    if (!existing) {
      const batch = this._createBatch(batchKey, geometry, materialOptions, [], targetCap, true);
      this._batches.set(batchKey, batch);
      this._instanceLayoutDirty = true;
      this._megaMetaDirty = true;
    } else {
      existing.preRegistered = true;
      if (targetCap > existing.capacity) {
        existing.capacity = targetCap;
        this._instanceLayoutDirty = true;
        this._megaMetaDirty = true;
      }
    }
    return this;
  }

  /**
   * Temporarily reveal or restore all registered batch proxy meshes (even 0-instance batches)
   * so external pipelines (e.g. `WebLumenSystem` MRT prewarm) can precompile every Webnite
   * batch's render/shadow pipelines asynchronously during startup.
   */
  public setPrewarmVisible(visible: boolean): void {
    for (const group of this._drawGroups.values()) {
      if (visible) {
        group.proxyMesh.visible = true;
      } else {
        let hasInst = false;
        for (const b of group.batches) {
          if (b.instances.length > 0) {
            hasInst = true;
            break;
          }
        }
        group.proxyMesh.visible = this._enabled && hasInst;
      }
    }
  }

  /**
   * Asynchronously precompile all 4 unified Webnite compute pipelines, Hi-Z passes, and
   * registered PBR/shadow render pipelines off the main thread during startup.
   */
  public async prewarm(
    renderer: WebGPURenderer,
    camera: THREE.PerspectiveCamera,
    onProgress?: (progress: WebnitePrewarmProgress) => void,
    options?: { readonly skipSceneCompile?: boolean }
  ): Promise<void> {
    const computeNodes: any[] = [
      this._globalState.resetAllCompute,
      this._globalState.histogramAllCompute,
      this._globalState.solveBudgetCompute,
      this._globalState.selectAllCompute,
      ...this._globalState.hizPyramid.getPrewarmComputes(),
    ];

    const totalCompute = computeNodes.length;
    onProgress?.({ stage: 'compute', completed: 0, total: totalCompute });

    const anyRenderer = renderer as any;
    if (typeof anyRenderer.compileComputeAsync === 'function' && totalCompute > 0) {
      await anyRenderer.compileComputeAsync(computeNodes);
      onProgress?.({
        stage: 'compute',
        completed: totalCompute,
        total: totalCompute,
      });
    }

    const totalRender = this._drawGroups.size;
    onProgress?.({ stage: 'render', completed: 0, total: totalRender });
    if (!options?.skipSceneCompile) {
      this.setPrewarmVisible(true);
      try {
        if (typeof anyRenderer.compileAsync === 'function') {
          await anyRenderer.compileAsync(this.scene, camera);
        }
      } finally {
        this.setPrewarmVisible(false);
      }
    }
    onProgress?.({ stage: 'render', completed: totalRender, total: totalRender });
  }

  /**
   * Pre-register all batches referenced by a `WebniteAssemblyBlueprint` (base trunk + all shared
   * sub-parts) at their declared capacities so `prewarm()` compiles every render pipeline
   * asynchronously during startup.
   */
  public registerAssemblyBlueprint(blueprint: WebniteAssemblyBlueprint): this {
    if (blueprint.basePart) {
      this.registerBatch(
        blueprint.basePart.batchKey,
        blueprint.basePart.geometry,
        blueprint.basePart.materialOptions,
        blueprint.basePart.capacity ?? this._initialBatchCapacity
      );
    }
    for (const part of blueprint.parts) {
      this.registerBatch(
        part.batchKey,
        part.geometry,
        part.materialOptions,
        part.capacity ?? this._initialBatchCapacity
      );
    }
    return this;
  }

  /**
   * Add a hierarchical `WebniteAssembly` instance to the scene and virtualized GPU pipeline.
   * All shared part placements automatically batch into 1 GPU indirect draw call per shared part!
   */
  public addAssembly(assembly: WebniteAssembly): this {
    if (this._assemblies.has(assembly)) return this;
    this._assemblies.add(assembly);
    if (!assembly.staticTransform) {
      this.scene.add(assembly);
    }
    assembly.syncChildren();
    this.addMany(assembly._childMeshes);
    return this;
  }

  /** Add multiple `WebniteAssembly` instances in a single batched pass. */
  public addAssemblies(assemblies: readonly WebniteAssembly[]): this {
    const allChildren: WebniteMesh[] = [];
    for (const asm of assemblies) {
      if (this._assemblies.has(asm)) continue;
      this._assemblies.add(asm);
      if (!asm.staticTransform) {
        this.scene.add(asm);
      }
      asm.syncChildren();
      for (const ch of asm._childMeshes) allChildren.push(ch);
    }
    if (allChildren.length > 0) {
      this.addMany(allChildren);
    }
    return this;
  }

  /** Remove a `WebniteAssembly` instance and all of its composed part handles cleanly. */
  public removeAssembly(assembly: WebniteAssembly): this {
    if (!this._assemblies.has(assembly)) return this;
    this._assemblies.delete(assembly);
    if (assembly.parent === this.scene) {
      this.scene.remove(assembly);
    }
    for (const ch of assembly._childMeshes) {
      this.remove(ch);
    }
    return this;
  }

  /** Add a WebniteMesh instance to the scene and virtualized GPU pipeline. */
  public add(mesh: WebniteMesh): this {
    if (this._meshToBatchKey.has(mesh)) return this;
    if (!mesh.staticTransform) {
      this.scene.add(mesh);
    }

    const key = mesh.batchKey;
    const existing = this._batches.get(key);

    if (!existing) {
      const batch = this._createBatch(
        key,
        mesh.geometry,
        mesh.materialOptions,
        [mesh],
        this._initialBatchCapacity,
        false
      );
      this._batches.set(key, batch);
      this._instanceLayoutDirty = true;
    } else {
      const prevLen = existing.instances.length;
      existing.instances.push(mesh);
      existing.dirty = true;
      existing.prevSyncedFrames = 0;
      if (prevLen === 0 || existing.allStatic) {
        this._instanceLayoutDirty = true;
      }
      if (!mesh.staticTransform) {
        if (existing.allStatic) this._instanceLayoutDirty = true;
        existing.allStatic = false;
      } else if (prevLen === 0) {
        existing.allStatic = true;
      }
      if (existing.instances.length > existing.capacity) {
        existing.capacity = Math.max(existing.capacity * 2, existing.instances.length);
        this._instanceLayoutDirty = true;
      }
      existing.proxyMesh.visible = this._enabled;
    }

    this._megaMetaDirty = true;
    this._meshToBatchKey.set(mesh, key);
    this._revision++;
    const targetBatch = this._batches.get(key);
    if (targetBatch && targetBatch.materialOptions.giProxy !== false) {
      if (mesh.staticTransform) {
        this._staticProxyRevision++;
      }
      this._hasDynamicProxyCache = null;
    }
    return this;
  }

  /** Add multiple WebniteMesh instances at once (avoids incremental batch reallocations). */
  public addMany(meshes: WebniteMesh[]): this {
    const grouped = new Map<string, WebniteMesh[]>();
    for (const m of meshes) {
      if (this._meshToBatchKey.has(m)) continue;
      if (!m.staticTransform) {
        this.scene.add(m);
      }
      let list = grouped.get(m.batchKey);
      if (!list) {
        list = [];
        grouped.set(m.batchKey, list);
      }
      list.push(m);
    }

    for (const [key, list] of grouped) {
      const existing = this._batches.get(key);
      if (!existing) {
        const cap = Math.max(
          this._initialBatchCapacity,
          1 << Math.ceil(Math.log2(Math.max(1, list.length)))
        );
        const batch = this._createBatch(
          key,
          list[0].geometry,
          list[0].materialOptions,
          list,
          cap,
          false
        );
        this._batches.set(key, batch);
        this._instanceLayoutDirty = true;
      } else {
        const prevLen = existing.instances.length;
        if (prevLen === 0 || existing.allStatic) {
          this._instanceLayoutDirty = true;
        }
        for (let i = 0; i < list.length; i++) {
          const m = list[i];
          existing.instances.push(m);
          if (!m.staticTransform) {
            if (existing.allStatic) this._instanceLayoutDirty = true;
            existing.allStatic = false;
          }
        }
        if (prevLen === 0 && existing.instances.every((m) => m.staticTransform)) {
          existing.allStatic = true;
        }
        existing.dirty = true;
        existing.prevSyncedFrames = 0;
        if (existing.instances.length > existing.capacity) {
          existing.capacity = Math.max(
            existing.capacity * 2,
            1 << Math.ceil(Math.log2(existing.instances.length))
          );
          this._instanceLayoutDirty = true;
        }
        existing.proxyMesh.visible = this._enabled && existing.instances.length > 0;
      }
      for (const m of list) {
        this._meshToBatchKey.set(m, key);
      }
    }

    if (grouped.size > 0) {
      this._megaMetaDirty = true;
      this._revision++;
      let touchedGiProxy = false;
      for (const key of grouped.keys()) {
        const b = this._batches.get(key);
        if (b && b.materialOptions.giProxy !== false) {
          touchedGiProxy = true;
          break;
        }
      }
      if (touchedGiProxy) {
        this._staticProxyRevision++;
        this._hasDynamicProxyCache = null;
      }
    }

    return this;
  }

  /** Remove a WebniteMesh instance from the virtualized pipeline. */
  public remove(mesh: WebniteMesh): this {
    const key = this._meshToBatchKey.get(mesh);
    if (!key) return this;
    if (mesh.parent === this.scene) {
      this.scene.remove(mesh);
    }
    this._meshToBatchKey.delete(mesh);

    const batch = this._batches.get(key);
    if (batch) {
      const hadGiProxy = batch.materialOptions.giProxy !== false;
      batch.instances = batch.instances.filter((m) => m !== mesh);
      batch.dirty = true;
      batch.prevSyncedFrames = 0;
      if (batch.instances.length === 0) {
        if (batch.preRegistered) {
          this._syncDrawGroupVisibility(batch.drawGroup);
        } else {
          this._destroyBatch(batch);
          this._batches.delete(key);
          this._instanceLayoutDirty = true;
        }
      }
      if (hadGiProxy) {
        this._staticProxyRevision++;
        this._hasDynamicProxyCache = null;
      }
      this._megaMetaDirty = true;
    }
    this._revision++;
    return this;
  }

  /** Switch visualization / debug shading mode across all Webnite meshes instantaneously. */
  public setVisualizationMode(mode: VisualizationMode): void {
    this._vizMode = mode;
    for (const group of this._drawGroups.values()) {
      group.materialHandle.setVisualizationMode(mode);
    }
  }

  public getVisualizationMode(): VisualizationMode {
    return this._vizMode;
  }

  /** Total unique consolidated material DrawGroups currently registered. */
  public getDrawGroupCount(): number {
    return this._drawGroups.size;
  }

  /**
   * Enable or disable all Webnite compute passes and proxy meshes as a unit
   * (e.g. toggling between virtualized Realism geometry and a simplified stylized mode).
   */
  public setEnabled(enabled: boolean): void {
    if (this._enabled === enabled) return;
    this._enabled = enabled;
    this._revision++;
    this._staticProxyRevision++;
    this._hasDynamicProxyCache = null;
    for (const group of this._drawGroups.values()) {
      this._syncDrawGroupVisibility(group);
    }
    if (!enabled) {
      this._stats.renderedClusters = 0;
      this._stats.renderedTriangles = 0;
      this._stats.drawCalls = 0;
    }
  }

  public isEnabled(): boolean {
    return this._enabled;
  }

  /** Latest GPU-verified telemetry snapshot. */
  public getStats(): Readonly<WebniteStats> {
    return this._stats;
  }

  /** Monotonic revision counter incremented whenever batches/instances/enabled state changes. */
  public getRevision(): number {
    return this._revision;
  }

  /**
   * Monotonic revision counter incremented only when GI-participating static batches/instances
   * or enabled state change. Lets external GI engines (e.g. WebLumen) skip redundant 20k-instance
   * proxy rescans when only non-GI or dynamic batches exist.
   */
  public getStaticProxyRevision(): number {
    return this._staticProxyRevision;
  }

  /**
   * Returns `true` only when at least one active GI-participating batch (`giProxy !== false`)
   * contains dynamic (`staticTransform === false`) instances. Cached O(1) in steady state.
   */
  public hasDynamicProxyBatches(): boolean {
    if (!this._enabled) return false;
    if (this._hasDynamicProxyCache !== null) return this._hasDynamicProxyCache;
    let found = false;
    for (const batch of this._batches.values()) {
      if (batch.instances.length === 0) continue;
      if (batch.materialOptions.giProxy === false) continue;
      if (!batch.allStatic) {
        found = true;
        break;
      }
    }
    this._hasDynamicProxyCache = found;
    return found;
  }

  /** Whether per-instance previous-frame motion vector tracking is enabled. */
  public isVelocityEnabled(): boolean {
    return this._enableVelocity;
  }

  /**
   * Export coarse world-space proxy metadata (root-level cluster bounding spheres + active
   * instance transforms & representative material colors) for external GI / occlusion /
   * physics systems such as WebLumen without coupling Webnite to any lighting pipeline.
   *
   * Pass `filter = 'static'` or `'dynamic'` to avoid iterating & allocating instances for
   * batches whose transform category does not need to be re-extracted.
   */
  public getCoarseProxyBatches(
    filter: 'all' | 'static' | 'dynamic' = 'all'
  ): WebniteCoarseProxyBatch[] {
    if (!this._enabled) return [];
    const out: WebniteCoarseProxyBatch[] = [];
    for (const batch of this._batches.values()) {
      if (batch.instances.length === 0) continue;
      if (batch.materialOptions.giProxy === false) continue;
      if (filter === 'static' && !batch.allStatic) continue;
      if (filter === 'dynamic' && batch.allStatic) continue;
      const instances: WebniteCoarseProxyInstance[] = [];
      for (let i = 0; i < batch.instances.length; i++) {
        const inst = batch.instances[i];
        if (!inst.visible) continue;
        if (inst.matrixAutoUpdate || inst.matrixWorldNeedsUpdate) {
          inst.updateWorldMatrix(true, false);
        }
        instances.push({
          mesh: inst,
          matrixWorld: inst.matrixWorld,
          color: inst.color,
          visible: inst.visible,
          customParam: inst.customParam,
        });
      }
      if (instances.length === 0) continue;
      out.push({
        batchKey: batch.key,
        geometry: batch.geometry,
        localBounds: batch.geometry.bounds,
        coarseClusterBounds: batch.geometry.getCoarseBounds(),
        albedoTint: batch.albedoTint,
        emissiveColor: batch.emissiveColor,
        emissiveIntensity: batch.materialOptions.emissiveIntensity ?? 0,
        useInstanceColor: batch.materialOptions.useInstanceColor === true,
        castShadow: Boolean(batch.materialOptions.castShadow),
        giProxy: true,
        allStatic: batch.allStatic,
        instances,
      });
    }
    return out;
  }

  /**
   * Run the unified 4-pass global GPU culling, exact complexity budget solver, and crack-free
   * DAG cut compaction compute pipeline across ALL batches in a single command batch.
   * Call immediately before `renderer.render(scene, camera)`.
   */
  public update(renderer: WebGPURenderer, camera: THREE.PerspectiveCamera): void {
    if (!this._enabled || this._batches.size === 0) return;

    // 1. Update camera frustum planes & projection scale (unless frozen for debug inspection)
    camera.updateMatrixWorld();
    renderer.getSize(this._renderSize);
    const viewportHeight = Math.max(1, this._renderSize.y * renderer.getPixelRatio());
    const projScale = camera.projectionMatrix.elements[5] * viewportHeight * 0.5;
    const isReversedDepth = Boolean((renderer as any).reversedDepth);

    camera.getWorldPosition(this._currCamPos);
    camera.getWorldDirection(this._currCamDir);
    this._projScreenMatrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this._currProjScaleUV.set(
      Math.abs(camera.projectionMatrix.elements[0]) * 0.5,
      Math.abs(camera.projectionMatrix.elements[5]) * 0.5
    );

    if (!this.freezeCulling || !this._hasFrozenPose) {
      this._frozenCamPos.copy(this._currCamPos);
      this._frustum.setFromProjectionMatrix(
        this._projScreenMatrix,
        camera.coordinateSystem,
        isReversedDepth
      );
      for (let i = 0; i < 6; i++) {
        const pl = this._frustum.planes[i];
        this._frozenFrustumPlanes[i].set(pl.normal.x, pl.normal.y, pl.normal.z, pl.constant);
      }
      this._frozenProjScale = projScale;
      this._hasFrozenPose = true;
    }

    this._globalState.uCameraPos.value.copy(this._frozenCamPos);
    this._globalState.uProjScale.value = this._frozenProjScale;
    for (let i = 0; i < 6; i++) {
      this._globalState.uFrustumPlanes[i].value.copy(this._frozenFrustumPlanes[i]);
    }

    // 1b. Configure conservative previous-frame Hi-Z occlusion culling (guard teleports & resizes)
    let hizBuildPasses: readonly any[] | null = null;
    const hasValidDepthSource =
      this.occlusionCulling &&
      this._occlusionDepthTex !== null &&
      this._occlusionDepthW > 0 &&
      this._occlusionDepthH > 0;

    if (this.freezeCulling && this._hasFrozenPose) {
      this._globalState.uEnableOcclusionCull.value = this._frozenOcclusionActive ? 1 : 0;
    } else if (hasValidDepthSource && this._hasPrevHiZPose) {
      const sameDims =
        this._occlusionDepthW === this._prevHiZW && this._occlusionDepthH === this._prevHiZH;
      const camJump = this._currCamPos.distanceTo(this._prevHiZCamPos);
      const dirDot = this._currCamDir.dot(this._prevHiZCamDir);
      if (sameDims && camJump < 30.0 && dirDot > 0.65) {
        this._globalState.hizPyramid.setDepthTexture(
          this._occlusionDepthTex,
          this._occlusionDepthW,
          this._occlusionDepthH,
          isReversedDepth
        );
        hizBuildPasses = this._globalState.hizPyramid.getBuildComputePasses();
        this._globalState.uPrevViewProj.value.copy(this._prevHiZViewProj);
        this._globalState.uPrevCameraPos.value.copy(this._prevHiZCamPos);
        this._globalState.uPrevProjScaleUV.value.copy(this._prevHiZProjScaleUV);
        this._globalState.uHizDepthBias.value = this.hizDepthBias;
        this._globalState.uReversedDepth.value = isReversedDepth ? 1 : 0;
        this._globalState.uEnableOcclusionCull.value = hizBuildPasses ? 1 : 0;
        this._frozenOcclusionActive = Boolean(hizBuildPasses);
      } else {
        this._globalState.uEnableOcclusionCull.value = 0;
        this._frozenOcclusionActive = false;
      }
    } else {
      this._globalState.uEnableOcclusionCull.value = 0;
      this._frozenOcclusionActive = false;
    }

    if (!this.freezeCulling) {
      this._prevHiZViewProj.copy(this._projScreenMatrix);
      this._prevHiZCamPos.copy(this._currCamPos);
      this._prevHiZCamDir.copy(this._currCamDir);
      this._prevHiZProjScaleUV.copy(this._currProjScaleUV);
      this._prevHiZW = this._occlusionDepthW;
      this._prevHiZH = this._occlusionDepthH;
      this._hasPrevHiZPose = this._occlusionDepthTex !== null && this._occlusionDepthW > 0;
    }

    // 2. Sync complexity budget & culling uniforms
    const effectiveBudget = this.budget.effectiveTriangleBudget;
    this._globalState.uTriangleBudget.value = effectiveBudget;
    this._globalState.uMinErrorBin.value = errorToBin(this.budget.minErrorPixels);
    this._globalState.uBudgetMode.value = this.budget.mode === 'fixed-error' ? 1 : 0;
    this._globalState.uFixedErrorPx.value = this.budget.fixedErrorPixels;
    this._globalState.uEnableFrustumCull.value = this.frustumCulling ? 1 : 0;
    this._globalState.uEnableBackfaceCull.value = this.backfaceCulling ? 1 : 0;
    this._globalState.uMinScreenSizePx.value = Math.max(0, this.minScreenSizePx);
    this._globalState.uShadowGuardRadius.value = Math.max(0, this.shadowCasterGuardRadius);

    // 3. Repack global instance slices cleanly whenever batches grow/change
    //    (groups static batches first and dynamic batches contiguously at the tail so
    //     steady-state per-frame GPU uploads touch ONLY the tiny dynamic tail range!)
    if (this._instanceLayoutDirty) {
      this._repackInstanceLayout();
    }

    // 4. Sync dirty/dynamic instance transforms into the unified global instance mega-buffer
    const dataArr = this._globalState.globalInstanceDataArray;
    const prevArr = this._globalState.globalPrevInstanceDataArray;
    const floatStride = INSTANCE_VEC4_STRIDE * 4; // 24 floats per instance
    const prevFloatStride = PREV_INSTANCE_VEC4_STRIDE * 4; // 16 floats per instance

    let minDirtyInst = MAX_MEGA_INSTANCES;
    let maxDirtyInst = 0;
    let minDirtyPrev = MAX_MEGA_INSTANCES;
    let maxDirtyPrev = 0;

    let totalVirtualizedTris = 0;
    let totalInstanceClusters = 0;
    const activeDrawGroups = this._activeDrawGroupsScratch;
    activeDrawGroups.clear();

    for (const batch of this._batches.values()) {
      const count = batch.instances.length;
      if (count === 0) {
        continue;
      }

      const needsFullSync = !batch.allStatic || batch.dirty;
      const needsPrevSettle =
        !needsFullSync && prevArr !== null && batch.prevSyncedFrames < 2;

      if (needsFullSync) {
        const instStart = batch.instStart;
        const maxWrite = Math.min(count, Math.max(0, MAX_MEGA_INSTANCES - instStart));
        let visibleInBatch = 0;
        let allStatic = true;

        for (let i = 0; i < maxWrite; i++) {
          const inst = batch.instances[i];
          if (!inst.staticTransform) allStatic = false;
          if (inst.matrixAutoUpdate || inst.matrixWorldNeedsUpdate) {
            inst.updateWorldMatrix(true, false);
          }
          const e = inst.matrixWorld.elements;
          const globalIdx = instStart + i;
          const base = globalIdx * floatStride;
          dataArr.set(e, base);

          if (prevArr) {
            let prevMat = this._prevWorldMatrices.get(inst);
            const prevBase = globalIdx * prevFloatStride;
            if (!prevMat) {
              prevMat = new Float32Array(16);
              prevMat.set(e);
              this._prevWorldMatrices.set(inst, prevMat);
              prevArr.set(e, prevBase);
            } else {
              prevArr.set(prevMat, prevBase);
              prevMat.set(e);
            }
          }

          const sx = Math.hypot(e[0], e[1], e[2]);
          const sy = Math.hypot(e[4], e[5], e[6]);
          const sz = Math.hypot(e[8], e[9], e[10]);
          const maxScale = Math.max(sx, sy, sz, 1e-5);

          const isVis = inst.visible ? 1.0 : 0.0;
          dataArr[base + 16] = maxScale;
          dataArr[base + 17] = Math.max(0.01, inst.importance);
          dataArr[base + 18] = isVis;
          dataArr[base + 19] = i;
          dataArr[base + 20] = inst.color.r;
          dataArr[base + 21] = inst.color.g;
          dataArr[base + 22] = inst.color.b;
          dataArr[base + 23] = inst.customParam;

          if (inst.visible) visibleInBatch++;
        }

        const prevVis = batch.cachedVisibleCount;
        if (batch.allStatic !== allStatic && batch.materialOptions.giProxy !== false) {
          this._hasDynamicProxyCache = null;
          this._staticProxyRevision++;
        }
        batch.allStatic = allStatic;
        batch.dirty = false;
        batch.prevSyncedFrames = allStatic ? 1 : 0;
        batch.cachedVisibleCount = visibleInBatch;
        batch.cachedVirtualizedTris = visibleInBatch * batch.geometry.lod0TriangleCount;
        batch.cachedInstanceClusters = visibleInBatch * batch.geometry.clusterCount;
        if ((prevVis === 0) !== (visibleInBatch === 0)) {
          this._megaMetaDirty = true;
        }

        if (maxWrite > 0) {
          if (instStart < minDirtyInst) minDirtyInst = instStart;
          if (instStart + maxWrite > maxDirtyInst) maxDirtyInst = instStart + maxWrite;
          if (prevArr) {
            if (instStart < minDirtyPrev) minDirtyPrev = instStart;
            if (instStart + maxWrite > maxDirtyPrev) maxDirtyPrev = instStart + maxWrite;
          }
        }
      } else if (needsPrevSettle && prevArr) {
        const instStart = batch.instStart;
        const maxWrite = Math.min(count, Math.max(0, MAX_MEGA_INSTANCES - instStart));
        for (let i = 0; i < maxWrite; i++) {
          const globalIdx = instStart + i;
          const base = globalIdx * floatStride;
          const prevBase = globalIdx * prevFloatStride;
          for (let j = 0; j < 16; j++) {
            prevArr[prevBase + j] = dataArr[base + j];
          }
        }
        batch.prevSyncedFrames++;
        if (maxWrite > 0) {
          if (instStart < minDirtyPrev) minDirtyPrev = instStart;
          if (instStart + maxWrite > maxDirtyPrev) maxDirtyPrev = instStart + maxWrite;
        }
      }

      if (batch.cachedVisibleCount === 0) {
        continue;
      }

      totalVirtualizedTris += batch.cachedVirtualizedTris;
      totalInstanceClusters += batch.cachedInstanceClusters;
      activeDrawGroups.add(batch.drawGroup);
    }

    for (const group of this._drawGroups.values()) {
      group.proxyMesh.visible = activeDrawGroups.has(group);
    }
    const activeDrawCalls = activeDrawGroups.size;

    if (maxDirtyInst > minDirtyInst) {
      this._globalState.globalInstanceBuffer.addUpdateRange(
        minDirtyInst * floatStride,
        (maxDirtyInst - minDirtyInst) * floatStride
      );
      this._globalState.globalInstanceBuffer.needsUpdate = true;
    }
    if (this._globalState.globalPrevInstanceBuffer && maxDirtyPrev > minDirtyPrev) {
      this._globalState.globalPrevInstanceBuffer.addUpdateRange(
        minDirtyPrev * prevFloatStride,
        (maxDirtyPrev - minDirtyPrev) * prevFloatStride
      );
      this._globalState.globalPrevInstanceBuffer.needsUpdate = true;
    }

    this._stats.virtualizedTriangles = totalVirtualizedTris;
    this._stats.totalInstanceClusters = totalInstanceClusters;
    this._stats.targetTriangleBudget = effectiveBudget;
    this._stats.drawCalls = activeDrawCalls;

    if (activeDrawCalls === 0) {
      this._stats.renderedClusters = 0;
      this._stats.renderedTriangles = 0;
      return;
    }

    // 5. Rebuild active batch metadata table only when batch topology / active counts change
    if (this._megaMetaDirty) {
      this._rebuildBatchMetaTable();
    }

    if (this._cachedActiveBatchCount === 0 || this._cachedTotalWorkItems === 0) {
      return;
    }

    // 6. Encode Hi-Z pyramid + ONLY 4 global compute dispatches across ALL batches!
    this._globalState.uActiveBatchCount.value = this._cachedActiveBatchCount;
    this._globalState.uMaxBatchSlot.value = this._nextDrawSlot;
    this._globalState.uTotalWorkItems.value = this._cachedTotalWorkItems;

    this._globalState.resetAllCompute.count = Math.max(256, this._nextDrawSlot);
    this._globalState.histogramAllCompute.count = this._cachedTotalWorkItems;
    this._globalState.selectAllCompute.count = this._cachedTotalWorkItems;

    const computeQueue: any[] = hizBuildPasses
      ? [
          ...hizBuildPasses,
          this._globalState.resetAllCompute,
          this._globalState.histogramAllCompute,
          this._globalState.solveBudgetCompute,
          this._globalState.selectAllCompute,
        ]
      : [
          this._globalState.resetAllCompute,
          this._globalState.histogramAllCompute,
          this._globalState.solveBudgetCompute,
          this._globalState.selectAllCompute,
        ];
    renderer.compute(computeQueue);

    // 7. Periodic non-blocking async telemetry readback for HUD & benchmark harness
    this._frameCounter++;
    if (
      !this._readbackInFlight &&
      this.statsReadbackInterval > 0 &&
      this._frameCounter % this.statsReadbackInterval === 0
    ) {
      this._scheduleStatsReadback(renderer);
    }
  }

  /** Force an immediate awaited GPU telemetry readback (ideal for automated benchmark tests). */
  public async readbackStatsAsync(renderer: WebGPURenderer): Promise<Readonly<WebniteStats>> {
    const [statsBuf, resFloatBuf] = await Promise.all([
      renderer.getArrayBufferAsync(this._globalState.globalStatsBuffer),
      renderer.getArrayBufferAsync(this._globalState.budgetResultFloatBuffer),
    ]);

    const statsU32 = new Uint32Array(statsBuf);
    const resF32 = new Float32Array(resFloatBuf);

    this._stats.renderedClusters = statsU32[0];
    this._stats.renderedTriangles = statsU32[1];
    this._stats.culledFrustum = statsU32[2];
    this._stats.culledBackface = statsU32[3];
    this._stats.culledOcclusion = statsU32[4] ?? 0;
    this._stats.culledSmallFeature = statsU32[5] ?? 0;
    this._stats.resolvedErrorThreshold = resF32[0];
    this._stats.lod0VisibleTriangles = statsU32[8] ?? 0;

    return this._stats;
  }

  /** Cleanly dispose all proxy draw meshes and materials. */
  public dispose(): void {
    for (const batch of this._batches.values()) {
      this._destroyBatch(batch);
    }
    this._batches.clear();
    this._drawGroups.clear();
    this._meshToBatchKey.clear();
    this._assemblies.clear();
    this._geometryClusterOffsets.clear();
    this._geometryMegaDrawMetaOffsets.clear();
    this._freeDrawSlots.length = 0;
    this._nextDrawSlot = 0;
  }

  private _scheduleStatsReadback(renderer: WebGPURenderer): void {
    this._readbackInFlight = true;
    this.readbackStatsAsync(renderer)
      .catch(() => {
        // Ignore transient readback cancellations on resize/disposal
      })
      .finally(() => {
        this._readbackInFlight = false;
      });
  }

  private _uploadGeometryClusters(geometry: WebniteGeometry): number {
    const existing = this._geometryClusterOffsets.get(geometry);
    if (existing !== undefined) return existing;

    const vec4Count = 1 + geometry.clusterCount * CLUSTER_VEC4_STRIDE;
    if (this._clusterVec4Cursor + vec4Count > MAX_MEGA_CLUSTER_VEC4S) {
      throw new Error(
        `Webnite mega cluster pool overflow (${this._clusterVec4Cursor + vec4Count} > ${MAX_MEGA_CLUSTER_VEC4S})`
      );
    }

    const startVec4 = this._clusterVec4Cursor;
    this._clusterVec4Cursor += vec4Count;

    const dst = this._globalState.globalClusterDataArray;
    const dstFloatOff = startVec4 * 4;
    dst[dstFloatOff + 0] = geometry.bounds.cx;
    dst[dstFloatOff + 1] = geometry.bounds.cy;
    dst[dstFloatOff + 2] = geometry.bounds.cz;
    dst[dstFloatOff + 3] = Math.max(0.01, geometry.bounds.radius);

    const src = geometry.clusterFloatBuffer.array as Float32Array;
    dst.set(src, dstFloatOff + 4);

    this._globalState.globalClusterBuffer.addUpdateRange(dstFloatOff, vec4Count * 4);
    this._globalState.globalClusterBuffer.needsUpdate = true;

    this._geometryClusterOffsets.set(geometry, startVec4);
    return startVec4;
  }

  /**
   * Deduplicated upload of a `WebniteGeometry`'s vertices, vertex-shifted cluster indices,
   * and index-shifted cluster draw metadata into the unified mega-geometry pools.
   * Returns `drawMetaStart` (cluster offset) on success, or `null` to fall back cleanly
   * to a standalone per-batch DrawGroup if the mega-geometry pool is full.
   */
  private _uploadGeometryMega(geometry: WebniteGeometry): number | null {
    if (this._geometryMegaDrawMetaOffsets.has(geometry)) {
      return this._geometryMegaDrawMetaOffsets.get(geometry)!;
    }

    const vCount = geometry.vertexCount;
    const iCount = geometry.clusterIndicesBuffer.count;
    const cCount = geometry.clusterCount;

    if (
      this._megaVertexCursor + vCount > this._globalState.maxMegaVertices ||
      this._megaIndexCursor + iCount > this._globalState.maxMegaClusterIndices ||
      this._megaDrawClusterCursor + cCount > this._globalState.maxMegaDrawClusters
    ) {
      if (!this._warnedMegaGeoOverflow) {
        this._warnedMegaGeoOverflow = true;
        console.warn(
          `[Webnite] Mega-geometry pool capacity reached (verts=${this._megaVertexCursor + vCount}/${this._globalState.maxMegaVertices}, indices=${this._megaIndexCursor + iCount}/${this._globalState.maxMegaClusterIndices}, clusters=${this._megaDrawClusterCursor + cCount}/${this._globalState.maxMegaDrawClusters}); falling back to standalone draw group for extra assets.`
        );
      }
      this._geometryMegaDrawMetaOffsets.set(geometry, null);
      return null;
    }

    const vertStart = this._megaVertexCursor;
    const idxStart = this._megaIndexCursor;
    const drawMetaStart = this._megaDrawClusterCursor;

    this._megaVertexCursor += vCount;
    this._megaIndexCursor += iCount;
    this._megaDrawClusterCursor += cCount;

    // 1. Copy interleaved vertex vec4s verbatim
    const srcVerts = geometry.vertexBuffer.array as Float32Array;
    const dstVerts = this._globalState.globalVertexDataArray;
    const vFloatOff = vertStart * VERTEX_VEC4_STRIDE * 4;
    dstVerts.set(srcVerts, vFloatOff);
    this._globalState.globalVertexBuffer.addUpdateRange(vFloatOff, srcVerts.length);
    this._globalState.globalVertexBuffer.needsUpdate = true;

    // 2. Copy cluster indices pre-shifted by `+ vertStart` (zero vertex shader overhead!)
    const srcIdx = geometry.clusterIndicesBuffer.array as Uint32Array;
    const dstIdx = this._globalState.globalClusterIndicesDataArray;
    for (let i = 0; i < iCount; i++) {
      dstIdx[idxStart + i] = srcIdx[i] + vertStart;
    }
    this._globalState.globalClusterIndicesBuffer.addUpdateRange(idxStart, iCount);
    this._globalState.globalClusterIndicesBuffer.needsUpdate = true;

    // 3. Copy cluster draw metadata with `indexOffset` pre-shifted by `+ idxStart`
    const srcMeta = geometry.clusterDrawMetaBuffer.array as Uint32Array;
    const dstMeta = this._globalState.globalDrawMetaDataArray;
    const mOff = drawMetaStart * 4;
    for (let c = 0; c < cCount; c++) {
      const s = c * 4;
      const d = mOff + s;
      dstMeta[d + 0] = srcMeta[s + 0] + idxStart;
      dstMeta[d + 1] = srcMeta[s + 1];
      dstMeta[d + 2] = srcMeta[s + 2];
      dstMeta[d + 3] = srcMeta[s + 3];
    }
    this._globalState.globalDrawMetaBuffer.addUpdateRange(mOff, cCount * 4);
    this._globalState.globalDrawMetaBuffer.needsUpdate = true;

    this._geometryMegaDrawMetaOffsets.set(geometry, drawMetaStart);
    return drawMetaStart;
  }

  private _syncDrawGroupVisibility(group: DrawGroup): void {
    if (!this._enabled) {
      group.proxyMesh.visible = false;
      return;
    }
    for (const b of group.batches) {
      if (b.instances.length > 0 && (b.dirty || b.cachedVisibleCount > 0)) {
        group.proxyMesh.visible = true;
        return;
      }
    }
    group.proxyMesh.visible = false;
  }

  private _repackInstanceLayout(): void {
    // Pack static batches tightly at exact `instances.length` (zero wasted capacity padding!)
    // and pack active dynamic batches contiguously at the tail so per-frame dirty range
    // uploads cover ONLY the small dynamic tail! Skip 0-instance pre-registered batches.
    let cursor = 0;
    for (const passStatic of [true, false]) {
      for (const batch of this._batches.values()) {
        if (batch.instances.length === 0) {
          batch.instStart = 0;
          continue;
        }
        if (batch.allStatic !== passStatic) continue;
        const alloc = passStatic ? batch.instances.length : Math.max(batch.capacity, batch.instances.length);
        batch.instStart = cursor;
        cursor += alloc;
        batch.dirty = true;
        batch.prevSyncedFrames = 0;
      }
    }
    if (cursor > MAX_MEGA_INSTANCES) {
      console.error(
        `[Webnite] Mega instance pool exceeded (${cursor} > ${MAX_MEGA_INSTANCES}); some batches will be clipped.`
      );
    }
    this._instanceLayoutDirty = false;
    this._megaMetaDirty = true;
  }

  private _rebuildBatchMetaTable(): void {
    const active: AssetBatch[] = [];
    const groupWorkTotals = new Map<DrawGroup, number>();
    let totalWork = 0;

    for (const batch of this._batches.values()) {
      if (batch.instances.length === 0 || batch.cachedVisibleCount === 0) continue;
      if (active.length >= MAX_MEGA_BATCHES) break;
      const w = batch.instances.length * batch.geometry.clusterCount;
      active.push(batch);
      totalWork += w;
      groupWorkTotals.set(batch.drawGroup, (groupWorkTotals.get(batch.drawGroup) ?? 0) + w);
    }

    // Allocate one contiguous [visStart .. visStart + visCap) slice per active DrawGroup so
    // all batches sharing a material atomically compact into the SAME indirect draw buffer slice!
    const visScale =
      totalWork > MAX_MEGA_VISIBLE_CLUSTERS ? MAX_MEGA_VISIBLE_CLUSTERS / totalWork : 1.0;
    const groupVisSlice = new Map<DrawGroup, { visStart: number; visCap: number }>();
    let visCursor = 0;
    for (const [group, gWork] of groupWorkTotals) {
      const remainingVis = Math.max(1, MAX_MEGA_VISIBLE_CLUSTERS - visCursor);
      const visCap = Math.min(remainingVis, Math.max(1, Math.floor(gWork * visScale)));
      const visStart = visCursor;
      visCursor = Math.min(MAX_MEGA_VISIBLE_CLUSTERS, visCursor + visCap);
      group.materialHandle.uVisOffset.value = visStart;
      groupVisSlice.set(group, { visStart, visCap });
    }

    const meta = this._globalState.batchMetaDataArray;
    const strideU32 = BATCH_META_UVEC4_STRIDE * 4; // 12 uints (3 uvec4s) per active batch
    let workCursor = 0;

    for (let i = 0; i < active.length; i++) {
      const b = active[i];
      const workItems = b.instances.length * b.geometry.clusterCount;
      const workStart = workCursor;
      const workEnd = workStart + workItems;
      workCursor = workEnd;

      const slice = groupVisSlice.get(b.drawGroup)!;
      const off = i * strideU32;
      meta[off + 0] = workStart;
      meta[off + 1] = workEnd;
      meta[off + 2] = b.clusterVec4Start;
      meta[off + 3] = b.geometry.clusterCount;
      meta[off + 4] = b.instStart;
      meta[off + 5] = slice.visStart;
      meta[off + 6] = slice.visCap;
      meta[off + 7] = b.packedFlags;
      meta[off + 8] = b.drawMetaStart;
      meta[off + 9] = 0;
      meta[off + 10] = 0;
      meta[off + 11] = 0;
    }

    this._cachedActiveBatchCount = active.length;
    this._cachedTotalWorkItems = workCursor;
    this._megaMetaDirty = false;

    if (active.length > 0) {
      this._globalState.batchMetaBuffer.addUpdateRange(0, active.length * strideU32);
      this._globalState.batchMetaBuffer.needsUpdate = true;
    }
  }

  private _acquireDrawGroup(
    key: string,
    geometry: WebniteGeometry,
    materialOptions: WebniteMaterialOptions,
    isMega: boolean
  ): DrawGroup {
    const signature = isMega
      ? computeMaterialGroupSignature(materialOptions)
      : `standalone:${key}:${this._nextDrawSlot}`;

    if (isMega) {
      const existing = this._drawGroups.get(signature);
      if (existing) return existing;
    }

    const drawSlot =
      this._freeDrawSlots.length > 0 ? this._freeDrawSlots.pop()! : this._nextDrawSlot++;
    if (drawSlot >= MAX_MEGA_BATCHES) {
      throw new Error(`Webnite mega draw-group limit exceeded (${MAX_MEGA_BATCHES})`);
    }

    const effectiveMaterialOptions: WebniteMaterialOptions = this._globalState
      .globalPrevInstanceBuffer
      ? {
          ...materialOptions,
          prevInstanceBuffer: this._globalState.globalPrevInstanceBuffer,
        }
      : materialOptions;

    const geoSource = isMega ? this._globalState.megaGeometrySource : geometry;
    const materialHandle = createWebniteMaterial(
      geoSource,
      this._globalState.globalVisibleClustersBuffer,
      this._globalState.globalInstanceBuffer,
      MAX_MEGA_VISIBLE_CLUSTERS,
      MAX_MEGA_INSTANCES,
      effectiveMaterialOptions
    );
    materialHandle.setVisualizationMode(this._vizMode);

    // Single proxy BufferGeometry driven by byte-offset indirect draw into globalIndirectBuffer!
    const proxyGeometry = new THREE.BufferGeometry();
    proxyGeometry.setDrawRange(0, MAX_CLUSTER_TRIANGLES * 3);
    proxyGeometry.setIndirect(this._globalState.globalIndirectBuffer, drawSlot * 16);

    const proxyMesh = new THREE.Mesh(proxyGeometry, materialHandle.material);
    proxyMesh.name = `WebniteBatch[${key}]`;
    proxyMesh.visible = false;
    proxyMesh.castShadow = Boolean(materialOptions.castShadow);
    proxyMesh.receiveShadow = Boolean(materialOptions.receiveShadow);
    proxyMesh.frustumCulled = false;
    proxyMesh.matrixAutoUpdate = false;
    proxyMesh.matrix.identity();
    proxyMesh.matrixWorld.identity();

    this.scene.add(proxyMesh);

    const group: DrawGroup = {
      signature,
      drawSlot,
      isMega,
      materialHandle,
      proxyGeometry,
      proxyMesh,
      batches: new Set(),
    };
    this._drawGroups.set(signature, group);
    return group;
  }

  private _createBatch(
    key: string,
    geometry: WebniteGeometry,
    materialOptions: WebniteMaterialOptions,
    instances: WebniteMesh[],
    capacity: number,
    preRegistered: boolean
  ): AssetBatch {
    const clusterVec4Start = this._uploadGeometryClusters(geometry);
    const megaDrawMetaStart = this._uploadGeometryMega(geometry);
    const isMega = megaDrawMetaStart !== null;
    const drawMetaStart = isMega ? megaDrawMetaStart : 0;

    const drawGroup = this._acquireDrawGroup(key, geometry, materialOptions, isMega);
    const skipBackfaceBit = materialOptions.doubleSided ? 1 << 16 : 0;
    const castShadowBit = materialOptions.castShadow ? 1 << 17 : 0;
    const packedFlags = (drawGroup.drawSlot & 0xffff) | skipBackfaceBit | castShadowBit;

    const batch: AssetBatch = {
      key,
      drawGroup,
      drawMetaStart,
      geometry,
      clusterVec4Start,
      materialOptions,
      packedFlags,
      instances,
      capacity,
      instStart: 0,
      preRegistered,
      proxyMesh: drawGroup.proxyMesh,
      albedoTint: new THREE.Color(materialOptions.color ?? 0xffffff),
      emissiveColor: new THREE.Color(materialOptions.emissive ?? 0x000000),
      dirty: true,
      allStatic: instances.length > 0 && instances.every((m) => m.staticTransform),
      prevSyncedFrames: 0,
      cachedVisibleCount: 0,
      cachedVirtualizedTris: 0,
      cachedInstanceClusters: 0,
    };

    drawGroup.batches.add(batch);
    if (this._enabled && instances.length > 0) {
      drawGroup.proxyMesh.visible = true;
    }

    return batch;
  }

  private _destroyBatch(batch: AssetBatch): void {
    const group = batch.drawGroup;
    group.batches.delete(batch);
    if (group.batches.size === 0) {
      this.scene.remove(group.proxyMesh);
      group.proxyGeometry.dispose();
      group.materialHandle.material.dispose();
      this._drawGroups.delete(group.signature);
      this._freeDrawSlots.push(group.drawSlot);
    } else {
      this._syncDrawGroupVisibility(group);
    }
  }
}
