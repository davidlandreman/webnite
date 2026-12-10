import * as THREE from 'three';
import type { AssemblyPartPlacement, BoundingSphere } from '../types.js';
import type { WebniteGeometry } from './WebniteGeometry.js';
import type { WebniteMaterialOptions } from './WebniteMaterial.js';
import { WebniteMesh } from './WebniteMesh.js';

export interface WebniteAssemblyPartSpec {
  /** Shared GPU indirect draw batch key (all assemblies sharing this part share 1 draw call!). */
  readonly batchKey: string;
  /** Shared Webnite Cluster-DAG geometry (e.g. an area-preserving foliage bough/twig DAG). */
  readonly geometry: WebniteGeometry;
  /** Material configuration for this part's shared batch. */
  readonly materialOptions: WebniteMaterialOptions;
  /** Initial GPU instance capacity to pre-register on WebniteSystem for hitch-free prewarm. */
  readonly capacity?: number;
}

export interface WebniteAssemblyBlueprintOptions {
  /** Unique identifier for this structural blueprint (e.g. `'oak_var_03'`). */
  readonly id: string;
  /** Optional unique base mesh (e.g. this structural variant's trunk & primary limbs DAG). */
  readonly basePart?: WebniteAssemblyPartSpec;
  /** Shared library of reusable part DAGs instanced across all structural variants. */
  readonly parts: readonly WebniteAssemblyPartSpec[];
  /** Local transforms placing shared parts onto the base structure. */
  readonly placements: readonly AssemblyPartPlacement[];
  /** Overall local bounding sphere of the assembled object. */
  readonly bounds?: BoundingSphere;
}

/**
 * Reusable hierarchical Webnite Assembly Blueprint (Nanite Assemblies pattern).
 *
 * A structural asset (e.g., a tree variant) consists of one optional unique trunk/limb
 * DAG plus a compact list of local transforms referencing shared high-detail part DAGs
 * (e.g., 3-4 foliage bough/twig clusters shared across all structural variants of a species).
 */
export class WebniteAssemblyBlueprint {
  public readonly id: string;
  public readonly basePart?: WebniteAssemblyPartSpec;
  public readonly parts: readonly WebniteAssemblyPartSpec[];
  public readonly placements: readonly AssemblyPartPlacement[];
  public readonly bounds: BoundingSphere;
  public readonly lod0TriangleCount: number;

  constructor(options: WebniteAssemblyBlueprintOptions) {
    this.id = options.id;
    this.basePart = options.basePart;
    this.parts = options.parts;
    this.placements = options.placements;
    this.bounds = options.bounds ?? options.basePart?.geometry.bounds ?? { cx: 0, cy: 0, cz: 0, radius: 1 };

    let tris = options.basePart ? options.basePart.geometry.lod0TriangleCount : 0;
    for (const p of options.placements) {
      const part = options.parts[p.partIndex];
      if (part) tris += part.geometry.lod0TriangleCount;
    }
    this.lod0TriangleCount = tris;
  }
}

export interface WebniteAssemblyOptions {
  /** Per-instance color tint forwarded to all assembly parts (e.g., seasonal leaf hue/dryness). */
  color?: THREE.ColorRepresentation;
  /** Per-instance scalar parameter forwarded to TSL `vInstanceParam` (e.g., wind phase seed). */
  customParam?: number;
  /** Priority weight for Webnite's global triangle budget solver (default 1.0). */
  importance?: number;
  /**
   * Fraction of part placements kept active in [0, 1] (default 1.0).
   * Values < 1.0 deterministically prune lower-priority parts (great for sparse/young/winter trees).
   */
  pruningDensity?: number;
  /** Deterministic per-instance seed used to vary pruning masks across identical blueprints. */
  pruningSeed?: number;
  /** Static pose lean around local X axis in radians (default 0). */
  leanX?: number;
  /** Static pose lean around local Z axis in radians (default 0). */
  leanZ?: number;
  /**
   * When true, marks all composed child meshes as static so `WebniteSystem` skips per-frame CPU
   * matrix iteration and GPU buffer re-uploads (ideal for static trees/foliage swaying on GPU).
   */
  staticTransform?: boolean;
}

/** Deterministic hash in [0, 1) for per-instance assembly pruning variation. */
function hashPlacement(seed: number, index: number): number {
  const s = Math.sin((seed * 127.1 + index * 311.7) * 0.0174533) * 43758.5453;
  return s - Math.floor(s);
}

/**
 * Scene-graph instance of a hierarchical `WebniteAssemblyBlueprint`.
 *
 * Add to `WebniteSystem` via `webnite.addAssembly(assembly)` (one handle per tree/plant).
 * Internally composes its base mesh + shared part `WebniteMesh` children directly into
 * shared GPU indirect draw batches—giving 20x-50x disk/VRAM compression with per-instance
 * pose lean, deterministic pruning, seasonal color tint, and wind phase variation.
 */
export class WebniteAssembly extends THREE.Object3D {
  public readonly blueprint: WebniteAssemblyBlueprint;
  public readonly color: THREE.Color;
  public customParam: number;
  public importance: number;
  public pruningDensity: number;
  public pruningSeed: number;
  public leanX: number;
  public leanZ: number;
  public staticTransform: boolean;

  /** @internal Composed child WebniteMesh handles registered into WebniteSystem batches. */
  public readonly _childMeshes: WebniteMesh[] = [];
  private readonly _baseMesh: WebniteMesh | null;
  private readonly _partEntries: Array<{
    readonly mesh: WebniteMesh;
    readonly localMatrix: THREE.Matrix4;
    readonly keepScore: number;
    readonly partParam?: number;
    readonly partColor: THREE.Color | null;
  }> = [];

  private readonly _tmpLeanMat = new THREE.Matrix4();
  private readonly _tmpRootMat = new THREE.Matrix4();
  private readonly _tmpEuler = new THREE.Euler(0, 0, 0, 'XYZ');

  constructor(blueprint: WebniteAssemblyBlueprint, options: WebniteAssemblyOptions = {}) {
    super();
    this.blueprint = blueprint;
    this.color = new THREE.Color(options.color ?? 0xffffff);
    this.customParam = options.customParam ?? 0;
    this.importance = options.importance ?? 1.0;
    this.pruningDensity = options.pruningDensity ?? 1.0;
    this.pruningSeed = options.pruningSeed ?? 0;
    this.leanX = options.leanX ?? 0;
    this.leanZ = options.leanZ ?? 0;
    this.staticTransform = options.staticTransform ?? false;

    if (blueprint.basePart) {
      const bm = new WebniteMesh(
        blueprint.basePart.geometry,
        blueprint.basePart.materialOptions,
        blueprint.basePart.batchKey
      );
      bm.matrixAutoUpdate = false;
      bm.staticTransform = this.staticTransform;
      this._baseMesh = bm;
      this._childMeshes.push(bm);
    } else {
      this._baseMesh = null;
    }

    for (let i = 0; i < blueprint.placements.length; i++) {
      const pl = blueprint.placements[i];
      const partSpec = blueprint.parts[pl.partIndex];
      if (!partSpec) continue;

      const localMatrix = new THREE.Matrix4();
      localMatrix.fromArray(pl.matrix);

      const pm = new WebniteMesh(partSpec.geometry, partSpec.materialOptions, partSpec.batchKey);
      pm.matrixAutoUpdate = false;
      pm.staticTransform = this.staticTransform;

      // Blend placement's structural keepPriority with per-instance deterministic jitter
      const basePrio = pl.keepPriority ?? 0.5;
      const jitter = hashPlacement(this.pruningSeed, i);
      const keepScore = basePrio * 0.65 + jitter * 0.35;

      let partColor: THREE.Color | null = null;
      if (pl.color !== undefined) {
        partColor = Array.isArray(pl.color)
          ? new THREE.Color().setRGB(pl.color[0], pl.color[1], pl.color[2])
          : new THREE.Color(pl.color as THREE.ColorRepresentation);
      }

      this._partEntries.push({
        mesh: pm,
        localMatrix,
        keepScore,
        partParam: pl.partParam,
        partColor,
      });
      this._childMeshes.push(pm);
    }

    this.syncChildren();
  }

  /**
   * Recompose all child part world matrices, visibility, pruning masks, tint colors,
   * and custom parameters from this assembly's transform and properties.
   * Call after modifying position/rotation/scale/color/pruningDensity/visible.
   */
  public syncChildren(): void {
    this.updateMatrixWorld(true);
    const hasLean = Math.abs(this.leanX) > 1e-5 || Math.abs(this.leanZ) > 1e-5;
    if (hasLean) {
      this._tmpEuler.set(this.leanX, 0, this.leanZ);
      this._tmpLeanMat.makeRotationFromEuler(this._tmpEuler);
      this._tmpRootMat.multiplyMatrices(this.matrixWorld, this._tmpLeanMat);
    } else {
      this._tmpRootMat.copy(this.matrixWorld);
    }

    const density = Math.max(0, Math.min(1, this.pruningDensity));
    const cutoff = 1.0 - density;

    if (this._baseMesh) {
      this._baseMesh.matrixWorld.copy(this._tmpRootMat);
      this._baseMesh.matrix.copy(this._tmpRootMat);
      this._baseMesh.matrixWorldNeedsUpdate = false;
      this._baseMesh.visible = this.visible;
      this._baseMesh.importance = this.importance;
      this._baseMesh.staticTransform = this.staticTransform;
      this._baseMesh.color.copy(this.color);
      this._baseMesh.customParam = this.customParam;
    }

    for (let i = 0; i < this._partEntries.length; i++) {
      const entry = this._partEntries[i];
      const m = entry.mesh;
      const kept = density >= 0.999 || entry.keepScore >= cutoff;
      m.visible = this.visible && kept;
      if (!m.visible) continue;

      m.matrixWorld.multiplyMatrices(this._tmpRootMat, entry.localMatrix);
      m.matrix.copy(m.matrixWorld);
      m.matrixWorldNeedsUpdate = false;
      m.importance = this.importance;
      m.staticTransform = this.staticTransform;
      m.color.copy(this.color);
      if (entry.partColor) {
        m.color.multiply(entry.partColor);
      }
      m.customParam =
        entry.partParam !== undefined
          ? this.customParam + entry.partParam * 0.001
          : this.customParam;
    }
  }

  /** Count of currently active (non-pruned, visible) child part meshes. */
  public getActivePartCount(): number {
    let n = 0;
    for (const entry of this._partEntries) {
      if (entry.mesh.visible) n++;
    }
    return n;
  }
}
