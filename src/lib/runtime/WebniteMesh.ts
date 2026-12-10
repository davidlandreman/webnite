import * as THREE from 'three';
import type { WebniteGeometry } from './WebniteGeometry.js';
import type { WebniteMaterialOptions } from './WebniteMaterial.js';

let nextWebniteMeshId = 1;

/**
 * User-facing virtualized geometry instance in a Three.js scene.
 *
 * Behaves like a standard THREE.Object3D (supports position, rotation, scale,
 * parent hierarchies, visibility), while rendering through Webnite's GPU-driven
 * Cluster DAG compute + indirect draw pipeline.
 */
export class WebniteMesh extends THREE.Object3D {
  public readonly webniteId: number;
  public readonly geometry: WebniteGeometry;
  public readonly materialOptions: WebniteMaterialOptions;
  /** Optional asset/material batch key so instances sharing geometry+textures merge into 1 draw call. */
  public readonly batchKey: string;

  /**
   * Relative complexity priority weight for this object (default = 1.0).
   * Higher values (e.g. 2.5 for a hero statue) allocate more of the scene's
   * shared triangle budget to this object; lower values (e.g. 0.4 for background cliffs)
   * gracefully yield triangles to higher-priority objects.
   */
  public importance = 1.0;

  /**
   * Per-instance linear RGB color tint (default white = untinted).
   * Applied in the vertex-pulling shader when `materialOptions.useInstanceColor` is true,
   * allowing many differently colored instances to share 1 GPU indirect draw call.
   */
  public readonly color = new THREE.Color(0xffffff);

  /**
   * General-purpose per-instance float passed to custom TSL material hooks (`vInstanceParam`),
   * e.g. for dynamic per-instance emissive intensity, wear, wetness, or highlight state.
   */
  public customParam = 0.0;

  /**
   * When true, marks this instance's world transform, color, visibility, and customParam as static
   * after upload so `WebniteSystem` skips per-frame CPU matrix iteration and GPU buffer re-uploads
   * for batches whose instances are all static. Call `webnite.markStaticDirty(mesh.batchKey)` after
   * mutating a static instance's transform or properties.
   */
  public staticTransform = false;

  /** Flag marking this object as a Webnite virtualized mesh. */
  public readonly isWebniteMesh = true;

  constructor(
    geometry: WebniteGeometry,
    materialOptions: WebniteMaterialOptions = {},
    batchKey?: string
  ) {
    super();
    this.webniteId = nextWebniteMeshId++;
    this.geometry = geometry;
    this.materialOptions = materialOptions;
    this.batchKey = batchKey ?? `webnite-batch-${this.webniteId}`;
  }
}
