/**
 * Webnite — Nanite-equivalent Virtualized Micro-Polygon Cluster-DAG Extension
 * for Three.js WebGPU (`three/webgpu` + `three/tsl`).
 */

export * from './types.js';
export { decodeWnite, encodeWnite, WNITE_MAGIC, WNITE_VERSION } from './format/wniteFormat.js';
export { WebniteGeometry } from './runtime/WebniteGeometry.js';
export { WebniteMesh } from './runtime/WebniteMesh.js';
export {
  WebniteAssembly,
  WebniteAssemblyBlueprint,
} from './runtime/WebniteAssembly.js';
export type {
  WebniteAssemblyBlueprintOptions,
  WebniteAssemblyOptions,
  WebniteAssemblyPartSpec,
} from './runtime/WebniteAssembly.js';
export {
  INSTANCE_VEC4_STRIDE,
  PREV_INSTANCE_VEC4_STRIDE,
  createWebniteMaterial,
  VIZ_MODE_TO_INT,
} from './runtime/WebniteMaterial.js';
export type {
  WebniteMaterialContext,
  WebniteMaterialHandle,
  WebniteMaterialOptions,
} from './runtime/WebniteMaterial.js';
export {
  WebniteBudgetController,
  errorToBin,
  binToError,
  solveBudgetHistogramCPU,
} from './runtime/WebniteBudgetController.js';
export type { BudgetControllerConfig } from './runtime/WebniteBudgetController.js';
export { WebniteSystem } from './runtime/WebniteRendererExtension.js';
export type {
  WebniteCoarseProxyBatch,
  WebniteCoarseProxyInstance,
  WebnitePrewarmProgress,
  WebniteSystemOptions,
} from './runtime/WebniteRendererExtension.js';
