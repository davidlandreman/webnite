import * as THREE from 'three';
import { MeshPhysicalNodeMaterial, MeshStandardNodeMaterial } from 'three/webgpu';
import type { StorageBufferAttribute } from 'three/webgpu';
import {
  Fn,
  If,
  cameraViewMatrix,
  cross,
  dot,
  float,
  fract,
  fwidth,
  instanceIndex,
  min,
  mix,
  normalize,
  positionPrevious,
  round,
  select,
  sin,
  smoothstep,
  storage,
  texture,
  uint,
  uniform,
  varying,
  vec2,
  vec3,
  vec4,
  vertexIndex,
} from 'three/tsl';
import type { VisualizationMode } from '../types.js';
import { VERTEX_VEC4_STRIDE } from './WebniteGeometry.js';

/** Minimal GPU vertex/index/cluster-draw-meta pool interface implemented by both `WebniteGeometry` and the unified mega-geometry pool. */
export interface WebniteGeometrySource {
  readonly vertexBuffer: StorageBufferAttribute;
  readonly vertexCount: number;
  readonly clusterIndicesBuffer: StorageBufferAttribute;
  readonly clusterDrawMetaBuffer: StorageBufferAttribute;
  readonly clusterCount: number;
}

/**
 * Interleaved vec4 stride per instance in `instanceBuffer`:
 *   [0..3] = 4x4 model matrix columns
 *   [4]    = vec4(maxScale, importance, isVisible, instanceIndex)
 *   [5]    = vec4(color.r, color.g, color.b, customParam)
 */
export const INSTANCE_VEC4_STRIDE = 6;

/**
 * Interleaved vec4 stride per instance in `prevInstanceBuffer` (when velocity MRT is enabled):
 *   [0..3] = previous-frame 4x4 model matrix columns
 */
export const PREV_INSTANCE_VEC4_STRIDE = 4;

export interface WebniteMaterialContext {
  readonly vUv: any;
  readonly vWorldPosition: any;
  readonly vWorldNormal: any;
  readonly vWorldTangent: any;
  readonly vClusterMeta: any;
  readonly vInstanceColor: any;
  readonly vInstanceParam: any;
  readonly vizModeUniform: ReturnType<typeof uniform>;
  /** Vertex-stage pulled world position (0,0,0 for discarded padding triangles). */
  readonly worldPosNode: any;
  /** Vertex-stage previous-frame pulled world position (equals worldPosNode when velocity is disabled). */
  readonly prevWorldPosNode: any;
  /** Vertex-stage local mesh position before instance transform. */
  readonly localPosNode: any;
  /** Vertex-stage world origin (translation column) of this instance. */
  readonly instanceOriginNode: any;
  /** Vertex-stage boolean node: true for real cluster triangles, false for padded corners. */
  readonly isValidNode: any;
}

export interface WebniteMaterialOptions {
  /** Base color / albedo texture (sRGB). */
  map?: THREE.Texture | null;
  /** OpenGL tangent-space normal map texture. */
  normalMap?: THREE.Texture | null;
  /** Normal map strength scale: scalar, [x, y] tuple, or Vector2 (default 1.0). */
  normalScale?: number | [number, number] | THREE.Vector2;
  /** Combined Poly Haven / glTF ARM texture: R = AO, G = Roughness, B = Metalness. */
  armMap?: THREE.Texture | null;
  /** Separate grayscale roughness map (used if armMap is not provided). */
  roughnessMap?: THREE.Texture | null;
  /** Separate ambient occlusion map (used if armMap is not provided). */
  aoMap?: THREE.Texture | null;
  /** Base tint color (default 0xffffff). */
  color?: THREE.ColorRepresentation;
  /** Multiply base albedo/tint by each WebniteMesh's per-instance `color` (default false). */
  useInstanceColor?: boolean;
  /** Roughness multiplier (default 1.0 when map is present, else 0.75). */
  roughness?: number;
  /** Metalness multiplier (default 0.0). */
  metalness?: number;
  /** Environment map intensity (default 1.0). */
  envMapIntensity?: number;
  /** Double-sided rendering (default false). */
  doubleSided?: boolean;
  /** Use MeshPhysicalNodeMaterial (auto-enabled when clearcoat / ior / reflectivity is set). */
  physical?: boolean;
  /** Clearcoat layer intensity [0..1] (physical material). */
  clearcoat?: number;
  /** Clearcoat roughness [0..1] (physical material). */
  clearcoatRoughness?: number;
  /** Index of refraction (physical material). */
  ior?: number;
  /** Non-metal specular reflectivity [0..1] (physical material). */
  reflectivity?: number;
  /** Optional static emissive tint color. */
  emissive?: THREE.ColorRepresentation;
  /** Optional static emissive intensity multiplier. */
  emissiveIntensity?: number;
  /** Whether the batched indirect draw proxy mesh casts shadows (default false). */
  castShadow?: boolean;
  /** Whether the batched indirect draw proxy mesh receives shadows (default false). */
  receiveShadow?: boolean;
  /**
   * Whether this asset batch exports coarse root-cluster proxies to external GI / SDF systems
   * such as `WebLumenSystem` via `getCoarseProxyBatches()` (default true; set false for decals,
   * transparent glass, or sub-voxel decorative sub-parts).
   */
  giProxy?: boolean;
  /**
   * Optional previous-frame instance transform storage buffer (4 vec4s/instance).
   * Managed automatically by `WebniteSystem` when `enableVelocity: true` so Three.js
   * MRT `velocity` passes (TRAA, MotionBlur, WebLumen) emit exact per-instance motion vectors.
   */
  prevInstanceBuffer?: StorageBufferAttribute | null;
  /**
   * Optional explicit material consolidation key used by `WebniteSystem` to group multiple
   * distinct geometries with matching `customizeMaterial` closures into a single shared
   * indirect `DrawGroup` (1 GPU draw call). When omitted, `customizeMaterial` function identity
   * is used automatically alongside all PBR material options & texture UUIDs.
   */
  materialGroupKey?: string;
  /**
   * Optional general-purpose TSL extension hook invoked after Webnite installs its vertex-pulling
   * position/normal/color/PBR nodes, letting callers layer custom TSL nodes (e.g. dynamic emissive,
   * weathering, wetness, or per-instance customParam shading).
   */
  customizeMaterial?: (
    material: MeshStandardNodeMaterial | MeshPhysicalNodeMaterial,
    ctx: WebniteMaterialContext
  ) => void;
}

export const VIZ_MODE_TO_INT: Record<VisualizationMode, number> = {
  pbr: 0,
  clusters: 1,
  'lod-level': 2,
  triangles: 3,
  normals: 4,
  'error-heatmap': 5,
};

export interface WebniteMaterialHandle {
  material: MeshStandardNodeMaterial | MeshPhysicalNodeMaterial;
  vizModeUniform: ReturnType<typeof uniform>;
  /** Start offset (in uvec2 elements) of this batch's slice inside `globalVisibleClustersBuffer`. */
  uVisOffset: ReturnType<typeof uniform>;
  setVisualizationMode: (mode: VisualizationMode) => void;
}

/**
 * Create a Three.js WebGPU MeshStandardNodeMaterial (or MeshPhysicalNodeMaterial)
 * powered by TSL vertex pulling directly from Webnite's interleaved GPU storage buffers
 * (only 5 storage bindings!).
 */
export function createWebniteMaterial(
  geometry: WebniteGeometrySource,
  visibleClustersBuffer: StorageBufferAttribute,
  instanceBuffer: StorageBufferAttribute,
  maxVisibleClusters: number,
  maxInstances: number,
  options: WebniteMaterialOptions = {}
): WebniteMaterialHandle {
  const usePhysical =
    options.physical === true ||
    options.clearcoat !== undefined ||
    options.clearcoatRoughness !== undefined ||
    options.ior !== undefined ||
    options.reflectivity !== undefined;

  const material: MeshStandardNodeMaterial | MeshPhysicalNodeMaterial = usePhysical
    ? new MeshPhysicalNodeMaterial()
    : new MeshStandardNodeMaterial();
  material.side = options.doubleSided ? THREE.DoubleSide : THREE.FrontSide;
  material.envMapIntensity = options.envMapIntensity ?? 1.0;

  if (usePhysical && material instanceof MeshPhysicalNodeMaterial) {
    if (options.clearcoat !== undefined) material.clearcoat = options.clearcoat;
    if (options.clearcoatRoughness !== undefined) {
      material.clearcoatRoughness = options.clearcoatRoughness;
    }
    if (options.ior !== undefined) material.ior = options.ior;
    if (options.reflectivity !== undefined) material.reflectivity = options.reflectivity;
  }
  if (options.emissive !== undefined) {
    material.emissive = new THREE.Color(options.emissive);
  }
  if (options.emissiveIntensity !== undefined) {
    material.emissiveIntensity = options.emissiveIntensity;
  }

  const vizModeUniform = uniform(0);
  const uVisOffset = uniform(0, 'uint');

  // Only 5 read-only storage buffers in the vertex stage (comfortably <= WebGPU's 8 limit!)
  const vertexPoolNode = storage(
    geometry.vertexBuffer,
    'vec4',
    geometry.vertexCount * VERTEX_VEC4_STRIDE
  ).toReadOnly();
  const indicesNode = storage(
    geometry.clusterIndicesBuffer,
    'uint',
    geometry.clusterIndicesBuffer.count
  ).toReadOnly();
  const drawMetaNode = storage(
    geometry.clusterDrawMetaBuffer,
    'uvec4',
    geometry.clusterCount
  ).toReadOnly();
  const visibleClustersNode = storage(
    visibleClustersBuffer,
    'uvec2',
    maxVisibleClusters
  ).toReadOnly();
  const instancePoolNode = storage(
    instanceBuffer,
    'vec4',
    maxInstances * INSTANCE_VEC4_STRIDE
  ).toReadOnly();
  // Optional 6th read-only storage buffer for per-instance motion vectors (still <= WebGPU's 8 limit!)
  const prevInstancePoolNode = options.prevInstanceBuffer
    ? storage(
        options.prevInstanceBuffer,
        'vec4',
        maxInstances * PREV_INSTANCE_VEC4_STRIDE
      ).toReadOnly()
    : null;

  // Plain JS helper (NOT wrapped in Fn) that builds TSL nodes for current vertex's cluster lookup
  const buildVertexLookup = () => {
    const vis = visibleClustersNode.element(uVisOffset.add(instanceIndex));
    const clusterId = vis.x;
    const instIdx = vis.y;

    const meta = drawMetaNode.element(clusterId);
    const indexOffset = meta.x;
    const triCount = meta.y;
    const lodLevel = meta.z;

    const localTri = vertexIndex.div(uint(3));
    const isValid = localTri.lessThan(triCount);

    const safeCorner = select(isValid, vertexIndex, uint(0));
    const globalVertIdx = indicesNode.element(indexOffset.add(safeCorner));
    const vBase = globalVertIdx.mul(uint(VERTEX_VEC4_STRIDE));
    const mBase = instIdx.mul(uint(INSTANCE_VEC4_STRIDE));

    return {
      isValid,
      clusterId,
      instIdx,
      lodLevel,
      vBase,
      mBase,
    };
  };

  // World-space vertex position (padding triangles collapse to zero-area at origin -> instant HW discard)
  // Also populates Three.js `positionPrevious` so MRT `velocity` passes (TRAA / WebLumen) work
  // accurately on both static and moving Webnite instances without a dummy geometry `position` attribute.
  const pulledPrevWorldPosition = Fn(() => {
    const info = buildVertexLookup();
    const posU = vertexPoolNode.element(info.vBase);
    const localPos = posU.xyz;

    if (prevInstancePoolNode) {
      const pBase = info.instIdx.mul(uint(PREV_INSTANCE_VEC4_STRIDE));
      const p0 = prevInstancePoolNode.element(pBase).xyz;
      const p1 = prevInstancePoolNode.element(pBase.add(uint(1))).xyz;
      const p2 = prevInstancePoolNode.element(pBase.add(uint(2))).xyz;
      const p3 = prevInstancePoolNode.element(pBase.add(uint(3))).xyz;
      const prevWp = p0
        .mul(localPos.x)
        .add(p1.mul(localPos.y))
        .add(p2.mul(localPos.z))
        .add(p3);
      return select(info.isValid, prevWp, vec3(0.0, 0.0, 0.0));
    }

    const c0 = instancePoolNode.element(info.mBase).xyz;
    const c1 = instancePoolNode.element(info.mBase.add(uint(1))).xyz;
    const c2 = instancePoolNode.element(info.mBase.add(uint(2))).xyz;
    const c3 = instancePoolNode.element(info.mBase.add(uint(3))).xyz;
    const wp = c0
      .mul(localPos.x)
      .add(c1.mul(localPos.y))
      .add(c2.mul(localPos.z))
      .add(c3);
    return select(info.isValid, wp, vec3(0.0, 0.0, 0.0));
  });

  const pulledWorldPosition = Fn(() => {
    const info = buildVertexLookup();
    const posU = vertexPoolNode.element(info.vBase);
    const localPos = posU.xyz;

    const c0 = instancePoolNode.element(info.mBase).xyz;
    const c1 = instancePoolNode.element(info.mBase.add(uint(1))).xyz;
    const c2 = instancePoolNode.element(info.mBase.add(uint(2))).xyz;
    const c3 = instancePoolNode.element(info.mBase.add(uint(3))).xyz;

    const wp = c0
      .mul(localPos.x)
      .add(c1.mul(localPos.y))
      .add(c2.mul(localPos.z))
      .add(c3);

    return select(info.isValid, wp, vec3(0.0, 0.0, 0.0));
  });

  const pulledWorldNormal = Fn(() => {
    const info = buildVertexLookup();
    const normV = vertexPoolNode.element(info.vBase.add(uint(1)));
    const localN = normV.xyz;

    const c0 = normalize(instancePoolNode.element(info.mBase).xyz);
    const c1 = normalize(instancePoolNode.element(info.mBase.add(uint(1))).xyz);
    const c2 = normalize(instancePoolNode.element(info.mBase.add(uint(2))).xyz);

    return normalize(c0.mul(localN.x).add(c1.mul(localN.y)).add(c2.mul(localN.z)));
  });

  const pulledWorldTangent = Fn(() => {
    const info = buildVertexLookup();
    const localT = vertexPoolNode.element(info.vBase.add(uint(2)));

    const c0 = normalize(instancePoolNode.element(info.mBase).xyz);
    const c1 = normalize(instancePoolNode.element(info.mBase.add(uint(1))).xyz);
    const c2 = normalize(instancePoolNode.element(info.mBase.add(uint(2))).xyz);

    const wt = normalize(c0.mul(localT.x).add(c1.mul(localT.y)).add(c2.mul(localT.z)));
    return vec4(wt, localT.w);
  });

  const pulledUv = Fn(() => {
    const info = buildVertexLookup();
    const u = vertexPoolNode.element(info.vBase).w;
    const v = vertexPoolNode.element(info.vBase.add(uint(1))).w;
    return vec2(u, v);
  });

  const pulledClusterMeta = Fn(() => {
    const info = buildVertexLookup();
    return vec3(float(info.clusterId), float(info.lodLevel), float(info.instIdx));
  });

  const pulledBarycentric = Fn(() => {
    const corner = vertexIndex.mod(uint(3));
    const is0 = corner.equal(uint(0));
    const is1 = corner.equal(uint(1));
    return select(
      is0,
      vec3(1.0, 0.0, 0.0),
      select(is1, vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0))
    );
  });

  const pulledInstanceColorParam = Fn(() => {
    const info = buildVertexLookup();
    return instancePoolNode.element(info.mBase.add(uint(5)));
  });

  const pulledLocalPosition = Fn(() => {
    const info = buildVertexLookup();
    return vertexPoolNode.element(info.vBase).xyz;
  });

  const pulledInstanceOrigin = Fn(() => {
    const info = buildVertexLookup();
    return instancePoolNode.element(info.mBase.add(uint(3))).xyz;
  });

  const pulledIsValid = Fn(() => {
    const info = buildVertexLookup();
    return info.isValid;
  });

  const worldPosNode = pulledWorldPosition();
  const prevWorldPosNode = prevInstancePoolNode ? pulledPrevWorldPosition() : worldPosNode;
  const localPosNode = pulledLocalPosition();
  const instanceOriginNode = pulledInstanceOrigin();
  const isValidNode = pulledIsValid();
  material.positionNode = worldPosNode;

  const vUv = varying(pulledUv(), 'vWebniteUv');
  const vWorldPosition = varying(worldPosNode, 'vWebniteWorldPos');
  const vWorldNormal = varying(pulledWorldNormal(), 'vWebniteWorldNormal');
  const vWorldTangent = varying(pulledWorldTangent(), 'vWebniteWorldTangent');
  const vClusterMeta = varying(pulledClusterMeta(), 'vWebniteClusterMeta');
  const vBary = varying(pulledBarycentric(), 'vWebniteBary');
  const vInstColorParam = varying(pulledInstanceColorParam(), 'vWebniteInstColorParam');
  const vInstanceColor = vInstColorParam.xyz;
  const vInstanceParam = vInstColorParam.w;

  // --- Fragment Normal (TBN Tangent-Space Normal Mapping -> View Space) ---
  const rawNormalScale = options.normalScale ?? 1.0;
  const normalScaleX =
    typeof rawNormalScale === 'number'
      ? rawNormalScale
      : Array.isArray(rawNormalScale)
        ? rawNormalScale[0]
        : rawNormalScale.x;
  const normalScaleYMag =
    typeof rawNormalScale === 'number'
      ? rawNormalScale
      : Array.isArray(rawNormalScale)
        ? rawNormalScale[1]
        : rawNormalScale.y;
  // Derive vertical TBN sign automatically from normalMap.flipY:
  // - flipY = false (glTF convention): +v runs downward while OpenGL +G points upward -> negate Y.
  // - flipY = true (Three.js default): +v runs upward, aligned with OpenGL +G -> keep +Y.
  const flipYSign = options.normalMap?.flipY ? 1.0 : -1.0;
  const normalScaleY = normalScaleYMag * flipYSign;

  const worldNormalFinal = Fn(() => {
    const N = normalize(vWorldNormal);
    if (!options.normalMap) {
      return N;
    }

    const rawT = vWorldTangent.xyz;
    const T = normalize(rawT.sub(N.mul(dot(N, rawT))));
    const B = cross(N, T).mul(vWorldTangent.w);

    const mapSample = texture(options.normalMap, vUv).xyz.mul(2.0).sub(1.0);
    const tsN = normalize(
      vec3(mapSample.x.mul(normalScaleX), mapSample.y.mul(normalScaleY), mapSample.z)
    );

    return normalize(T.mul(tsN.x).add(B.mul(tsN.y)).add(N.mul(tsN.z)));
  });

  material.normalNode = Fn(() => {
    const wn = worldNormalFinal();
    return normalize(cameraViewMatrix.mul(vec4(wn, 0.0)).xyz);
  })();

  // --- Nanite Visualization Palettes ---
  const clusterHashColor = Fn(([idFloat]: [any]) => {
    const id = round(idFloat);
    const r = fract(sin(id.mul(12.9898).add(1.234)).mul(43758.5453));
    const g = fract(sin(id.mul(78.233).add(5.678)).mul(24634.6345));
    const b = fract(sin(id.mul(39.425).add(9.012)).mul(56445.2345));
    return vec3(r, g, b).mul(0.75).add(0.18);
  });

  const lodHeatmapColor = Fn(([lodFloat]: [any]) => {
    const lvl = round(lodFloat);
    const outCol = vec3(0.02, 0.75, 0.92).toVar(); // LOD 0: vibrant cyan (finest)
    If(lvl.greaterThanEqual(1.0).and(lvl.lessThan(2.0)), () => {
      outCol.assign(vec3(0.06, 0.82, 0.52)); // LOD 1: emerald
    });
    If(lvl.greaterThanEqual(2.0).and(lvl.lessThan(3.0)), () => {
      outCol.assign(vec3(0.42, 0.88, 0.18)); // LOD 2: lime green
    });
    If(lvl.greaterThanEqual(3.0).and(lvl.lessThan(4.0)), () => {
      outCol.assign(vec3(0.95, 0.84, 0.12)); // LOD 3: gold
    });
    If(lvl.greaterThanEqual(4.0).and(lvl.lessThan(5.0)), () => {
      outCol.assign(vec3(0.98, 0.48, 0.08)); // LOD 4: orange
    });
    If(lvl.greaterThanEqual(5.0).and(lvl.lessThan(6.0)), () => {
      outCol.assign(vec3(0.92, 0.18, 0.24)); // LOD 5: crimson
    });
    If(lvl.greaterThanEqual(6.0).and(lvl.lessThan(7.0)), () => {
      outCol.assign(vec3(0.76, 0.18, 0.82)); // LOD 6: magenta
    });
    If(lvl.greaterThanEqual(7.0), () => {
      outCol.assign(vec3(0.32, 0.22, 0.92)); // LOD 7+: deep indigo (coarsest)
    });
    return outCol;
  });

  // --- Fragment Albedo + Visualization Switch ---
  const tintObj = new THREE.Color(options.color ?? 0xffffff);
  const baseTint = vec3(tintObj.r, tintObj.g, tintObj.b);
  const useInstanceColor = options.useInstanceColor === true;
  material.colorNode = Fn(() => {
    const effectiveTint = useInstanceColor ? baseTint.mul(vInstanceColor) : baseTint;
    const pbrColor = options.map
      ? texture(options.map, vUv).rgb.mul(effectiveTint)
      : effectiveTint;

    const outCol = pbrColor.toVar();
    const mode = vizModeUniform;

    If(mode.equal(1), () => {
      const cid = vClusterMeta.x.add(vClusterMeta.z.mul(137.0));
      outCol.assign(clusterHashColor(cid));
    });

    If(mode.equal(2), () => {
      outCol.assign(lodHeatmapColor(vClusterMeta.y));
    });

    If(mode.equal(3), () => {
      const d = fwidth(vBary);
      const a3 = smoothstep(vec3(0.0), d.mul(1.25), vBary);
      const edgeFactor = min(min(a3.x, a3.y), a3.z);
      const cid = vClusterMeta.x.add(vClusterMeta.z.mul(137.0));
      const fillCol = clusterHashColor(cid).mul(0.85);
      const wireCol = vec3(0.05, 0.06, 0.08);
      outCol.assign(mix(wireCol, fillCol, edgeFactor));
    });

    If(mode.equal(4), () => {
      outCol.assign(worldNormalFinal().mul(0.5).add(0.5));
    });

    If(mode.equal(5), () => {
      const cid = vClusterMeta.x.add(vClusterMeta.z.mul(137.0));
      outCol.assign(mix(pbrColor, clusterHashColor(cid), 0.55));
    });

    return outCol;
  })();

  // --- Fragment Roughness / Metalness / AO ---
  const baseRoughness = options.roughness ?? (options.armMap || options.roughnessMap ? 1.0 : 0.78);
  const baseMetalness = options.metalness ?? 0.0;

  if (options.armMap) {
    material.aoNode = texture(options.armMap, vUv).r;
    material.roughnessNode = select(
      vizModeUniform.equal(0).or(vizModeUniform.equal(5)),
      texture(options.armMap, vUv).g.mul(baseRoughness),
      float(0.65)
    );
    material.metalnessNode = select(
      vizModeUniform.equal(0).or(vizModeUniform.equal(5)),
      texture(options.armMap, vUv).b.mul(Math.max(baseMetalness, 1.0)),
      float(0.0)
    );
  } else {
    if (options.roughnessMap) {
      material.roughnessNode = select(
        vizModeUniform.equal(0).or(vizModeUniform.equal(5)),
        texture(options.roughnessMap, vUv).r.mul(baseRoughness),
        float(0.65)
      );
    } else {
      material.roughnessNode = float(baseRoughness);
    }
    if (options.aoMap) {
      material.aoNode = texture(options.aoMap, vUv).r;
    }
    material.metalnessNode = select(
      vizModeUniform.equal(0).or(vizModeUniform.equal(5)),
      float(baseMetalness),
      float(0.0)
    );
  }

  if (options.customizeMaterial) {
    options.customizeMaterial(material, {
      vUv,
      vWorldPosition,
      vWorldNormal,
      vWorldTangent,
      vClusterMeta,
      vInstanceColor,
      vInstanceParam,
      vizModeUniform,
      worldPosNode,
      prevWorldPosNode,
      localPosNode,
      instanceOriginNode,
      isValidNode,
    });
  }

  // Always wrap the final positionNode (including any customizeMaterial wind/displacement
  // overrides!) at the top level so Three.js VelocityNode receives exact world-space
  // `positionPrevious` in setupPosition rather than defaulting to vec3(0, 0, 0).
  const finalPosNode = material.positionNode ?? worldPosNode;
  const prevPosForVelocity = prevInstancePoolNode ? prevWorldPosNode : finalPosNode;
  material.positionNode = Fn(() => {
    positionPrevious.assign(prevPosForVelocity);
    return finalPosNode;
  })();

  return {
    material,
    vizModeUniform,
    uVisOffset,
    setVisualizationMode(mode: VisualizationMode) {
      vizModeUniform.value = VIZ_MODE_TO_INT[mode];
    },
  };
}
