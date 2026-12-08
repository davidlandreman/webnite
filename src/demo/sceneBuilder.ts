import * as THREE from 'three';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';
import { WebniteGeometry, WebniteMesh } from '../lib/index.js';
import type { WebniteMaterialOptions, WebniteSystem } from '../lib/index.js';

export type CameraPresetId = 'sanctuary' | 'closeup' | 'cliff' | 'overview';
export type SceneDensity = 'sanctuary' | 'stress';

export interface CameraPreset {
  id: CameraPresetId;
  label: string;
  position: [number, number, number];
  target: [number, number, number];
}

export const CAMERA_PRESETS: Record<CameraPresetId, CameraPreset> = {
  sanctuary: {
    id: 'sanctuary',
    label: 'Hero Sanctuary',
    position: [0.6, 3.6, 8.8],
    target: [0.0, 2.3, 0.0],
  },
  closeup: {
    id: 'closeup',
    label: 'Bust & Rock Detail',
    position: [1.35, 2.75, 2.85],
    target: [0.0, 2.25, 0.0],
  },
  cliff: {
    id: 'cliff',
    label: 'Cliff Micro-Mesh',
    position: [-2.5, 4.2, 4.5],
    target: [-10.5, 4.6, -12.5],
  },
  overview: {
    id: 'overview',
    label: 'Canyon Overview',
    position: [0.0, 12.5, 22.5],
    target: [0.0, 3.2, -5.0],
  },
};

export interface LoadedAssetEntry {
  id: string;
  label: string;
  geometry: WebniteGeometry;
  materialOptions: WebniteMaterialOptions;
}

export interface BuiltSceneHandles {
  assets: Record<string, LoadedAssetEntry>;
  heroMeshes: WebniteMesh[];
  allMeshes: WebniteMesh[];
  rebuildDensity: (density: SceneDensity) => void;
  setHeroImportance: (importance: number) => void;
}

function configureTexture(tex: THREE.Texture, isColor: boolean): THREE.Texture {
  tex.flipY = false; // glTF / Poly Haven UV convention
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = 8;
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

async function loadTexture(loader: THREE.TextureLoader, url: string, isColor: boolean): Promise<THREE.Texture> {
  const tex = await loader.loadAsync(url);
  return configureTexture(tex, isColor);
}

/** Deterministic PRNG so canyon placement is identical across runs and benchmarks. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Load all baked `.wnite` Cluster DAGs, 2K PBR textures, and HDRI sky lighting,
 * then compose the multi-million-triangle Valley of Webnite photogrammetry showcase.
 */
export async function loadAndBuildMegascanScene(
  scene: THREE.Scene,
  webnite: WebniteSystem,
  onProgress: (pct: number, status: string) => void
): Promise<BuiltSceneHandles> {
  onProgress(8, 'Loading asset manifest...');
  const manifestRes = await fetch('/assets/manifest.json');
  if (!manifestRes.ok) {
    throw new Error('Could not load /assets/manifest.json — run `npm run bake` first.');
  }
  const manifest = (await manifestRes.json()) as Record<string, any>;

  // Lighting & HDRI Sky Environment
  onProgress(15, 'Loading HDRI sky environment...');
  try {
    const hdrLoader = new HDRLoader();
    const envTex = await hdrLoader.loadAsync(
      '/assets/env/kloofendal_48d_partly_cloudy_puresky_1k.hdr'
    );
    envTex.mapping = THREE.EquirectangularReflectionMapping;
    scene.environment = envTex;
    scene.background = envTex;
    scene.backgroundBlurriness = 0.04;
    scene.backgroundIntensity = 0.95;
  } catch (err) {
    console.warn('HDRI failed to load, falling back to warm sky background:', err);
    scene.background = new THREE.Color(0x9fb9d4);
  }

  scene.fog = new THREE.FogExp2(0xc7b8a8, 0.0085);

  // Warm golden-hour canyon sun + cool sky hemisphere fill
  const sunLight = new THREE.DirectionalLight(0xfff1dc, 3.2);
  sunLight.position.set(22, 26, 18);
  scene.add(sunLight);

  const rimLight = new THREE.DirectionalLight(0x8ec5ff, 0.75);
  rimLight.position.set(-18, 12, -20);
  scene.add(rimLight);

  const hemiLight = new THREE.HemisphereLight(0xcde2ff, 0x8a6d52, 0.65);
  scene.add(hemiLight);

  // Textured Desert Canyon Floor (warm sandy rock plain)
  const floorGeo = new THREE.PlaneGeometry(180, 180, 64, 64);
  floorGeo.rotateX(-Math.PI / 2);
  const posAttr = floorGeo.attributes.position;
  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i);
    const z = posAttr.getZ(i);
    const dist = Math.hypot(x, z);
    // Gentle valley rise away from center sanctuary
    const bowl = Math.max(0, (dist - 10) * 0.06);
    const ripples = Math.sin(x * 0.18) * Math.cos(z * 0.16) * 0.22;
    posAttr.setY(i, bowl + ripples - 0.15);
  }
  floorGeo.computeVertexNormals();

  const texLoader = new THREE.TextureLoader();

  // Load baked .wnite Cluster DAGs + 2K PBR textures
  const assetIds = Object.keys(manifest);
  const assets: Record<string, LoadedAssetEntry> = {};

  for (let i = 0; i < assetIds.length; i++) {
    const id = assetIds[i];
    const info = manifest[id];
    const basePct = 22 + Math.round((i / assetIds.length) * 68);
    onProgress(basePct, `Loading ${info.label} (${(info.lod0Triangles / 1000).toFixed(0)}k tris DAG)...`);

    const [geometry, map, normalMap, armMap, roughnessMap] = await Promise.all([
      WebniteGeometry.load(info.wniteUrl),
      info.textures.map ? loadTexture(texLoader, info.textures.map, true) : Promise.resolve(null),
      info.textures.normalMap
        ? loadTexture(texLoader, info.textures.normalMap, false)
        : Promise.resolve(null),
      info.textures.armMap
        ? loadTexture(texLoader, info.textures.armMap, false)
        : Promise.resolve(null),
      info.textures.roughnessMap
        ? loadTexture(texLoader, info.textures.roughnessMap, false)
        : Promise.resolve(null),
    ]);

    assets[id] = {
      id,
      label: info.label,
      geometry,
      materialOptions: {
        map,
        normalMap,
        armMap,
        roughnessMap,
        normalScale: id === 'marble_bust_01' ? 0.85 : 1.05,
        roughness: id === 'marble_bust_01' ? 0.82 : 1.0,
        metalness: 0.0,
        envMapIntensity: id === 'marble_bust_01' ? 1.1 : 0.85,
      },
    };
  }

  // Seamless 2K Poly Haven rocky_terrain_02 PBR textures for canyon floor
  const [floorMap, floorNormal, floorRough] = await Promise.all([
    loadTexture(texLoader, '/assets/textures/ground/rocky_terrain_02_diff_2k.jpg', true),
    loadTexture(texLoader, '/assets/textures/ground/rocky_terrain_02_nor_gl_2k.jpg', false),
    loadTexture(texLoader, '/assets/textures/ground/rocky_terrain_02_rough_2k.jpg', false),
  ]);
  for (const t of [floorMap, floorNormal, floorRough]) {
    t.repeat.set(36, 36);
    t.needsUpdate = true;
  }
  const floorMat = new THREE.MeshStandardMaterial({
    color: 0xd4b99d,
    map: floorMap,
    normalMap: floorNormal,
    normalScale: new THREE.Vector2(0.85, 0.85),
    roughnessMap: floorRough,
    roughness: 0.95,
    metalness: 0.0,
  });
  const floorMesh = new THREE.Mesh(floorGeo, floorMat);
  floorMesh.position.y = 0;
  scene.add(floorMesh);

  let currentMeshes: WebniteMesh[] = [];
  let heroMeshes: WebniteMesh[] = [];
  let currentHeroImportance = 3.0;

  const spawn = (
    assetId: string,
    pos: [number, number, number],
    rotY: number,
    scale: number,
    importance = 1.0,
    rotX = 0,
    rotZ = 0
  ): WebniteMesh => {
    const entry = assets[assetId];
    const m = new WebniteMesh(entry.geometry, entry.materialOptions, assetId);
    m.position.set(pos[0], pos[1], pos[2]);
    m.rotation.set(rotX, rotY, rotZ);
    m.scale.setScalar(scale);
    m.importance = importance;
    return m;
  };

  const buildLayout = (density: SceneDensity): void => {
    // Remove previous instances cleanly
    for (const m of currentMeshes) {
      webnite.remove(m);
    }
    currentMeshes = [];
    heroMeshes = [];

    const rand = mulberry32(20261208);

    // 1. Centerpiece Hero Marble Bust seated firmly on a Natural Karoo Boulder Pedestal
    const pedestal = spawn('namaqualand_boulder_02', [0, -0.18, 0], 0.5, 1.55, 1.6);
    const heroBust = spawn('marble_bust_01', [0, 0.88, 0.06], 0.14, 1.05, currentHeroImportance);
    currentMeshes.push(pedestal, heroBust);
    heroMeshes.push(heroBust);

    // Flanking secondary classical busts tucked in stone alcoves
    const bustLeft = spawn('marble_bust_01', [-4.6, 0.68, -2.6], 0.58, 0.84, currentHeroImportance * 0.75);
    const bustRight = spawn('marble_bust_01', [4.9, 0.66, -2.2], -0.52, 0.84, currentHeroImportance * 0.75);
    const pedLeft = spawn('boulder_01', [-4.6, -0.22, -2.6], 1.2, 1.25, 1.2);
    const pedRight = spawn('boulder_01', [4.9, -0.22, -2.2], 2.7, 1.22, 1.2);
    currentMeshes.push(bustLeft, bustRight, pedLeft, pedRight);
    heroMeshes.push(bustLeft, bustRight);

    // 2. Foreground & Midground High-Poly Photogrammetry Boulders (391k & 264k tris each!)
    const foregroundRing: Array<[string, [number, number, number], number, number]> = [
      ['namaqualand_boulder_02', [-3.6, -0.1, 3.1], 1.1, 1.25],
      ['boulder_01', [3.7, -0.1, 2.7], 2.4, 1.35],
      ['namaqualand_boulder_02', [-6.4, -0.05, 0.4], 0.3, 1.75],
      ['namaqualand_boulder_02', [6.7, -0.05, 0.6], 3.7, 1.65],
      ['boulder_01', [-2.2, -0.15, -4.8], 0.8, 1.5],
      ['boulder_01', [2.5, -0.15, -4.5], 4.2, 1.45],
      ['namaqualand_boulder_02', [-1.8, -0.15, 5.2], 2.1, 0.75],
      ['boulder_01', [2.4, -0.15, 5.4], 5.1, 0.72],
      ['namaqualand_boulder_02', [-8.5, 0.1, 4.8], 1.8, 1.9],
      ['boulder_01', [8.9, 0.1, 4.4], 0.9, 1.85],
    ];
    for (const [id, pos, rotY, sc] of foregroundRing) {
      currentMeshes.push(spawn(id, pos, rotY, sc, 1.1));
    }

    // 3. Towering Amphitheater of Namaqualand Desert Cliffs (194k tris each!)
    // namaqualand_cliff_02's sculpted rock face points along +Z, so atan2(-x, 4 - z) faces every cliff INWARD!
    const cliffArc: Array<[number, number, number, number]> = [
      [-19.5, -0.5, -2.5, 1.15],
      [-16.5, -0.4, -12.0, 1.28],
      [-7.5, -0.3, -17.8, 1.32],
      [3.5, -0.35, -18.5, 1.26],
      [14.2, -0.4, -13.2, 1.3],
      [19.8, -0.5, -3.2, 1.18],
      [-10.5, 2.4, -24.5, 1.65],
      [8.5, 2.2, -25.2, 1.6],
    ];
    for (const [x, y, z, sc] of cliffArc) {
      const faceCenterRotY = Math.atan2(-x, 4.0 - z) + (rand() - 0.5) * 0.16;
      currentMeshes.push(spawn('namaqualand_cliff_02', [x, y, z], faceCenterRotY, sc, 1.0));
    }

    // Extra mid-distance canyon scatter boulders & distant rim cliffs
    const scatterCount = density === 'stress' ? 58 : 16;
    for (let i = 0; i < scatterCount; i++) {
      const angle = (i / scatterCount) * Math.PI * 2 + (rand() - 0.5) * 0.25;
      const radius = 9.5 + rand() * (density === 'stress' ? 28 : 14);
      const x = Math.cos(angle) * radius;
      const z = Math.sin(angle) * radius - 2.0;
      // Keep camera approach corridor around (0, y, 5..18) unobstructed
      if (Math.abs(x) < 4.5 && z > 4.5 && z < 20.0) continue;

      const pick = rand();
      // Only place 1-sided cliffs along the back/side canyon arc facing inward!
      const allowCliff = z < -5.0 && radius > 16.0;
      const id =
        allowCliff && pick > 0.72
          ? 'namaqualand_cliff_02'
          : pick < 0.5
            ? 'namaqualand_boulder_02'
            : 'boulder_01';
      const sc =
        id === 'namaqualand_cliff_02' ? 0.95 + rand() * 0.65 : 0.9 + rand() * 1.8;
      const rotY =
        id === 'namaqualand_cliff_02' ? Math.atan2(-x, 4.0 - z) : rand() * Math.PI * 2;
      currentMeshes.push(
        spawn(
          id,
          [x, -0.25 + Math.max(0, (radius - 12) * 0.04), z],
          rotY,
          sc,
          0.75,
          id === 'namaqualand_cliff_02' ? 0 : (rand() - 0.5) * 0.15,
          id === 'namaqualand_cliff_02' ? 0 : (rand() - 0.5) * 0.15
        )
      );
    }

    webnite.addMany(currentMeshes);
  };

  onProgress(95, 'Composing multi-million-triangle megascan sanctuary...');
  buildLayout('sanctuary');

  return {
    assets,
    heroMeshes,
    allMeshes: currentMeshes,
    rebuildDensity(density: SceneDensity) {
      buildLayout(density);
    },
    setHeroImportance(importance: number) {
      currentHeroImportance = importance;
      for (let i = 0; i < heroMeshes.length; i++) {
        heroMeshes[i].importance = i === 0 ? importance : importance * 0.75;
      }
    },
  };
}
