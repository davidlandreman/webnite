import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { WebniteSystem } from '../lib/index.js';
import type { BudgetMode, VisualizationMode } from '../lib/index.js';
import { measureFrames, runAutomatedBenchmark } from './benchmark.js';
import { DemoHud } from './hud.js';
import { CAMERA_PRESETS, loadAndBuildMegascanScene } from './sceneBuilder.js';
import type { CameraPresetId, SceneDensity } from './sceneBuilder.js';

declare global {
  interface Window {
    __WEBNITE_HARNESS__?: any;
  }
}

async function bootstrap(): Promise<void> {
  const container = document.getElementById('app')!;

  const renderer = new WebGPURenderer({
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  container.appendChild(renderer.domElement);

  await renderer.init();

  const isWebGPU = Boolean((renderer.backend as any)?.isWebGPUBackend);
  const backendName = isWebGPU ? 'WebGPU' : 'WebGL2 Fallback';

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(
    52,
    window.innerWidth / window.innerHeight,
    0.1,
    400
  );

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.minDistance = 1.2;
  controls.maxDistance = 65;

  const applyCameraPreset = (id: CameraPresetId): void => {
    const p = CAMERA_PRESETS[id] ?? CAMERA_PRESETS.sanctuary;
    camera.position.set(...p.position);
    controls.target.set(...p.target);
    controls.update();
  };
  applyCameraPreset('sanctuary');

  const webnite = new WebniteSystem(scene, {
    budget: {
      mode: 'triangle-budget',
      triangleBudget: 250_000,
      minTriangleBudget: 35_000,
      maxTriangleBudget: 1_200_000,
      targetFps: 60,
      minErrorPixels: 0.35,
      fixedErrorPixels: 1.0,
    },
    frustumCulling: true,
    backfaceCulling: true,
    visualizationMode: 'pbr',
    statsReadbackInterval: 8,
  });

  let sceneHandles: Awaited<ReturnType<typeof loadAndBuildMegascanScene>> | null = null;

  const hud = new DemoHud(webnite, {
    onCameraPreset: (id) => applyCameraPreset(id),
    onSceneDensity: (density: SceneDensity) => sceneHandles?.rebuildDensity(density),
    onHeroImportance: (imp: number) => sceneHandles?.setHeroImportance(imp),
    onRunBenchmark: () =>
      runAutomatedBenchmark(renderer, scene, camera, webnite, applyCameraPreset, backendName),
  });

  hud.setLoadingProgress(5, `Initialized ${backendName}. Loading megascan DAGs...`);

  sceneHandles = await loadAndBuildMegascanScene(scene, webnite, (pct, msg) => {
    hud.setLoadingProgress(pct, msg);
  });

  // Render first frame & wait for initial GPU stats readback before hiding loader
  webnite.update(renderer, camera);
  renderer.render(scene, camera);
  await webnite.readbackStatsAsync(renderer);

  hud.show(backendName);

  // Resize handler
  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  // Main high-FPS animation loop
  let lastTime = performance.now();
  let smoothedMs = 16.67;
  let hudAccumMs = 0;

  renderer.setAnimationLoop(() => {
    const now = performance.now();
    const dtMs = Math.max(0.1, Math.min(200, now - lastTime));
    lastTime = now;

    smoothedMs = smoothedMs * 0.9 + dtMs * 0.1;
    webnite.budget.recordFrameTime(dtMs);

    controls.update();
    webnite.update(renderer, camera);
    renderer.render(scene, camera);

    hudAccumMs += dtMs;
    if (hudAccumMs >= 120) {
      hudAccumMs = 0;
      hud.updateTelemetry(1000 / smoothedMs, smoothedMs, webnite.getStats());
    }
  });

  // Expose deterministic programmatic harness API for automated browser verification
  window.__WEBNITE_HARNESS__ = {
    backendName,
    isWebGPU,
    setCameraPreset(id: CameraPresetId) {
      applyCameraPreset(id);
      hud.syncActiveCameraButton(id);
    },
    setCamera(pos: [number, number, number], target: [number, number, number]) {
      camera.position.set(...pos);
      controls.target.set(...target);
      controls.update();
    },
    setVisualizationMode(mode: VisualizationMode) {
      webnite.setVisualizationMode(mode);
      hud.syncActiveVizButton(mode);
    },
    setBudgetMode(mode: BudgetMode) {
      webnite.budget.mode = mode;
    },
    setTriangleBudget(budget: number) {
      webnite.budget.setTriangleBudget(budget);
      const slider = document.getElementById('ctrl-tri-budget') as HTMLInputElement | null;
      const valEl = document.getElementById('val-tri-budget');
      if (slider) slider.value = String(budget);
      if (valEl) valEl.textContent = `${Math.round(budget / 1000)}k`;
    },
    setSceneDensity(density: SceneDensity) {
      sceneHandles?.rebuildDensity(density);
      const sel = document.getElementById('ctrl-scene-scale') as HTMLSelectElement | null;
      if (sel) sel.value = density;
    },
    setHeroImportance(imp: number) {
      sceneHandles?.setHeroImportance(imp);
    },
    setFreezeCulling(freeze: boolean) {
      webnite.freezeCulling = freeze;
    },
    async readStats() {
      webnite.update(renderer, camera);
      renderer.render(scene, camera);
      return webnite.readbackStatsAsync(renderer);
    },
    async measure(frames = 25) {
      return measureFrames(renderer, scene, camera, webnite, frames);
    },
    async runFullBenchmark() {
      return runAutomatedBenchmark(renderer, scene, camera, webnite, applyCameraPreset, backendName);
    },
  };
}

bootstrap().catch((err) => {
  console.error('Webnite bootstrap failed:', err);
  const st = document.getElementById('loading-status');
  if (st) st.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
});
