import type * as THREE from 'three';
import type { WebGPURenderer } from 'three/webgpu';
import type { WebniteStats, WebniteSystem } from '../lib/index.js';
import { CAMERA_PRESETS } from './sceneBuilder.js';
import type { CameraPresetId } from './sceneBuilder.js';

export interface BenchmarkCaseResult {
  name: string;
  cameraPreset: CameraPresetId;
  triangleBudget: number;
  avgFps: number;
  avgFrameMs: number;
  p95FrameMs: number;
  virtualizedTriangles: number;
  renderedTriangles: number;
  renderedClusters: number;
  resolvedErrorPx: number;
  drawCalls: number;
  culledFrustum: number;
  culledBackface: number;
  withinBudget: boolean;
}

export interface BenchmarkReport {
  backend: string;
  timestamp: string;
  cases: BenchmarkCaseResult[];
  allWithinBudget: boolean;
  overallAvgFps: number;
}

export async function measureFrames(
  renderer: WebGPURenderer,
  scene: THREE.Scene,
  camera: THREE.PerspectiveCamera,
  webnite: WebniteSystem,
  frames = 30
): Promise<{ avgFps: number; avgFrameMs: number; p95FrameMs: number; stats: Readonly<WebniteStats> }> {
  // Warm up 5 frames so GPU pipelines & caches settle
  for (let i = 0; i < 5; i++) {
    await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
  }

  const times: number[] = [];
  let last = performance.now();

  for (let i = 0; i < frames; i++) {
    await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
    const now = performance.now();
    times.push(now - last);
    last = now;
  }

  // Trigger an exact GPU readback for the latest frame
  webnite.update(renderer, camera);
  renderer.render(scene, camera);
  const stats = await webnite.readbackStatsAsync(renderer);

  const sorted = [...times].sort((a, b) => a - b);
  const avgFrameMs = times.reduce((a, b) => a + b, 0) / Math.max(1, times.length);
  const p95FrameMs = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] ?? avgFrameMs;
  const avgFps = 1000 / Math.max(0.1, avgFrameMs);

  return { avgFps, avgFrameMs, p95FrameMs, stats: { ...stats } };
}

/**
 * Automated Webnite test harness: sweeps across camera presets and runtime
 * triangle budgets, verifying GPU-driven dynamic reconfiguration and FPS.
 */
export async function runAutomatedBenchmark(
  renderer: WebGPURenderer,
  scene: THREE.Scene,
  camera: THREE.PerspectiveCamera,
  webnite: WebniteSystem,
  applyCameraPreset: (id: CameraPresetId) => void,
  backendName: string,
  onStatus?: (msg: string) => void
): Promise<BenchmarkReport> {
  const prevMode = webnite.budget.mode;
  const prevBudget = webnite.budget.triangleBudget;
  const prevMinErr = webnite.budget.minErrorPixels;

  webnite.budget.mode = 'triangle-budget';
  webnite.budget.minErrorPixels = 0.25;

  const testCases: Array<{ name: string; cam: CameraPresetId; budget: number }> = [
    { name: 'Sanctuary — Tight 60k Budget', cam: 'sanctuary', budget: 60_000 },
    { name: 'Sanctuary — Balanced 200k Budget', cam: 'sanctuary', budget: 200_000 },
    { name: 'Sanctuary — High 500k Budget', cam: 'sanctuary', budget: 500_000 },
    { name: 'Hero Close-Up — 250k Budget', cam: 'closeup', budget: 250_000 },
    { name: 'Cliff Micro-Detail — 250k Budget', cam: 'cliff', budget: 250_000 },
    { name: 'Canyon Overview — 180k Budget', cam: 'overview', budget: 180_000 },
  ];

  const results: BenchmarkCaseResult[] = [];

  for (let i = 0; i < testCases.length; i++) {
    const tc = testCases[i];
    onStatus?.(`Running test ${i + 1}/${testCases.length}: ${tc.name}...`);
    applyCameraPreset(tc.cam);
    webnite.budget.setTriangleBudget(tc.budget);

    const m = await measureFrames(renderer, scene, camera, webnite, 24);
    // Allow tiny margin if scene root minimum exceeds a super-tight budget
    const withinBudget = m.stats.renderedTriangles <= tc.budget;

    results.push({
      name: tc.name,
      cameraPreset: tc.cam,
      triangleBudget: tc.budget,
      avgFps: Number(m.avgFps.toFixed(1)),
      avgFrameMs: Number(m.avgFrameMs.toFixed(2)),
      p95FrameMs: Number(m.p95FrameMs.toFixed(2)),
      virtualizedTriangles: m.stats.virtualizedTriangles,
      renderedTriangles: m.stats.renderedTriangles,
      renderedClusters: m.stats.renderedClusters,
      resolvedErrorPx: Number(m.stats.resolvedErrorThreshold.toFixed(3)),
      drawCalls: m.stats.drawCalls,
      culledFrustum: m.stats.culledFrustum,
      culledBackface: m.stats.culledBackface,
      withinBudget,
    });
  }

  // Restore user settings
  webnite.budget.mode = prevMode;
  webnite.budget.setTriangleBudget(prevBudget);
  webnite.budget.minErrorPixels = prevMinErr;
  applyCameraPreset(CAMERA_PRESETS.sanctuary.id);

  const overallAvgFps =
    results.reduce((s, r) => s + r.avgFps, 0) / Math.max(1, results.length);

  return {
    backend: backendName,
    timestamp: new Date().toISOString(),
    cases: results,
    allWithinBudget: results.every((r) => r.withinBudget),
    overallAvgFps: Number(overallAvgFps.toFixed(1)),
  };
}
