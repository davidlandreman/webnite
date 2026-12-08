import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import { buildClusterDAGFromGeometry } from '../src/lib/preprocess/index.js';
import {
  WebniteBudgetController,
  binToError,
  errorToBin,
  solveBudgetHistogramCPU,
} from '../src/lib/runtime/WebniteBudgetController.js';
import { BUDGET_HISTOGRAM_BINS, ROOT_PARENT_ERROR } from '../src/lib/types.js';

describe('Webnite Exact GPU-Matched Budget Histogram Solver', () => {
  it('matches integer-bin DAG cut selection with 100% single-triangle exactness across all budgets', async () => {
    const geom = new THREE.SphereGeometry(2.0, 64, 64);
    const dag = await buildClusterDAGFromGeometry(geom);

    const cam: [number, number, number] = [0, 0, 3.2];
    const projScale = 950;

    const project = (
      s: { cx: number; cy: number; cz: number; radius: number },
      err: number
    ): number => {
      if (err <= 0) return 0;
      if (err >= ROOT_PARENT_ERROR * 0.5) return Infinity;
      const dx = s.cx - cam[0];
      const dy = s.cy - cam[1];
      const dz = s.cz - cam[2];
      const dist = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz) - s.radius, 0.001);
      return (err / dist) * projScale;
    };

    const items = dag.clusters.map((c) => ({
      eSelf: project(c.selfBound, c.selfError),
      eParent: project(c.parentBound, c.parentError),
      triCount: c.triangleCount,
      isRoot: c.parentError >= ROOT_PARENT_ERROR * 0.5,
    }));

    for (const budget of [400, 1000, 2000, 3500, 5000, 7500, 20000]) {
      const solved = solveBudgetHistogramCPU(items, budget, 0.0);

      // Simulate Pass 3 exact bin selection
      let pass3Tris = 0;
      for (const it of items) {
        let bStart = errorToBin(it.eSelf);
        if (it.isRoot) bStart = Math.min(bStart, BUDGET_HISTOGRAM_BINS - 1);
        const bEnd = it.isRoot ? BUDGET_HISTOGRAM_BINS : errorToBin(it.eParent);
        if (bStart <= solved.chosenBin && bEnd > solved.chosenBin) {
          pass3Tris += it.triCount;
        }
      }

      // Single-triangle exactness between Pass 2 prediction and Pass 3 execution!
      expect(pass3Tris).toBe(solved.predictedTriangles);
      // Respects budget whenever coarsest root <= budget
      if (budget >= 400) {
        expect(pass3Tris).toBeLessThanOrEqual(budget);
      }
      expect(solved.resolvedThreshold).toBeCloseTo(binToError(solved.chosenBin), 6);
    }
  });

  it('allocates more triangles to higher-importance objects under a shared budget', async () => {
    const geom = new THREE.SphereGeometry(1.5, 48, 48);
    const dag = await buildClusterDAGFromGeometry(geom);

    // Two identical objects at the exact same distance, one with importance = 3.0 and one with 0.5
    const makeItems = (importance: number, tag: string) =>
      dag.clusters.map((c) => {
        const distSelf = Math.max(Math.hypot(c.selfBound.cx, c.selfBound.cy, c.selfBound.cz - 4.0) - c.selfBound.radius, 0.001);
        const distParent = Math.max(Math.hypot(c.parentBound.cx, c.parentBound.cy, c.parentBound.cz - 4.0) - c.parentBound.radius, 0.001);
        const isRoot = c.parentError >= ROOT_PARENT_ERROR * 0.5;
        return {
          tag,
          eSelf: c.selfError <= 0 ? 0 : (c.selfError * importance / distSelf) * 900,
          eParent: isRoot ? Infinity : (c.parentError * importance / distParent) * 900,
          triCount: c.triangleCount,
          isRoot,
        };
      });

    const hero = makeItems(3.0, 'hero');
    const bg = makeItems(0.5, 'bg');
    const combined = [...hero, ...bg];

    const sharedBudget = 3500;
    const solved = solveBudgetHistogramCPU(combined, sharedBudget, 0.0);

    let heroTris = 0;
    let bgTris = 0;
    for (const it of combined) {
      let bStart = errorToBin(it.eSelf);
      if (it.isRoot) bStart = Math.min(bStart, BUDGET_HISTOGRAM_BINS - 1);
      const bEnd = it.isRoot ? BUDGET_HISTOGRAM_BINS : errorToBin(it.eParent);
      if (bStart <= solved.chosenBin && bEnd > solved.chosenBin) {
        if (it.tag === 'hero') heroTris += it.triCount;
        else bgTris += it.triCount;
      }
    }

    expect(heroTris + bgTris).toBeLessThanOrEqual(sharedBudget);
    expect(heroTris).toBeGreaterThan(bgTris * 1.4);
  });

  it('adapts triangle budget smoothly in adaptive-fps mode', () => {
    const ctrl = new WebniteBudgetController({
      mode: 'adaptive-fps',
      triangleBudget: 200_000,
      targetFps: 60,
      minTriangleBudget: 30_000,
      maxTriangleBudget: 600_000,
    });

    // Simulate slow frames (33ms = 30 FPS) -> budget should decrease
    for (let i = 0; i < 20; i++) ctrl.recordFrameTime(33.3);
    const tightened = ctrl.effectiveTriangleBudget;
    expect(tightened).toBeLessThan(150_000);

    // Simulate fast frames (8ms = 120 FPS) -> budget should expand back up
    for (let i = 0; i < 40; i++) ctrl.recordFrameTime(8.0);
    expect(ctrl.effectiveTriangleBudget).toBeGreaterThan(tightened * 1.2);
  });
});
