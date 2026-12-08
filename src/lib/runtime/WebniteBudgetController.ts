import {
  BUDGET_HISTOGRAM_BINS,
  HISTOGRAM_MIN_ERROR,
  ROOT_PARENT_ERROR,
} from '../types.js';
import type { BudgetMode } from '../types.js';

/** Upper bound of the logarithmic pixel-error histogram (pixels). */
export const SOLVER_MAX_ERROR = 4096.0;
export const SOLVER_LOG_MIN = Math.log2(HISTOGRAM_MIN_ERROR);
export const SOLVER_LOG_MAX = Math.log2(SOLVER_MAX_ERROR);
export const SOLVER_LOG_RANGE = SOLVER_LOG_MAX - SOLVER_LOG_MIN;
export const SOLVER_NUM_LOG_STEPS = BUDGET_HISTOGRAM_BINS - 2; // 126 steps across bins [1..127]

/**
 * Map a finite projected screen-space pixel error to histogram bin `b` in `[0..127]`.
 * Only root clusters (`isRoot = true`) have `bEnd = 128`, guaranteeing that at bin 127
 * every non-root cluster turns off cleanly and hands off crack-free to the root cut.
 */
export function errorToBin(errorPx: number): number {
  if (errorPx <= 0) return 0;
  if (errorPx >= SOLVER_MAX_ERROR) return BUDGET_HISTOGRAM_BINS - 1;
  const clamped = Math.max(errorPx, HISTOGRAM_MIN_ERROR);
  const t = ((Math.log2(clamped) - SOLVER_LOG_MIN) / SOLVER_LOG_RANGE) * SOLVER_NUM_LOG_STEPS;
  const bin = Math.ceil(t) + 1;
  return Math.max(1, Math.min(BUDGET_HISTOGRAM_BINS - 1, bin));
}

/**
 * Inverse mapping: exact pixel-error threshold represented by histogram bin `b`.
 */
export function binToError(bin: number): number {
  if (bin <= 0) return 0;
  const clamped = Math.min(bin, BUDGET_HISTOGRAM_BINS - 1);
  return Math.pow(
    2,
    SOLVER_LOG_MIN + ((clamped - 1) / SOLVER_NUM_LOG_STEPS) * SOLVER_LOG_RANGE
  );
}

/**
 * CPU reference implementation of the exact GPU difference-array prefix-sum
 * complexity budget solver. Used for unit tests and verification.
 */
export function solveBudgetHistogramCPU(
  clusters: Array<{ eSelf: number; eParent: number; triCount: number; isRoot?: boolean }>,
  triangleBudget: number,
  minErrorPx = 0.5
): { chosenBin: number; resolvedThreshold: number; predictedTriangles: number; lod0Triangles: number } {
  const addTris = new Uint32Array(BUDGET_HISTOGRAM_BINS);
  const subTris = new Uint32Array(BUDGET_HISTOGRAM_BINS);

  for (const c of clusters) {
    let bStart = errorToBin(c.eSelf);
    if (c.isRoot || c.eParent >= ROOT_PARENT_ERROR * 0.5) {
      bStart = Math.min(bStart, BUDGET_HISTOGRAM_BINS - 1);
    }
    const bEnd = c.eParent >= ROOT_PARENT_ERROR * 0.5 ? BUDGET_HISTOGRAM_BINS : errorToBin(c.eParent);
    if (bStart < bEnd) {
      addTris[bStart] += c.triCount;
      if (bEnd < BUDGET_HISTOGRAM_BINS) {
        subTris[bEnd] += c.triCount;
      }
    }
  }

  const minBin = errorToBin(minErrorPx);
  let running = 0;
  let lod0Triangles = 0;
  let chosenBin = BUDGET_HISTOGRAM_BINS - 1;
  let predictedTriangles = 0;
  let found = false;

  for (let k = 0; k < BUDGET_HISTOGRAM_BINS; k++) {
    running = running + addTris[k] - subTris[k];
    if (k === 0) lod0Triangles = running;
    if (!found && k >= minBin && running <= triangleBudget) {
      chosenBin = k;
      predictedTriangles = running;
      found = true;
    }
  }

  if (!found) {
    predictedTriangles = running;
  }

  return {
    chosenBin,
    resolvedThreshold: binToError(chosenBin),
    predictedTriangles,
    lod0Triangles,
  };
}

export interface BudgetControllerConfig {
  mode?: BudgetMode;
  /** Target triangle budget when in 'triangle-budget' or initial budget for 'adaptive-fps'. */
  triangleBudget?: number;
  /** Minimum triangle floor for adaptive-fps mode. */
  minTriangleBudget?: number;
  /** Maximum triangle ceiling for adaptive-fps mode. */
  maxTriangleBudget?: number;
  /** Target frames per second for 'adaptive-fps' mode (default 60). */
  targetFps?: number;
  /** Minimum pixel-error floor (prevents wasting triangles on sub-pixel detail, default 0.5 px). */
  minErrorPixels?: number;
  /** Explicit pixel-error threshold used in 'fixed-error' mode (default 1.0 px). */
  fixedErrorPixels?: number;
}

/**
 * Dynamic runtime complexity budget controller.
 *
 * Supports three modes:
 *  - 'triangle-budget': GPU solves the exact tightest pixel-error threshold each frame
 *    so the entire scene fits inside `triangleBudget` triangles in 0-frame lag.
 *  - 'adaptive-fps': Dynamically scales `activeTriangleBudget` via smoothed frame-time
 *    PID feedback to hold `targetFps` steadily while maximizing geometric detail.
 *  - 'fixed-error': Classic Nanite pixel-error mode (e.g. 1.0 px error everywhere).
 */
export class WebniteBudgetController {
  public mode: BudgetMode;
  public triangleBudget: number;
  public minTriangleBudget: number;
  public maxTriangleBudget: number;
  public targetFps: number;
  public minErrorPixels: number;
  public fixedErrorPixels: number;

  private _activeAdaptiveBudget: number;
  private _smoothedFrameMs = 16.67;

  constructor(config: BudgetControllerConfig = {}) {
    this.mode = config.mode ?? 'triangle-budget';
    this.triangleBudget = config.triangleBudget ?? 250_000;
    this.minTriangleBudget = config.minTriangleBudget ?? 25_000;
    this.maxTriangleBudget = config.maxTriangleBudget ?? 1_500_000;
    this.targetFps = config.targetFps ?? 60;
    this.minErrorPixels = config.minErrorPixels ?? 0.5;
    this.fixedErrorPixels = config.fixedErrorPixels ?? 1.0;
    this._activeAdaptiveBudget = this.triangleBudget;
  }

  /** Effective triangle budget fed into the GPU solver for the current frame. */
  get effectiveTriangleBudget(): number {
    if (this.mode === 'adaptive-fps') {
      return Math.round(this._activeAdaptiveBudget);
    }
    return Math.round(this.triangleBudget);
  }

  /** Update smoothed frame time (in ms) and adjust adaptive budget if in 'adaptive-fps' mode. */
  public recordFrameTime(frameMs: number): void {
    const clampedMs = Math.max(1, Math.min(200, frameMs));
    this._smoothedFrameMs = this._smoothedFrameMs * 0.88 + clampedMs * 0.12;

    if (this.mode !== 'adaptive-fps') {
      this._activeAdaptiveBudget = this.triangleBudget;
      return;
    }

    const targetMs = 1000 / Math.max(15, this.targetFps);
    const ratio = this._smoothedFrameMs / targetMs;

    // Deadband [0.92, 1.06] avoids jitter when already hitting target FPS
    if (ratio > 1.06) {
      // Running slower than target -> tighten complexity budget rapidly
      const factor = Math.max(0.75, 1.0 - (ratio - 1.0) * 0.35);
      this._activeAdaptiveBudget = Math.max(
        this.minTriangleBudget,
        this._activeAdaptiveBudget * factor
      );
    } else if (ratio < 0.90) {
      // Headroom available -> expand complexity budget smoothly
      const factor = Math.min(1.08, 1.0 + (0.95 - ratio) * 0.15);
      this._activeAdaptiveBudget = Math.min(
        this.maxTriangleBudget,
        this._activeAdaptiveBudget * factor
      );
    }
  }

  get smoothedFps(): number {
    return 1000 / Math.max(0.1, this._smoothedFrameMs);
  }

  public setTriangleBudget(triangles: number): void {
    this.triangleBudget = Math.max(5_000, triangles);
    this._activeAdaptiveBudget = this.triangleBudget;
  }
}
