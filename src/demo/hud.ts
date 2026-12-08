import type { BudgetMode, VisualizationMode, WebniteStats, WebniteSystem } from '../lib/index.js';
import type { BenchmarkReport } from './benchmark.js';
import type { CameraPresetId, SceneDensity } from './sceneBuilder.js';

export interface HudCallbacks {
  onCameraPreset: (id: CameraPresetId) => void;
  onSceneDensity: (density: SceneDensity) => void;
  onHeroImportance: (importance: number) => void;
  onRunBenchmark: () => Promise<BenchmarkReport>;
}

function fmtCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 10_000) return `${(n / 1_000).toFixed(1)}k`;
  return n.toLocaleString();
}

export class DemoHud {
  private readonly elFps = document.getElementById('stat-fps')!;
  private readonly elFrameMs = document.getElementById('stat-frametime')!;
  private readonly elBudgetPct = document.getElementById('stat-budget-pct')!;
  private readonly elBudgetBar = document.getElementById('budget-bar-fill')!;
  private readonly elVirtualTris = document.getElementById('stat-virtual-tris')!;
  private readonly elRenderedTris = document.getElementById('stat-rendered-tris')!;
  private readonly elReduction = document.getElementById('stat-reduction')!;
  private readonly elErrorPx = document.getElementById('stat-error-px')!;
  private readonly elClusters = document.getElementById('stat-clusters')!;
  private readonly elDrawCalls = document.getElementById('stat-drawcalls')!;
  private readonly elCulledFrustum = document.getElementById('stat-culled-frustum')!;
  private readonly elCulledBackface = document.getElementById('stat-culled-backface')!;

  private readonly modal = document.getElementById('benchmark-modal')!;
  private readonly benchOutput = document.getElementById('benchmark-output')!;
  private readonly btnBench = document.getElementById('btn-run-benchmark') as HTMLButtonElement;

  constructor(private readonly webnite: WebniteSystem, private readonly callbacks: HudCallbacks) {
    this._bindControls();
  }

  public show(backendName: string): void {
    document.getElementById('loading-overlay')?.classList.add('hidden');
    document.getElementById('hud-telemetry')?.classList.remove('hidden');
    document.getElementById('hud-controls')?.classList.remove('hidden');

    const badge = document.getElementById('backend-badge')!;
    badge.textContent = backendName;
    badge.className =
      backendName.toLowerCase().includes('webgpu') ? 'badge badge-webgpu' : 'badge badge-fallback';
  }

  public setLoadingProgress(pct: number, status: string): void {
    const bar = document.getElementById('loading-bar');
    const st = document.getElementById('loading-status');
    if (bar) bar.style.width = `${Math.max(5, Math.min(100, pct))}%`;
    if (st) st.textContent = status;
  }

  public updateTelemetry(fps: number, frameMs: number, stats: Readonly<WebniteStats>): void {
    this.elFps.textContent = Math.round(fps).toString();
    this.elFps.style.color = fps >= 55 ? '#34d399' : fps >= 30 ? '#fbbf24' : '#f87171';
    this.elFrameMs.textContent = `${frameMs.toFixed(1)} ms`;

    const budget = Math.max(1, stats.targetTriangleBudget);
    const pct = Math.min(100, (stats.renderedTriangles / budget) * 100);
    this.elBudgetPct.textContent = `${pct.toFixed(0)}% of ${fmtCount(budget)}`;
    this.elBudgetBar.style.width = `${pct}%`;

    this.elVirtualTris.textContent = `${fmtCount(stats.virtualizedTriangles)} tris`;
    this.elRenderedTris.textContent = `${fmtCount(stats.renderedTriangles)} tris`;

    const reduction =
      stats.virtualizedTriangles > 0
        ? (1 - stats.renderedTriangles / stats.virtualizedTriangles) * 100
        : 0;
    this.elReduction.textContent = `${reduction.toFixed(1)}%`;
    this.elErrorPx.textContent = `${stats.resolvedErrorThreshold.toFixed(2)} px`;
    this.elClusters.textContent = fmtCount(stats.renderedClusters);
    this.elDrawCalls.textContent = `${stats.drawCalls} indirect`;
    this.elCulledFrustum.textContent = fmtCount(stats.culledFrustum);
    this.elCulledBackface.textContent = fmtCount(stats.culledBackface);
  }

  public syncActiveVizButton(mode: VisualizationMode): void {
    const container = document.getElementById('ctrl-viz-buttons');
    container?.querySelectorAll('button').forEach((b) => {
      b.classList.toggle('active', b.dataset.viz === mode);
    });
  }

  public syncActiveCameraButton(preset: CameraPresetId): void {
    const container = document.getElementById('ctrl-camera-presets');
    container?.querySelectorAll('button').forEach((b) => {
      b.classList.toggle('active', b.dataset.cam === preset);
    });
  }

  public renderBenchmarkReport(report: BenchmarkReport): void {
    const rows = report.cases
      .map(
        (c) => `
      <tr>
        <td>${c.name}</td>
        <td>${c.avgFps}</td>
        <td>${c.avgFrameMs} ms</td>
        <td>${fmtCount(c.renderedTriangles)} / ${fmtCount(c.triangleBudget)}</td>
        <td>${c.resolvedErrorPx} px</td>
        <td style="color:${c.withinBudget ? '#34d399' : '#f87171'}">${c.withinBudget ? 'PASS' : 'OVER'}</td>
      </tr>`
      )
      .join('');

    this.benchOutput.innerHTML = `
      <div>Backend: <strong>${report.backend}</strong> &nbsp;|&nbsp; Avg FPS: <strong style="color:#34d399">${report.overallAvgFps}</strong> &nbsp;|&nbsp; Budget Compliance: <strong style="color:${report.allWithinBudget ? '#34d399' : '#f87171'}">${report.allWithinBudget ? 'ALL PASS' : 'CHECK'}</strong></div>
      <table class="bench-table">
        <thead>
          <tr>
            <th>Test Case</th>
            <th>FPS</th>
            <th>Frame</th>
            <th>Rendered / Budget</th>
            <th>Error</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
    this.modal.classList.remove('hidden');
  }

  private _bindControls(): void {
    const selMode = document.getElementById('ctrl-budget-mode') as HTMLSelectElement;
    const rowTri = document.getElementById('row-tri-budget')!;
    const rowFps = document.getElementById('row-target-fps')!;
    const rowErr = document.getElementById('row-fixed-error')!;

    selMode.addEventListener('change', () => {
      const mode = selMode.value as BudgetMode;
      this.webnite.budget.mode = mode;
      rowTri.classList.toggle('hidden', mode !== 'triangle-budget');
      rowFps.classList.toggle('hidden', mode !== 'adaptive-fps');
      rowErr.classList.toggle('hidden', mode !== 'fixed-error');
    });

    const sliderTri = document.getElementById('ctrl-tri-budget') as HTMLInputElement;
    const valTri = document.getElementById('val-tri-budget')!;
    sliderTri.addEventListener('input', () => {
      const n = Number(sliderTri.value);
      valTri.textContent = fmtCount(n);
      this.webnite.budget.setTriangleBudget(n);
    });

    const sliderFps = document.getElementById('ctrl-target-fps') as HTMLInputElement;
    const valFps = document.getElementById('val-target-fps')!;
    sliderFps.addEventListener('input', () => {
      const n = Number(sliderFps.value);
      valFps.textContent = `${n} FPS`;
      this.webnite.budget.targetFps = n;
    });

    const sliderErr = document.getElementById('ctrl-fixed-error') as HTMLInputElement;
    const valErr = document.getElementById('val-fixed-error')!;
    sliderErr.addEventListener('input', () => {
      const v = Number(sliderErr.value);
      valErr.textContent = `${v.toFixed(2)} px`;
      this.webnite.budget.fixedErrorPixels = v;
    });

    const sliderHero = document.getElementById('ctrl-hero-importance') as HTMLInputElement;
    const valHero = document.getElementById('val-hero-importance')!;
    sliderHero.addEventListener('input', () => {
      const v = Number(sliderHero.value);
      valHero.textContent = `${v.toFixed(2)}x`;
      this.callbacks.onHeroImportance(v);
    });

    document.getElementById('ctrl-viz-buttons')?.addEventListener('click', (e) => {
      const btn = (e.target as HTMLElement).closest('button');
      if (!btn?.dataset.viz) return;
      const mode = btn.dataset.viz as VisualizationMode;
      this.webnite.setVisualizationMode(mode);
      this.syncActiveVizButton(mode);
    });

    document.getElementById('ctrl-camera-presets')?.addEventListener('click', (e) => {
      const btn = (e.target as HTMLElement).closest('button');
      if (!btn?.dataset.cam) return;
      const preset = btn.dataset.cam as CameraPresetId;
      this.callbacks.onCameraPreset(preset);
      this.syncActiveCameraButton(preset);
    });

    const selDensity = document.getElementById('ctrl-scene-scale') as HTMLSelectElement;
    selDensity.addEventListener('change', () => {
      this.callbacks.onSceneDensity(selDensity.value as SceneDensity);
    });

    const chkFrustum = document.getElementById('ctrl-frustum') as HTMLInputElement;
    chkFrustum.addEventListener('change', () => {
      this.webnite.frustumCulling = chkFrustum.checked;
    });

    const chkBackface = document.getElementById('ctrl-backface') as HTMLInputElement;
    chkBackface.addEventListener('change', () => {
      this.webnite.backfaceCulling = chkBackface.checked;
    });

    const chkFreeze = document.getElementById('ctrl-freeze') as HTMLInputElement;
    chkFreeze.addEventListener('change', () => {
      this.webnite.freezeCulling = chkFreeze.checked;
    });

    this.btnBench.addEventListener('click', async () => {
      this.btnBench.disabled = true;
      this.modal.classList.remove('hidden');
      this.benchOutput.textContent = 'Running automated GPU budget & camera sweep...';
      try {
        const report = await this.callbacks.onRunBenchmark();
        this.renderBenchmarkReport(report);
      } catch (err) {
        this.benchOutput.textContent = `Benchmark error: ${String(err)}`;
      } finally {
        this.btnBench.disabled = false;
      }
    });

    document.getElementById('btn-close-benchmark')?.addEventListener('click', () => {
      this.modal.classList.add('hidden');
    });
  }
}
