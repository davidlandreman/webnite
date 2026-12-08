import fs from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';

const CHROME_PATH = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const APP_URL = process.env.WEBNITE_URL || 'http://127.0.0.1:4173';
const OUT_DIR = path.resolve('screenshots');

async function main(): Promise<void> {
  await fs.mkdir(OUT_DIR, { recursive: true });

  console.log(`Launching Chrome with WebGPU at ${APP_URL}...`);
  const browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: false, // macOS Metal WebGPU hardware acceleration works reliably in headed mode
    args: [
      '--enable-unsafe-webgpu',
      '--enable-features=Vulkan,UseSkiaRenderer',
      '--use-angle=metal',
      '--ignore-gpu-blocklist',
      '--window-size=1280,760',
    ],
  });

  const context = await browser.newContext({
    viewport: { width: 1280, height: 720 },
    deviceScaleFactor: 1,
  });

  const page = await context.newPage();

  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];

  page.on('console', (msg) => {
    const text = msg.text();
    if (msg.type() === 'error') {
      consoleErrors.push(text);
      console.error(`[browser console.error] ${text}`);
    } else if (text.includes('WebGPU') || text.includes('WGSL') || text.includes('warning')) {
      console.log(`[browser ${msg.type()}] ${text}`);
    }
  });

  page.on('pageerror', (err) => {
    pageErrors.push(String(err));
    console.error(`[browser pageerror]`, err);
  });

  await page.goto(APP_URL, { waitUntil: 'domcontentloaded', timeout: 30_000 });

  // Wait for Webnite harness to finish loading all .wnite DAGs & 2K textures
  await page.waitForFunction(() => Boolean((window as any).__WEBNITE_HARNESS__), null, {
    timeout: 60_000,
  });

  const initInfo = await page.evaluate(() => {
    const h = (window as any).__WEBNITE_HARNESS__;
    return { backendName: h.backendName, isWebGPU: h.isWebGPU };
  });
  console.log('Initialized backend:', initInfo);

  // Let a few frames render & HUD update
  await page.waitForTimeout(800);

  // 1. Capture Hero Sanctuary PBR (250k budget)
  const snap = async (filename: string, settleMs = 450) => {
    await page.waitForTimeout(settleMs);
    // Force a GPU readback + let HUD update once
    await page.evaluate(async () => {
      await (window as any).__WEBNITE_HARNESS__.readStats();
    });
    await page.waitForTimeout(200);
    const outPath = path.join(OUT_DIR, filename);
    await page.screenshot({ path: outPath });
    console.log(`Saved screenshot: ${outPath}`);
  };

  await snap('01-sanctuary-pbr.png', 600);

  // 2. Close-up of Hero Marble Bust + Karoo Boulder PBR
  await page.evaluate(() => {
    const h = (window as any).__WEBNITE_HARNESS__;
    h.setCameraPreset('closeup');
    h.setTriangleBudget(300_000);
  });
  await snap('02-closeup-pbr.png');

  // 3. Micro-Triangles Wireframe on Close-Up
  await page.evaluate(() => {
    const h = (window as any).__WEBNITE_HARNESS__;
    h.setVisualizationMode('triangles');
  });
  await snap('03-closeup-triangles.png');

  // 4. Nanite Clusters Visualization on Sanctuary
  await page.evaluate(() => {
    const h = (window as any).__WEBNITE_HARNESS__;
    h.setCameraPreset('sanctuary');
    h.setTriangleBudget(250_000);
    h.setVisualizationMode('clusters');
  });
  await snap('04-sanctuary-clusters.png');

  // 5. LOD Level Heatmap on Sanctuary (proving continuous mixed-LOD cuts across same mesh!)
  await page.evaluate(() => {
    const h = (window as any).__WEBNITE_HARNESS__;
    h.setVisualizationMode('lod-level');
  });
  await snap('05-sanctuary-lod-heatmap.png');

  // 6. Cliff Micro-Mesh Detail PBR
  await page.evaluate(() => {
    const h = (window as any).__WEBNITE_HARNESS__;
    h.setVisualizationMode('pbr');
    h.setCameraPreset('cliff');
    h.setTriangleBudget(300_000);
  });
  await snap('06-cliff-pbr.png');

  // 7. Stress Density (~22M virtualized triangles!) Overview PBR
  await page.evaluate(() => {
    const h = (window as any).__WEBNITE_HARNESS__;
    h.setSceneDensity('stress');
    h.setCameraPreset('overview');
    h.setTriangleBudget(250_000);
    h.setVisualizationMode('pbr');
  });
  await snap('07-stress-overview-pbr.png', 700);

  const stressStats = await page.evaluate(async () => {
    return (window as any).__WEBNITE_HARNESS__.measure(30);
  });
  console.log('\n=== Stress Density (~22M tris) Measurement ===');
  console.log(JSON.stringify(stressStats, null, 2));

  // 8. Run Full Automated Benchmark Suite on Sanctuary Density
  await page.evaluate(() => {
    const h = (window as any).__WEBNITE_HARNESS__;
    h.setSceneDensity('sanctuary');
    h.setVisualizationMode('pbr');
  });
  await page.waitForTimeout(300);

  console.log('\nRunning full automated benchmark suite...');
  const report = await page.evaluate(async () => {
    return (window as any).__WEBNITE_HARNESS__.runFullBenchmark();
  });

  console.log('\n=== FULL BENCHMARK REPORT ===');
  console.log(JSON.stringify(report, null, 2));

  await fs.writeFile(
    path.join(OUT_DIR, 'benchmark-report.json'),
    JSON.stringify({ initInfo, stressStats, report, consoleErrors, pageErrors }, null, 2)
  );

  await browser.close();

  if (consoleErrors.length > 0 || pageErrors.length > 0) {
    console.error(`\nFAILED: ${consoleErrors.length} console errors, ${pageErrors.length} page errors`);
    process.exit(1);
  }
  if (!initInfo.isWebGPU) {
    console.error('\nFAILED: Did not initialize WebGPU backend (fell back to WebGL2)!');
    process.exit(1);
  }
  if (!report.allWithinBudget) {
    console.error('\nFAILED: One or more benchmark cases exceeded triangle budget!');
    process.exit(1);
  }
  if (report.cases.some((c: any) => c.renderedTriangles < 10_000)) {
    console.error('\nFAILED: One or more benchmark cases rendered fewer than 10,000 triangles!');
    process.exit(1);
  }
  console.log('\nALL BROWSER WEBGPU & BUDGET CHECKS PASSED!');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
