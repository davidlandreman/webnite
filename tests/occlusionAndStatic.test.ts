import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { buildClusterDAG } from '../src/lib/preprocess/index.js';
import {
  HIZ_BASE_HEIGHT,
  HIZ_BASE_WIDTH,
  HIZ_MIP_COUNT,
  HIZ_MIP_HEIGHTS,
  HIZ_MIP_OFFSETS,
  HIZ_MIP_WIDTHS,
  HIZ_TOTAL_FLOATS,
  WebniteGeometry,
  WebniteHiZPyramid,
  WebniteMesh,
  WebniteSystem,
} from '../src/lib/index.js';

function makeBoxRawMesh() {
  const geo = new THREE.BoxGeometry(1, 1, 1, 2, 2, 2);
  const pos = geo.getAttribute('position');
  const norm = geo.getAttribute('normal');
  const uv = geo.getAttribute('uv');
  const idx = geo.getIndex()!;
  return {
    positions: new Float32Array(pos.array),
    normals: new Float32Array(norm.array),
    uvs: new Float32Array(uv.array),
    indices: new Uint32Array(idx.array),
  };
}

describe('Webnite Hi-Z Occlusion, Small-Feature Culling & Static Batch Fast-Path', () => {
  it('computes exact non-overlapping 10-mip Hi-Z pyramid layout and initializes to far depth 1.0', () => {
    expect(HIZ_BASE_WIDTH).toBe(512);
    expect(HIZ_BASE_HEIGHT).toBe(256);
    expect(HIZ_MIP_COUNT).toBe(10);
    expect(HIZ_MIP_WIDTHS[0]).toBe(512);
    expect(HIZ_MIP_HEIGHTS[0]).toBe(256);
    expect(HIZ_MIP_WIDTHS[9]).toBe(1);
    expect(HIZ_MIP_HEIGHTS[9]).toBe(1);

    let expectedOff = 0;
    for (let m = 0; m < HIZ_MIP_COUNT; m++) {
      expect(HIZ_MIP_OFFSETS[m]).toBe(expectedOff);
      expectedOff += HIZ_MIP_WIDTHS[m] * HIZ_MIP_HEIGHTS[m];
    }
    expect(HIZ_TOTAL_FLOATS).toBe(expectedOff);

    const pyramid = new WebniteHiZPyramid();
    expect(pyramid.hizBuffer.count).toBe(HIZ_TOTAL_FLOATS);
    expect(pyramid.getBuildComputePasses()).toBeNull();

    const depthTex = new THREE.DepthTexture(1280, 720);
    pyramid.setDepthTexture(depthTex, 1280, 720);
    const passes = pyramid.getBuildComputePasses();
    expect(passes).not.toBeNull();
    expect(passes!.length).toBe(HIZ_MIP_COUNT);

    pyramid.setDepthTexture(null);
    expect(pyramid.getBuildComputePasses()).toBeNull();
  });

  it('skips scene-graph pollution & redundant CPU uploads for staticTransform batches and dispatches Hi-Z on frame 2', async () => {
    const dag = await buildClusterDAG(makeBoxRawMesh());
    const wGeo = new WebniteGeometry(dag);
    const scene = new THREE.Scene();
    const system = new WebniteSystem(scene, {
      occlusionCulling: true,
      minScreenSizePx: 2.0,
      hizDepthBias: 0.0003,
      enableVelocity: true,
      statsReadbackInterval: 0,
    });

    const staticMeshes: WebniteMesh[] = [];
    for (let i = 0; i < 8; i++) {
      const m = new WebniteMesh(wGeo, { color: 0xffffff }, 'static-boxes');
      m.position.set(i * 3, 0, -20);
      m.updateMatrixWorld(true);
      m.matrixAutoUpdate = false;
      m.staticTransform = true;
      staticMeshes.push(m);
    }
    system.addMany(staticMeshes);

    // Static meshes must NOT pollute scene.children (only the 1 shared proxyMesh is in scene!)
    expect(scene.children.length).toBe(1);
    expect(scene.children[0].name).toBe('WebniteBatch[static-boxes]');

    const camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.5, 500);
    camera.position.set(0, 4, 10);
    camera.lookAt(0, 0, -20);

    const computeCalls: number[] = [];
    const fakeRenderer = {
      getSize: (v: THREE.Vector2) => v.set(1280, 720),
      getPixelRatio: () => 1,
      compute: (list: any[]) => {
        computeCalls.push(list.length);
      },
    } as any;

    const depthTex = new THREE.DepthTexture(1280, 720);
    system.setOcclusionDepthTexture(depthTex, 1280, 720);

    // Frame 1: unified mega-buffer compute dispatches ONLY 4 global passes regardless of batch count!
    system.update(fakeRenderer, camera);
    expect(computeCalls[0]).toBe(4); // resetAll + histogramAll + solveBudget + selectAll

    // Frame 2: Hi-Z pyramid (10 mip passes) prepended into compute queue!
    system.update(fakeRenderer, camera);
    expect(computeCalls[1]).toBe(4 + HIZ_MIP_COUNT);

    // Adding 15 more distinct batches MUST STILL dispatch only 4 + HIZ_MIP_COUNT compute passes!
    for (let b = 0; b < 15; b++) {
      const m = new WebniteMesh(wGeo, { color: 0xffffff }, `extra-batch-${b}`);
      m.position.set(b * 2, 0, -15);
      m.updateMatrixWorld(true);
      m.staticTransform = true;
      system.add(m);
    }
    system.update(fakeRenderer, camera);
    expect(computeCalls[2]).toBe(4 + HIZ_MIP_COUNT);

    // Verify stats expose occlusion & small-feature counters
    const stats = system.getStats();
    expect(stats.culledOcclusion).toBe(0);
    expect(stats.culledSmallFeature).toBe(0);
    expect(stats.virtualizedTriangles).toBe((8 + 15) * wGeo.lod0TriangleCount);

    // Mutate a static mesh and verify markStaticDirty triggers clean re-sync
    staticMeshes[0].visible = false;
    system.markStaticDirty('static-boxes');
    system.update(fakeRenderer, camera);
    expect(system.getStats().virtualizedTriangles).toBe((7 + 15) * wGeo.lod0TriangleCount);

    system.dispose();
  });
});
