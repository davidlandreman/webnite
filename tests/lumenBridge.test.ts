import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { buildClusterDAGFromGeometry } from '../src/lib/preprocess/index.js';
import {
  PREV_INSTANCE_VEC4_STRIDE,
  WebniteGeometry,
  WebniteMesh,
  WebniteSystem,
} from '../src/lib/index.js';

function createMockRenderer() {
  return {
    getSize(target: THREE.Vector2) {
      return target.set(1280, 720);
    },
    getPixelRatio() {
      return 1;
    },
    compute(_nodes: any) {
      // No-op in headless unit test
    },
  } as any;
}

describe('Webnite -> WebLumen bridge hooks', () => {
  it('exposes coarsest root clusters and bounding spheres on WebniteGeometry', async () => {
    const sphere = new THREE.SphereGeometry(2.0, 24, 18);
    const dag = await buildClusterDAGFromGeometry(sphere);
    const geo = new WebniteGeometry(dag);

    const roots = geo.getRootClusters();
    expect(roots.length).toBeGreaterThan(0);
    const maxLevel = Math.max(...dag.clusters.map((c) => c.lodLevel));
    for (const c of roots) {
      expect(c.lodLevel).toBe(maxLevel);
      expect(c.bounds.radius).toBeGreaterThan(0);
    }

    const coarseBounds = geo.getCoarseBounds();
    expect(coarseBounds.length).toBe(roots.length);
    expect(coarseBounds[0].radius).toBeGreaterThan(0.5);
  });

  it('exports coarse proxy batches and increments revision on scene mutations', async () => {
    const box = new THREE.BoxGeometry(2, 4, 2, 4, 4, 4);
    const dag = await buildClusterDAGFromGeometry(box);
    const geo = new WebniteGeometry(dag);

    const scene = new THREE.Scene();
    const system = new WebniteSystem(scene);
    const rev0 = system.getRevision();

    const m1 = new WebniteMesh(
      geo,
      { color: '#cc6644', emissive: '#ff9900', emissiveIntensity: 1.5, castShadow: true },
      'pillar'
    );
    m1.position.set(10, 2, -5);
    m1.updateMatrixWorld(true);

    const m2 = new WebniteMesh(geo, { color: '#cc6644' }, 'pillar');
    m2.position.set(-4, 0, 8);
    m2.visible = false;

    system.add(m1).add(m2);
    expect(system.getRevision()).toBeGreaterThan(rev0);

    const batches = system.getCoarseProxyBatches();
    expect(batches).toHaveLength(1);
    expect(batches[0].batchKey).toBe('pillar');
    expect(batches[0].instances).toHaveLength(1); // hidden m2 filtered out
    expect(batches[0].instances[0].mesh).toBe(m1);
    expect(batches[0].instances[0].matrixWorld.elements[12]).toBeCloseTo(10);
    expect(batches[0].coarseClusterBounds.length).toBeGreaterThan(0);
    expect(batches[0].emissiveIntensity).toBeCloseTo(1.5);
    expect(batches[0].castShadow).toBe(true);

    // Disabling Webnite returns empty proxy list and increments revision
    const revBeforeDisable = system.getRevision();
    system.setEnabled(false);
    expect(system.getRevision()).toBeGreaterThan(revBeforeDisable);
    expect(system.getCoarseProxyBatches()).toHaveLength(0);
    system.dispose();
  });

  it('respects giProxy: false and toggles 0-instance batch visibility via setPrewarmVisible', async () => {
    const box = new THREE.BoxGeometry(1, 1, 1, 2, 2, 2);
    const dag = await buildClusterDAGFromGeometry(box);
    const geo = new WebniteGeometry(dag);

    const scene = new THREE.Scene();
    const system = new WebniteSystem(scene);
    system.registerBatch('empty_batch', geo, { color: '#ffffff' }, 8);

    const decal = new WebniteMesh(geo, { color: '#ff0000', giProxy: false }, 'decal_batch');
    system.add(decal);
    expect(system.getCoarseProxyBatches()).toHaveLength(0);

    const emptyProxyMesh = (system as any)._batches.get('empty_batch').proxyMesh as THREE.Mesh;
    expect(emptyProxyMesh.visible).toBe(false);
    system.setPrewarmVisible(true);
    expect(emptyProxyMesh.visible).toBe(true);
    system.setPrewarmVisible(false);
    expect(emptyProxyMesh.visible).toBe(false);
    system.dispose();
  });

  it('tracks previous-frame per-instance matrices accurately when enableVelocity is true', async () => {
    const box = new THREE.BoxGeometry(1, 1, 1, 2, 2, 2);
    const dag = await buildClusterDAGFromGeometry(box);
    const geo = new WebniteGeometry(dag);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, 16 / 9, 0.1, 200);
    camera.position.set(0, 5, 15);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();

    const system = new WebniteSystem(scene, {
      enableVelocity: true,
      statsReadbackInterval: 0,
    });
    expect(system.isVelocityEnabled()).toBe(true);

    const carA = new WebniteMesh(geo, { color: '#ff2244' }, 'car');
    const carB = new WebniteMesh(geo, { color: '#2288ff' }, 'car');
    carA.position.set(1, 0, 0);
    carB.position.set(10, 0, 0);
    system.add(carA).add(carB);

    const renderer = createMockRenderer();
    const globalState = (system as any)._globalState;
    const internalBatch = (system as any)._batches.get('car');
    expect(globalState.globalPrevInstanceDataArray).toBeInstanceOf(Float32Array);
    expect(globalState.globalPrevInstanceBuffer).toBeTruthy();

    const stride = PREV_INSTANCE_VEC4_STRIDE * 4;
    const prevAt = (localIdx: number) =>
      globalState.globalPrevInstanceDataArray[(internalBatch.instStart + localIdx) * stride + 12];

    // Frame 1: prev matrix must match current matrix (zero first-frame velocity spike)
    system.update(renderer, camera);
    expect(prevAt(0)).toBeCloseTo(1);
    expect(prevAt(1)).toBeCloseTo(10);

    // Frame 2: move carA to x=5, carB to x=14 -> prev should still be 1 and 10
    carA.position.set(5, 0, 0);
    carB.position.set(14, 0, 0);
    system.update(renderer, camera);
    expect(prevAt(0)).toBeCloseTo(1);
    expect(prevAt(1)).toBeCloseTo(10);

    // Frame 3: remove carA so carB shifts to slot 0, move carB to x=20 -> prev at slot 0 must be 14!
    system.remove(carA);
    carB.position.set(20, 0, 0);
    system.update(renderer, camera);
    expect(prevAt(0)).toBeCloseTo(14);

    system.dispose();
  });

  it('separates static vs dynamic GI proxy batches and tracks staticProxyRevision cleanly', async () => {
    const box = new THREE.BoxGeometry(2, 2, 2, 2, 2, 2);
    const dag = await buildClusterDAGFromGeometry(box);
    const geo = new WebniteGeometry(dag);

    const scene = new THREE.Scene();
    const system = new WebniteSystem(scene, { statsReadbackInterval: 0 });
    const rev0 = system.getStaticProxyRevision();

    // Static building trim with GI enabled
    const staticMesh = new WebniteMesh(geo, { color: '#cccccc' }, 'arch_static');
    staticMesh.staticTransform = true;
    staticMesh.position.set(5, 2, 0);
    staticMesh.updateMatrixWorld(true);

    // Dynamic car with giProxy: false (must NOT trigger dynamic GI proxy scans!)
    const dynamicCar = new WebniteMesh(geo, { color: '#ff2222', giProxy: false }, 'car_dyn');
    dynamicCar.staticTransform = false;
    dynamicCar.position.set(1, 0.5, 0);
    dynamicCar.updateMatrixWorld(true);

    system.add(staticMesh).add(dynamicCar);
    expect(system.getStaticProxyRevision()).toBeGreaterThan(rev0);
    expect(system.hasDynamicProxyBatches()).toBe(false);
    expect(system.getCoarseProxyBatches('static')).toHaveLength(1);
    expect(system.getCoarseProxyBatches('static')[0].allStatic).toBe(true);
    expect(system.getCoarseProxyBatches('dynamic')).toHaveLength(0);

    // Adding a dynamic GI-participating mesh flips hasDynamicProxyBatches() to true
    const dynGi = new WebniteMesh(geo, { color: '#22aa44', giProxy: true }, 'moving_crate');
    dynGi.staticTransform = false;
    dynGi.position.set(0, 1, 2);
    dynGi.updateMatrixWorld(true);
    system.add(dynGi);

    expect(system.hasDynamicProxyBatches()).toBe(true);
    expect(system.getCoarseProxyBatches('static')).toHaveLength(1);
    expect(system.getCoarseProxyBatches('dynamic')).toHaveLength(1);
    expect(system.getCoarseProxyBatches('dynamic')[0].allStatic).toBe(false);

    system.remove(dynGi);
    expect(system.hasDynamicProxyBatches()).toBe(false);

    system.dispose();
  });
});
