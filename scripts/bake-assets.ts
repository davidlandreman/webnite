import fs from 'node:fs/promises';
import path from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import sharp from 'sharp';
import {
  buildClusterDAG,
  encodeWnite,
  subdivideAndDisplaceMesh,
} from '../src/lib/preprocess/index.js';
import type { RawMeshData } from '../src/lib/types.js';

interface AssetBakeConfig {
  id: string;
  label: string;
  /** Target subdivisions for displacement micro-tessellation if native triangles are below threshold. */
  subdivideIfBelowTris: number;
  displacementScale: number;
  /** Normalize/center bottom to y=0? */
  groundPivot: boolean;
  /** Optional uniform scale normalization to natural world meters. */
  targetMaxExtent?: number;
}

const ASSETS: AssetBakeConfig[] = [
  {
    id: 'namaqualand_cliff_02',
    label: 'Namaqualand Desert Cliff',
    subdivideIfBelowTris: 180_000,
    displacementScale: 0.045,
    groundPivot: true,
  },
  {
    id: 'namaqualand_boulder_02',
    label: 'Namaqualand Karoo Boulder',
    subdivideIfBelowTris: 120_000,
    displacementScale: 0.035,
    groundPivot: true,
  },
  {
    id: 'boulder_01',
    label: 'Weathered Lichen Boulder',
    subdivideIfBelowTris: 120_000,
    displacementScale: 0.0,
    groundPivot: true,
  },
  {
    id: 'marble_bust_01',
    label: 'Classical Marble Bust',
    subdivideIfBelowTris: 80_000,
    displacementScale: 0.0,
    groundPivot: true,
    targetMaxExtent: 2.2,
  },
];

async function loadGltfRawMesh(gltfPath: string): Promise<RawMeshData> {
  const io = new NodeIO();
  const doc = await io.read(gltfPath);
  const root = doc.getRoot();

  const allPositions: number[] = [];
  const allNormals: number[] = [];
  const allUvs: number[] = [];
  const allIndices: number[] = [];

  let vertexOffset = 0;

  for (const mesh of root.listMeshes()) {
    for (const prim of mesh.listPrimitives()) {
      const posAcc = prim.getAttribute('POSITION');
      const normAcc = prim.getAttribute('NORMAL');
      const uvAcc = prim.getAttribute('TEXCOORD_0');
      const idxAcc = prim.getIndices();
      if (!posAcc) continue;

      const count = posAcc.getCount();
      const pos = new Float32Array(3);
      const norm = new Float32Array(3);
      const uv = new Float32Array(2);

      for (let i = 0; i < count; i++) {
        posAcc.getElement(i, pos as any);
        allPositions.push(pos[0], pos[1], pos[2]);

        if (normAcc) {
          normAcc.getElement(i, norm as any);
          allNormals.push(norm[0], norm[1], norm[2]);
        } else {
          allNormals.push(0, 1, 0);
        }

        if (uvAcc) {
          uvAcc.getElement(i, uv as any);
          // glTF UV v=0 is top; Three.js ImageTexture flipY=true expects v flipped unless texture.flipY=false.
          // We set texture.flipY = false (glTF standard!) in the demo so raw UVs match directly.
          allUvs.push(uv[0], uv[1]);
        } else {
          allUvs.push(0, 0);
        }
      }

      if (idxAcc) {
        const idxCount = idxAcc.getCount();
        for (let i = 0; i < idxCount; i++) {
          allIndices.push(idxAcc.getScalar(i) + vertexOffset);
        }
      } else {
        for (let i = 0; i < count; i++) {
          allIndices.push(i + vertexOffset);
        }
      }

      vertexOffset += count;
    }
  }

  return {
    positions: new Float32Array(allPositions),
    normals: new Float32Array(allNormals),
    uvs: new Float32Array(allUvs),
    indices: new Uint32Array(allIndices),
  };
}

async function loadDisplacementImage(
  imgPath: string
): Promise<{ data: Float32Array; width: number; height: number } | null> {
  try {
    await fs.access(imgPath);
  } catch {
    return null;
  }

  const { data, info } = await sharp(imgPath)
    .greyscale()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const out = new Float32Array(info.width * info.height);
  for (let i = 0; i < out.length; i++) {
    out[i] = data[i] / 255.0;
  }
  return { data: out, width: info.width, height: info.height };
}

function normalizeGeometryPlacement(
  mesh: RawMeshData,
  groundPivot: boolean,
  targetMaxExtent?: number
): void {
  let minX = Infinity,
    minY = Infinity,
    minZ = Infinity;
  let maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity;

  const vertCount = mesh.positions.length / 3;
  for (let i = 0; i < vertCount; i++) {
    const x = mesh.positions[i * 3];
    const y = mesh.positions[i * 3 + 1];
    const z = mesh.positions[i * 3 + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }

  const cx = (minX + maxX) * 0.5;
  const cy = groundPivot ? minY : (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;

  const maxDim = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-4);
  const scale = targetMaxExtent ? targetMaxExtent / maxDim : 1.0;

  for (let i = 0; i < vertCount; i++) {
    mesh.positions[i * 3] = (mesh.positions[i * 3] - cx) * scale;
    mesh.positions[i * 3 + 1] = (mesh.positions[i * 3 + 1] - cy) * scale;
    mesh.positions[i * 3 + 2] = (mesh.positions[i * 3 + 2] - cz) * scale;
  }
}

async function discoverTextures(assetId: string): Promise<Record<string, string>> {
  const texDir = path.resolve('public', 'assets', 'textures', assetId);
  const files = await fs.readdir(texDir);
  const out: Record<string, string> = {};
  for (const f of files) {
    const url = `/assets/textures/${assetId}/${f}`;
    if (f.includes('_diff_')) out.map = url;
    else if (f.includes('_nor_gl_')) out.normalMap = url;
    else if (f.includes('_arm_')) out.armMap = url;
    else if (f.includes('_rough_')) out.roughnessMap = url;
    else if (f.includes('_ao_')) out.aoMap = url;
  }
  return out;
}

async function main(): Promise<void> {
  const outMeshesDir = path.resolve('public', 'assets', 'meshes');
  await fs.mkdir(outMeshesDir, { recursive: true });

  const manifest: Record<string, any> = {};

  for (const cfg of ASSETS) {
    const rawDir = path.resolve('raw-assets', cfg.id);
    const gltfPath = path.join(rawDir, `${cfg.id}_2k.gltf`);
    console.log(`\n=== Baking Webnite Cluster DAG: ${cfg.id} (${cfg.label}) ===`);

    const t0 = performance.now();
    let raw = await loadGltfRawMesh(gltfPath);
    const nativeTris = raw.indices.length / 3;
    console.log(
      `  Native glTF: ${nativeTris.toLocaleString()} tris, ${(raw.positions.length / 3).toLocaleString()} verts`
    );

    normalizeGeometryPlacement(raw, cfg.groundPivot, cfg.targetMaxExtent);

    // Optional displacement-map micro-tessellation for true micro-polygon Nanite detail
    if (nativeTris < cfg.subdivideIfBelowTris) {
      const dispPath = path.join(rawDir, `${cfg.id}_disp_2k.jpg`);
      const disp = cfg.displacementScale > 0 ? await loadDisplacementImage(dispPath) : null;
      const steps = nativeTris * 4 < cfg.subdivideIfBelowTris * 0.6 ? 2 : 1;
      console.log(
        `  Micro-tessellating (${steps}x subdivision${disp ? ` + real 2K displacement scale=${cfg.displacementScale}` : ''})...`
      );
      raw = await subdivideAndDisplaceMesh(
        raw,
        steps,
        disp ? { ...disp, scale: cfg.displacementScale, midLevel: 0.5 } : undefined
      );
      console.log(
        `  Tessellated: ${(raw.indices.length / 3).toLocaleString()} tris, ${(raw.positions.length / 3).toLocaleString()} verts`
      );
    }

    const dag = await buildClusterDAG(raw, {
      onProgress({ level, clusters, triangles }) {
        console.log(
          `    LOD ${level}: ${clusters.toString().padStart(5)} clusters | ${triangles
            .toLocaleString()
            .padStart(9)} tris`
        );
      },
    });

    const wniteBuf = encodeWnite(dag);
    const wniteFilename = `${cfg.id}.wnite`;
    const wnitePath = path.join(outMeshesDir, wniteFilename);
    await fs.writeFile(wnitePath, Buffer.from(wniteBuf));

    const elapsedSec = ((performance.now() - t0) / 1000).toFixed(2);
    const sizeMB = (wniteBuf.byteLength / (1024 * 1024)).toFixed(2);
    console.log(
      `  Baked ${wniteFilename}: ${sizeMB} MB | ${dag.clusters.length.toLocaleString()} total clusters across ${dag.levelCount} levels (${elapsedSec}s)`
    );

    manifest[cfg.id] = {
      id: cfg.id,
      label: cfg.label,
      wniteUrl: `/assets/meshes/${wniteFilename}`,
      textures: await discoverTextures(cfg.id),
      nativeTriangles: nativeTris,
      lod0Triangles: dag.lod0TriangleCount,
      totalClusterTriangles: dag.totalClusterTriangles,
      clusterCount: dag.clusters.length,
      levelCount: dag.levelCount,
      vertexCount: dag.vertexCount,
      bounds: dag.bounds,
      fileBytes: wniteBuf.byteLength,
      levelStats: dag.levelStats,
    };
  }

  const manifestPath = path.resolve('public', 'assets', 'manifest.json');
  await fs.writeFile(manifestPath, JSON.stringify(manifest, null, 2));
  console.log(`\nWrote asset manifest to ${manifestPath}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
