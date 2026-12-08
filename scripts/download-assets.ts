import fs from 'node:fs/promises';
import path from 'node:path';

interface PolyHavenFileEntry {
  url: string;
  size: number;
  md5?: string;
}

interface PolyHavenGltfEntry {
  url: string;
  size: number;
  include: Record<string, PolyHavenFileEntry>;
}

const MODEL_IDS = [
  'namaqualand_cliff_02',
  'namaqualand_boulder_02',
  'boulder_01',
  'marble_bust_01',
];

const TEXTURE_RES = '2k';
const HDRI_ID = 'kloofendal_48d_partly_cloudy_puresky';

async function downloadFile(url: string, destPath: string): Promise<void> {
  try {
    const stat = await fs.stat(destPath);
    if (stat.size > 0) {
      console.log(`  [cached] ${path.basename(destPath)} (${(stat.size / 1024).toFixed(0)} KB)`);
      return;
    }
  } catch {
    // not downloaded yet
  }

  await fs.mkdir(path.dirname(destPath), { recursive: true });
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} downloading ${url}`);
  }
  const buf = Buffer.from(await res.arrayBuffer());
  await fs.writeFile(destPath, buf);
  console.log(`  [downloaded] ${path.basename(destPath)} (${(buf.length / 1024).toFixed(0)} KB)`);
}

async function downloadModel(assetId: string): Promise<void> {
  console.log(`\nFetching Poly Haven CC0 megascan: ${assetId}`);
  const manifestRes = await fetch(`https://api.polyhaven.com/files/${assetId}`);
  if (!manifestRes.ok) {
    throw new Error(`Failed to fetch Poly Haven manifest for ${assetId}: ${manifestRes.status}`);
  }
  const data = (await manifestRes.json()) as any;
  const gltfEntry = data?.gltf?.[TEXTURE_RES]?.gltf as PolyHavenGltfEntry | undefined;
  if (!gltfEntry) {
    throw new Error(`Asset ${assetId} missing gltf[${TEXTURE_RES}]`);
  }

  const rawDir = path.resolve('raw-assets', assetId);
  const pubTexDir = path.resolve('public', 'assets', 'textures', assetId);
  await fs.mkdir(rawDir, { recursive: true });
  await fs.mkdir(pubTexDir, { recursive: true });

  // Download main .gltf
  const gltfFilename = `${assetId}_${TEXTURE_RES}.gltf`;
  await downloadFile(gltfEntry.url, path.join(rawDir, gltfFilename));

  // Download included .bin and PBR textures
  for (const [relPath, fileInfo] of Object.entries(gltfEntry.include)) {
    const rawDest = path.join(rawDir, relPath);
    await downloadFile(fileInfo.url, rawDest);

    if (relPath.startsWith('textures/')) {
      const texDest = path.join(pubTexDir, path.basename(relPath));
      await fs.copyFile(rawDest, texDest);
    }
  }

  // Also download 2K Displacement map if available (for micro-tessellated Nanite baking!)
  const dispInfo = data?.Displacement?.[TEXTURE_RES]?.jpg as PolyHavenFileEntry | undefined;
  if (dispInfo) {
    await downloadFile(dispInfo.url, path.join(rawDir, `${assetId}_disp_${TEXTURE_RES}.jpg`));
  }
}

async function downloadHdri(): Promise<void> {
  console.log(`\nFetching Poly Haven CC0 HDRI: ${HDRI_ID}`);
  const res = await fetch(`https://api.polyhaven.com/files/${HDRI_ID}`);
  if (!res.ok) {
    console.warn(`Could not fetch HDRI manifest (${res.status}); demo will use procedural sky IBL.`);
    return;
  }
  const data = (await res.json()) as any;
  const hdrInfo = data?.hdri?.['1k']?.hdr as PolyHavenFileEntry | undefined;
  if (!hdrInfo) {
    console.warn('HDRI 1k .hdr not found in manifest.');
    return;
  }
  await downloadFile(hdrInfo.url, path.resolve('public', 'assets', 'env', `${HDRI_ID}_1k.hdr`));
}

async function downloadGroundTextures(): Promise<void> {
  const groundId = 'rocky_terrain_02';
  console.log(`\nFetching Poly Haven CC0 seamless ground textures: ${groundId}`);
  const res = await fetch(`https://api.polyhaven.com/files/${groundId}`);
  if (!res.ok) return;
  const data = (await res.json()) as any;
  const destDir = path.resolve('public', 'assets', 'textures', 'ground');
  for (const key of ['Diffuse', 'nor_gl', 'Rough']) {
    const info = data?.[key]?.['2k']?.jpg as PolyHavenFileEntry | undefined;
    if (info) {
      await downloadFile(info.url, path.join(destDir, path.basename(info.url)));
    }
  }
}

async function main(): Promise<void> {
  for (const id of MODEL_IDS) {
    await downloadModel(id);
  }
  await downloadHdri();
  await downloadGroundTextures();
  console.log('\nAll CC0 Poly Haven photogrammetry megascans downloaded successfully!');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
