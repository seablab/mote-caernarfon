/**
 * WHY: populates the local Tornus Layer-1 Asset Bridge cache via `POST /api/tornus/assets/pack`
 * with verified CC0 Poly Haven photographed PBR textures (ground + architectural) and game-ready
 * real-time `.gltf` 3D models, writing a clean zero-latency manifest at `public/assets/aaa/pack.json`.
 */
import * as fs from 'node:fs';
import * as path from 'node:path';

const BASE = process.env.TORNUS_URL || 'http://localhost:5174';
const OUT = path.resolve(process.cwd(), 'public/assets/aaa/pack.json');

const PACK_ITEMS = [
    // 5 Real Photographed PBR Ground Layers (layers 0..4 in GPU texture_2d_array)
    { key: 'ground_grass', kind: 'texture', id: 'leafy_grass', resolution: '1k' },
    { key: 'ground_forest', kind: 'texture', id: 'leaves_forest_ground', resolution: '1k' },
    { key: 'ground_beach', kind: 'texture', id: 'aerial_beach_02', resolution: '1k' },
    { key: 'ground_rock', kind: 'texture', id: 'aerial_ground_rock', resolution: '1k' },
    { key: 'ground_cobble', kind: 'texture', id: 'cobblestone_02', resolution: '1k' },

    // 8 Real Photographed PBR Architectural & Organic Layers (layers 5..12 in GPU texture_2d_array)
    { key: 'mat_limestone', kind: 'texture', id: 'castle_brick_02_white', resolution: '1k' },
    { key: 'mat_sandstone', kind: 'texture', id: 'large_sandstone_blocks_01', resolution: '1k' },
    { key: 'mat_roman_stone', kind: 'texture', id: 'medieval_blocks_02', resolution: '1k' },
    { key: 'mat_slate_roof', kind: 'texture', id: 'castle_wall_slates', resolution: '1k' },
    { key: 'mat_terracotta', kind: 'texture', id: 'clay_roof_tiles_02', resolution: '1k' },
    { key: 'mat_wood_planks', kind: 'texture', id: 'brown_planks_05', resolution: '1k' },
    { key: 'mat_red_brick', kind: 'texture', id: 'castle_brick_02_red', resolution: '1k' },
    { key: 'mat_oak_bark', kind: 'texture', id: 'bark_brown_01', resolution: '1k' },

    // 9 Real CC0 Photogrammetry glTF 2.0 3D Hero Models (all polycount-safe, real PBR diff/nor/arm!)
    { key: 'model_ship', kind: 'model', id: 'dutch_ship_medium', resolution: '1k' },
    { key: 'model_fern', kind: 'model', id: 'fern_02', resolution: '1k' },
    { key: 'model_shrub', kind: 'model', id: 'shrub_03', resolution: '1k' },
    { key: 'model_sorrel', kind: 'model', id: 'shrub_sorrel_01', resolution: '1k' },
    { key: 'model_rock', kind: 'model', id: 'rock_07', resolution: '1k' },
    { key: 'model_barrel', kind: 'model', id: 'wine_barrel_01', resolution: '1k' },
    { key: 'model_crate', kind: 'model', id: 'wooden_crate_01', resolution: '1k' },
    { key: 'model_lamp', kind: 'model', id: 'street_lamp_02', resolution: '1k' },
    { key: 'model_firepit', kind: 'model', id: 'stone_fire_pit', resolution: '1k' },
];

async function downloadTo(url: string, dest: string): Promise<number> {
    if (fs.existsSync(dest) && fs.statSync(dest).size > 200) return fs.statSync(dest).size;
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    const res = await fetch(url, { headers: { 'User-Agent': 'TornusCaernarfonSync/1.0' }, signal: AbortSignal.timeout(25_000) });
    if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
    const buf = Buffer.from(await res.arrayBuffer());
    fs.writeFileSync(dest, buf);
    return buf.length;
}

async function syncDirectlyFromPolyHaven(): Promise<void> {
    console.log(`[AAA Sync] Tornus server not running at ${BASE} — syncing ${PACK_ITEMS.length} CC0 assets directly from Poly Haven API into .tornus-cache/assets/...`);
    const cacheRoot = path.resolve(process.cwd(), '.tornus-cache/assets');
    const items: Record<string, { id: string; provider: string; kind: string; name: string; resolution: string; license: string; attribution: string; urls: Record<string, string>; files: string[]; totalBytes: number; cached: boolean }> = {};
    let totalMB = 0;

    for (const item of PACK_ITEMS) {
        const res = await fetch(`https://api.polyhaven.com/files/${encodeURIComponent(item.id)}`, {
            headers: { 'User-Agent': 'TornusCaernarfonSync/1.0' },
            signal: AbortSignal.timeout(15_000),
        });
        if (!res.ok) throw new Error(`Poly Haven API HTTP ${res.status} for ${item.id}`);
        const data = (await res.json()) as Record<string, any>;
        const urls: Record<string, string> = {};
        const files: string[] = [];
        let bytes = 0;
        const relDir = `polyhaven/${item.kind}/${item.id}/${item.resolution}`;

        if (item.kind === 'texture') {
            const mapSpecs: Array<[string, string[]]> = [
                ['diffuse', ['Diffuse', 'col', 'albedo']],
                ['normal', ['nor_gl', 'Normal']],
                ['roughness', ['Rough', 'roughness']],
                ['ao', ['AO', 'ao']],
                ['displacement', ['Displacement', 'disp']],
            ];
            for (const [slot, keys] of mapSpecs) {
                const block = keys.map((k) => data[k]?.[item.resolution]).find(Boolean);
                const fileObj = block?.jpg ?? block?.png;
                if (!fileObj?.url) continue;
                const ext = fileObj.url.endsWith('.png') ? '.png' : '.jpg';
                const rel = `${relDir}/${slot}${ext}`;
                bytes += await downloadTo(fileObj.url, path.join(cacheRoot, rel));
                urls[slot] = `/api/tornus/assets/files/${rel}`;
                files.push(rel);
            }
        } else {
            const gltfObj = data.gltf?.[item.resolution]?.gltf;
            if (!gltfObj?.url) throw new Error(`No 1k glTF entry for ${item.id}`);
            const mainName = path.basename(new URL(gltfObj.url).pathname);
            const mainRel = `${relDir}/${mainName}`;
            bytes += await downloadTo(gltfObj.url, path.join(cacheRoot, mainRel));
            urls.gltf = `/api/tornus/assets/files/${mainRel}`;
            files.push(mainRel);
            const includes = (gltfObj.include ?? {}) as Record<string, { url: string }>;
            for (const [incPath, incObj] of Object.entries(includes)) {
                if (!incObj?.url) continue;
                const incRel = `${relDir}/${incPath}`;
                bytes += await downloadTo(incObj.url, path.join(cacheRoot, incRel));
                files.push(incRel);
            }
        }
        totalMB += bytes / (1024 * 1024);
        items[item.key] = {
            id: item.id,
            provider: 'polyhaven',
            kind: item.kind,
            name: item.id,
            resolution: item.resolution,
            license: 'CC0 1.0',
            attribution: 'Poly Haven (CC0)',
            urls,
            files,
            totalBytes: bytes,
            cached: false,
        };
        console.log(`  ✓ ${item.key.padEnd(16)} <- polyhaven:${item.id} (${(bytes / 1024).toFixed(0)} KB)`);
    }

    fs.mkdirSync(path.dirname(OUT), { recursive: true });
    fs.writeFileSync(OUT, JSON.stringify({ resolvedAt: new Date().toISOString(), items, errors: {} }, null, 2), 'utf-8');
    console.log(`[AAA Sync] Direct Poly Haven sync complete (${totalMB.toFixed(1)} MB) -> ${OUT}`);
}

async function main() {
    try {
        console.log(`[AAA Sync] Calling Tornus Layer-1 Asset Bridge batch endpoint: POST ${BASE}/api/tornus/assets/pack (${PACK_ITEMS.length} CC0 assets)...`);
        const resp = await fetch(`${BASE}/api/tornus/assets/pack`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ items: PACK_ITEMS }),
            signal: AbortSignal.timeout(4000),
        });
        if (!resp.ok) throw new Error(`Tornus /api/tornus/assets/pack HTTP ${resp.status}`);
        const pack = (await resp.json()) as {
            resolvedAt: string;
            items: Record<string, { id: string; provider: string; kind: string; name: string; urls: Record<string, string>; totalBytes: number; cached: boolean }>;
            errors: Record<string, string>;
        };
        const okCount = Object.keys(pack.items).length;
        const errCount = Object.keys(pack.errors).length;
        let totalMB = 0;
        for (const [k, v] of Object.entries(pack.items)) {
            totalMB += (v.totalBytes || 0) / (1024 * 1024);
            console.log(`  ✓ ${k.padEnd(16)} <- ${v.provider}:${v.id} (${Object.keys(v.urls).join(', ')}, ${((v.totalBytes || 0) / 1024).toFixed(0)} KB${v.cached ? ', cached' : ''})`);
        }
        if (errCount > 0) console.error('  ✗ Errors:', pack.errors);
        fs.mkdirSync(path.dirname(OUT), { recursive: true });
        fs.writeFileSync(OUT, JSON.stringify(pack, null, 2), 'utf-8');
        console.log(`[AAA Sync] Resolved ${okCount}/${PACK_ITEMS.length} CC0 assets (${totalMB.toFixed(1)} MB total) -> ${OUT}`);
        if (errCount > 0) process.exit(1);
    } catch {
        await syncDirectlyFromPolyHaven();
    }
}

main().catch((err) => {
    console.error('[AAA Sync Fatal]', err);
    process.exit(1);
});
