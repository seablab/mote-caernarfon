/**
 * WHY: streams authentic 1-metre bare-earth airborne LiDAR DTM directly from the Welsh Government's
 * national Cloud Optimized GeoTIFF (`wales_dtm_32bit_cog.tif`, EPSG:27700) via HTTP Range requests
 * and `node:zlib` (zero external dependencies) for the 2.048 x 2.048 km Caernarfon & Segontium core.
 *
 * Output:
 *  - `public/gis/caernarfon/lidar_1m.bin` (2048 x 2048 Float32, exact 1.0 m/pixel in EPSG:27700)
 *  - `public/gis/caernarfon/lidar_meta.json` (exact BNG bounds, coverage stats, landmark elevations)
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { CAERNARFON_LANDMARKS, CAERNARFON_PATCH } from '../src/gis/bng.ts';

const COG_URL = 'https://dmwproductionblob.blob.core.windows.net/cogs/lidar/wales_dtm_32bit_cog.tif';
const ROOT = path.resolve(import.meta.dirname, '..');
const OUT_PUBLIC = path.join(ROOT, 'public/gis/caernarfon');

/** 2048 x 2048 m (1.0 m/px) core covering Menai Strait waterfront, Caernarfon Castle, Walled Town, Slate Quay, Seiont Gorge & Segontium. */
export const LIDAR_PATCH = {
    minEasting: 247100,
    minNorthing: 361600,
    sizeM: 2048,
    gridSize: 2048,
} as const;

async function fetchRange(start: number, length: number): Promise<Buffer> {
    const end = start + length - 1;
    for (let attempt = 0; attempt < 4; attempt++) {
        try {
            const res = await fetch(COG_URL, { headers: { Range: `bytes=${start}-${end}` } });
            if (res.status !== 206 && res.status !== 200) throw new Error(`HTTP ${res.status} for range ${start}-${end}`);
            return Buffer.from(await res.arrayBuffer());
        } catch (err) {
            if (attempt === 3) throw err;
            await new Promise((r) => setTimeout(r, 400 * (attempt + 1)));
        }
    }
    throw new Error(`Range fetch failed ${start}-${end}`);
}

interface CogHeader {
    width: number;
    height: number;
    tileW: number;
    tileH: number;
    tilesAcross: number;
    tileOffsetsOff: number;
    tileCountsOff: number;
    scaleX: number;
    scaleY: number;
    originE: number;
    originN: number;
    noData: number;
    crsAscii: string;
}

async function readCogHeader(): Promise<CogHeader> {
    const head = await fetchRange(0, 65536);
    if (head.toString('ascii', 0, 2) !== 'II' || head.readUInt16LE(2) !== 43) {
        throw new Error('Expected Little-Endian BigTIFF COG');
    }
    const ifdOff = Number(head.readBigUInt64LE(8));
    const tagCount = Number(head.readBigUInt64LE(ifdOff));
    const tags = new Map<number, { type: number; cnt: number; val: number; rawOff: number }>();
    for (let i = 0; i < tagCount; i++) {
        const o = ifdOff + 8 + i * 20;
        const tag = head.readUInt16LE(o);
        const type = head.readUInt16LE(o + 2);
        const cnt = Number(head.readBigUInt64LE(o + 4));
        const val = Number(head.readBigUInt64LE(o + 12));
        tags.set(tag, { type, cnt, val, rawOff: o + 12 });
    }
    const width = tags.get(256)!.val;
    const height = tags.get(257)!.val;
    const tileW = tags.get(322)!.val;
    const tileH = tags.get(323)!.val;
    const tileOffsetsOff = tags.get(324)!.val;
    const tileCountsOff = tags.get(325)!.val;
    const scaleOff = tags.get(33550)!.val;
    const tieOff = tags.get(33922)!.val;
    const crsTag = tags.get(34737);
    const noDataTag = tags.get(42113);

    const scaleX = head.readDoubleLE(scaleOff);
    const scaleY = head.readDoubleLE(scaleOff + 8);
    const originE = head.readDoubleLE(tieOff + 24);
    const originN = head.readDoubleLE(tieOff + 32);
    const crsAscii = crsTag ? head.toString('ascii', crsTag.val, crsTag.val + crsTag.cnt).replace(/\0+$/, '') : 'EPSG:27700';
    let noData = -9999;
    if (noDataTag) {
        const s = noDataTag.cnt <= 8
            ? head.toString('ascii', noDataTag.rawOff, noDataTag.rawOff + noDataTag.cnt).replace(/\0+$/, '')
            : head.toString('ascii', noDataTag.val, noDataTag.val + noDataTag.cnt).replace(/\0+$/, '');
        const parsed = Number(s);
        if (Number.isFinite(parsed)) noData = parsed;
    }

    return {
        width,
        height,
        tileW,
        tileH,
        tilesAcross: Math.ceil(width / tileW),
        tileOffsetsOff,
        tileCountsOff,
        scaleX,
        scaleY,
        originE,
        originN,
        noData,
        crsAscii,
    };
}

async function main() {
    console.log('[LiDAR] Reading Welsh Government 1m DTM BigTIFF COG header...');
    const cog = await readCogHeader();
    console.log(`[LiDAR] CRS=${cog.crsAscii} | ${cog.width}x${cog.height} @ ${cog.scaleX}m x ${cog.scaleY}m | origin=(E ${cog.originE}, N ${cog.originN}) | noData=${cog.noData}`);

    const minE = LIDAR_PATCH.minEasting;
    const maxE = minE + LIDAR_PATCH.sizeM;
    const minN = LIDAR_PATCH.minNorthing;
    const maxN = minN + LIDAR_PATCH.sizeM;

    const px0 = Math.floor((minE - cog.originE) / cog.scaleX);
    const px1 = Math.ceil((maxE - cog.originE) / cog.scaleX) - 1;
    const py0 = Math.floor((cog.originN - maxN) / cog.scaleY);
    const py1 = Math.ceil((cog.originN - minN) / cog.scaleY) - 1;

    const tx0 = Math.floor(px0 / cog.tileW);
    const tx1 = Math.floor(px1 / cog.tileW);
    const ty0 = Math.floor(py0 / cog.tileH);
    const ty1 = Math.floor(py1 / cog.tileH);

    const tileCoords: Array<{ tx: number; ty: number; idx: number }> = [];
    for (let ty = ty0; ty <= ty1; ty++) {
        for (let tx = tx0; tx <= tx1; tx++) {
            tileCoords.push({ tx, ty, idx: ty * cog.tilesAcross + tx });
        }
    }
    console.log(`[LiDAR] Streaming ${tileCoords.length} tiles (tx=${tx0}..${tx1}, ty=${ty0}..${ty1}) covering E ${minE}..${maxE}, N ${minN}..${maxN}...`);

    // Fetch exact offset & byteCount rows (one contiguous HTTP Range per row!)
    const rowTileInfo = new Map<number, { offset: number; length: number }>();
    for (let ty = ty0; ty <= ty1; ty++) {
        const firstIdx = ty * cog.tilesAcross + tx0;
        const count = tx1 - tx0 + 1;
        const [offBuf, cntBuf] = await Promise.all([
            fetchRange(cog.tileOffsetsOff + firstIdx * 8, count * 8),
            fetchRange(cog.tileCountsOff + firstIdx * 4, count * 4),
        ]);
        for (let k = 0; k < count; k++) {
            const idx = firstIdx + k;
            rowTileInfo.set(idx, {
                offset: Number(offBuf.readBigUInt64LE(k * 8)),
                length: cntBuf.readUInt32LE(k * 4),
            });
        }
    }

    // Load Terrarium regional DEM as fallback strictly for open-water noData cells in Menai Strait
    const regionalDem = new Float32Array(fs.readFileSync(path.join(OUT_PUBLIC, 'dem.bin')).buffer);
    const regMinE = CAERNARFON_PATCH.centerEasting - CAERNARFON_PATCH.halfSizeM;
    const regMaxN = CAERNARFON_PATCH.centerNorthing + CAERNARFON_PATCH.halfSizeM;
    const regSpan = CAERNARFON_PATCH.halfSizeM * 2;
    const regSize = CAERNARFON_PATCH.gridSize;
    const sampleRegional = (e: number, n: number): number => {
        const fx = ((e - regMinE) / regSpan) * regSize - 0.5;
        const fy = ((regMaxN - n) / regSpan) * regSize - 0.5;
        const x0 = Math.max(0, Math.min(regSize - 2, Math.floor(fx)));
        const y0 = Math.max(0, Math.min(regSize - 2, Math.floor(fy)));
        const tx = Math.max(0, Math.min(1, fx - x0));
        const ty = Math.max(0, Math.min(1, fy - y0));
        const v00 = regionalDem[y0 * regSize + x0]!;
        const v10 = regionalDem[y0 * regSize + x0 + 1]!;
        const v01 = regionalDem[(y0 + 1) * regSize + x0]!;
        const v11 = regionalDem[(y0 + 1) * regSize + x0 + 1]!;
        return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty;
    };

    const out = new Float32Array(LIDAR_PATCH.gridSize * LIDAR_PATCH.gridSize).fill(NaN);
    let totalBytes = 0;
    let validPixels = 0;

    // Fetch & inflate 1m LiDAR tiles in batches of 12
    for (let i = 0; i < tileCoords.length; i += 12) {
        const batch = tileCoords.slice(i, i + 12);
        const rawTiles = await Promise.all(
            batch.map(async (tc) => {
                const info = rowTileInfo.get(tc.idx)!;
                if (!info || info.length === 0 || info.offset === 0) return null;
                totalBytes += info.length;
                const compressed = await fetchRange(info.offset, info.length);
                const raw = zlib.inflateSync(compressed);
                return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
            }),
        );

        for (let b = 0; b < batch.length; b++) {
            const floats = rawTiles[b];
            if (!floats) continue;
            const { tx, ty } = batch[b]!;
            const tileBaseX = tx * cog.tileW;
            const tileBaseY = ty * cog.tileH;
            for (let ly = 0; ly < cog.tileH; ly++) {
                const gy = tileBaseY + ly;
                const northing = cog.originN - (gy + 0.5) * cog.scaleY;
                const outY = Math.floor(maxN - northing);
                if (outY < 0 || outY >= LIDAR_PATCH.gridSize) continue;
                for (let lx = 0; lx < cog.tileW; lx++) {
                    const gx = tileBaseX + lx;
                    const easting = cog.originE + (gx + 0.5) * cog.scaleX;
                    const outX = Math.floor(easting - minE);
                    if (outX < 0 || outX >= LIDAR_PATCH.gridSize) continue;
                    const v = floats[ly * cog.tileW + lx]!;
                    if (Number.isFinite(v) && Math.abs(v - cog.noData) > 1 && v > -50 && v < 1500) {
                        out[outY * LIDAR_PATCH.gridSize + outX] = v;
                        validPixels++;
                    }
                }
            }
        }
    }

    // Fill open-water / tidal noData cells cleanly using regional bathymetry (Menai Strait & deep Seiont channel)
    let minElev = Infinity, maxElev = -Infinity;
    let filledWater = 0;
    for (let y = 0; y < LIDAR_PATCH.gridSize; y++) {
        const n = maxN - (y + 0.5);
        for (let x = 0; x < LIDAR_PATCH.gridSize; x++) {
            const i = y * LIDAR_PATCH.gridSize + x;
            let v = out[i]!;
            if (!Number.isFinite(v)) {
                const e = minE + (x + 0.5);
                v = Math.min(-0.8, sampleRegional(e, n));
                out[i] = v;
                filledWater++;
            } else if (v < 0.25) {
                // Keep LiDAR tidal mudflats & river channels gently submerged under our 0.05m ODN water plane
                v = Math.min(v, -0.45);
                out[i] = v;
            }
            if (v < minElev) minElev = v;
            if (v > maxElev) maxElev = v;
        }
    }

    // Write 1m LiDAR binary & metadata
    const binPath = path.join(OUT_PUBLIC, 'lidar_1m.bin');
    fs.writeFileSync(binPath, Buffer.from(out.buffer, out.byteOffset, out.byteLength));

    const sampleLidar = (e: number, n: number): number | null => {
        const x = Math.floor(e - minE);
        const y = Math.floor(maxN - n);
        if (x < 0 || x >= LIDAR_PATCH.gridSize || y < 0 || y >= LIDAR_PATCH.gridSize) return null;
        return Number(out[y * LIDAR_PATCH.gridSize + x]!.toFixed(2));
    };

    const meta = {
        source: 'Welsh Government National 1m LiDAR Composite DTM (DataMapWales wales_dtm_32bit_cog.tif, Open Government Licence)',
        crs: cog.crsAscii,
        minEasting: minE,
        minNorthing: minN,
        maxEasting: maxE,
        maxNorthing: maxN,
        sizeM: LIDAR_PATCH.sizeM,
        gridSize: LIDAR_PATCH.gridSize,
        pixelSizeM: 1.0,
        validLidarPixels: validPixels,
        waterBathymetryFilledPixels: filledWater,
        coveragePct: Number(((validPixels / (LIDAR_PATCH.gridSize * LIDAR_PATCH.gridSize)) * 100).toFixed(1)),
        downloadedCompressedMB: Number((totalBytes / 1e6).toFixed(2)),
        elevationRangeM: { min: Number(minElev.toFixed(2)), max: Number(maxElev.toFixed(2)) },
        landmarks: Object.fromEntries(
            Object.entries(CAERNARFON_LANDMARKS)
                .map(([k, v]) => [k, { bng: v.bng, elevM: sampleLidar(v.easting, v.northing) }])
                .filter(([, v]) => (v as { elevM: number | null }).elevM !== null),
        ),
        generatedAt: new Date().toISOString(),
    };
    fs.writeFileSync(path.join(OUT_PUBLIC, 'lidar_meta.json'), JSON.stringify(meta, null, 2));

    console.log(`[DONE] Streamed ${(totalBytes / 1e6).toFixed(2)} MB compressed 1m LiDAR (${meta.coveragePct}% bare-earth LiDAR, ${minElev.toFixed(2)} m to ${maxElev.toFixed(2)} m ODN):`);
    for (const [k, v] of Object.entries(meta.landmarks)) {
        console.log(`  - ${k} (${(v as { bng: string }).bng}): ${(v as { elevM: number }).elevM} m ODN (1m LiDAR)`);
    }
}

main().catch((err) => {
    console.error('[LiDAR fetch error]', err);
    process.exit(1);
});
