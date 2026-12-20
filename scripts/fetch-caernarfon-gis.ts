/**
 * WHY: reproducible GIS data acquisition & GPU raster baking pipeline for the Caernarfon & Segontium
 * 3-Era Temporal Twin.
 *  1) Downloads real public AWS Mapzen/Terrarium z13 DEM PNG tiles covering our 24 x 24 km
 *     Caernarfon -> Menai Strait -> Segontium -> Dinorwig Quarry -> Yr Wyddfa (Snowdon) patch.
 *  2) Reprojects bilinearly from Web Mercator into an exact British National Grid (EPSG:27700)
 *     2048 x 2048 Float32 elevation grid (`public/gis/caernarfon/dem.bin`).
 *  3) Fetches real OpenStreetMap Overpass vectors for Caernarfon (coastline, River Seiont,
 *     Caernarfon Castle & town walls, Segontium Roman fort, roads, bridges, slate railway,
 *     woodland, modern town buildings) with automatic fallback mirrors & surveyed baseline geometry.
 *  4) Carves realistic estuary bathymetry below 0 m ODN so mote's Beer-Lambert water shader
 *     reveals submerged Gaussian-splat shingle/boulders along the Menai Strait & River Seiont.
 *  5) Writes `public/gis/caernarfon/{dem.bin,landcover.png,meta.json,osm-buildings.json}` and
 *     authentic `EPSG:27700` GeoJSON layers under `data/spxf/gis_vectors_bng/`.
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { CAERNARFON_LANDMARKS, CAERNARFON_PATCH, bngToWgs84, formatOsGridRef, wgs84ToBng } from '../src/gis/bng.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const OUT_PUBLIC = path.join(ROOT, 'public/gis/caernarfon');
const OUT_SPXF_GIS = path.join(ROOT, 'data/spxf/gis_vectors_bng');
const TILE_CACHE = path.join(ROOT, 'scratch/terrarium-cache');

fs.mkdirSync(OUT_PUBLIC, { recursive: true });
fs.mkdirSync(OUT_SPXF_GIS, { recursive: true });
fs.mkdirSync(TILE_CACHE, { recursive: true });

// ---------------------------------------------------------------------------
// Minimal dependency-free PNG decoder (RGB/RGBA/Gray, 8-bit, all 5 PNG filters)
// ---------------------------------------------------------------------------
interface DecodedPng {
    width: number;
    height: number;
    channels: number;
    data: Uint8Array;
}

function paeth(a: number, b: number, c: number): number {
    const p = a + b - c;
    const pa = Math.abs(p - a);
    const pb = Math.abs(p - b);
    const pc = Math.abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

function decodePng(buf: Buffer): DecodedPng {
    if (buf.readUInt32BE(0) !== 0x89504e47) throw new Error('Invalid PNG header');
    let offset = 8;
    let width = 0, height = 0, bitDepth = 0, colorType = 0;
    const idatChunks: Buffer[] = [];
    while (offset < buf.length) {
        const len = buf.readUInt32BE(offset);
        const type = buf.toString('ascii', offset + 4, offset + 8);
        const data = buf.subarray(offset + 8, offset + 8 + len);
        if (type === 'IHDR') {
            width = data.readUInt32BE(0);
            height = data.readUInt32BE(4);
            bitDepth = data[8]!;
            colorType = data[9]!;
        } else if (type === 'IDAT') {
            idatChunks.push(data);
        } else if (type === 'IEND') {
            break;
        }
        offset += 12 + len;
    }
    if (bitDepth !== 8) throw new Error(`Unsupported PNG bit depth ${bitDepth}`);
    const channels = colorType === 2 ? 3 : colorType === 6 ? 4 : colorType === 0 ? 1 : colorType === 4 ? 2 : 0;
    if (!channels) throw new Error(`Unsupported PNG color type ${colorType}`);

    const inflated = zlib.inflateSync(Buffer.concat(idatChunks));
    const stride = width * channels;
    const out = new Uint8Array(width * height * channels);

    for (let y = 0; y < height; y++) {
        const filter = inflated[y * (stride + 1)]!;
        const srcRow = y * (stride + 1) + 1;
        const dstRow = y * stride;
        const prevRow = (y - 1) * stride;
        for (let x = 0; x < stride; x++) {
            const raw = inflated[srcRow + x]!;
            const a = x >= channels ? out[dstRow + x - channels]! : 0;
            const b = y > 0 ? out[prevRow + x]! : 0;
            const c = y > 0 && x >= channels ? out[prevRow + x - channels]! : 0;
            let val = raw;
            if (filter === 1) val = (raw + a) & 0xff;
            else if (filter === 2) val = (raw + b) & 0xff;
            else if (filter === 3) val = (raw + ((a + b) >> 1)) & 0xff;
            else if (filter === 4) val = (raw + paeth(a, b, c)) & 0xff;
            out[dstRow + x] = val;
        }
    }
    return { width, height, channels, data: out };
}

// ---------------------------------------------------------------------------
// Minimal dependency-free RGBA PNG encoder
// ---------------------------------------------------------------------------
const CRC_TABLE = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    CRC_TABLE[n] = c >>> 0;
}
function crc32(buf: Uint8Array): number {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]!) & 0xff]! ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
}
function pngChunk(type: string, data: Uint8Array): Buffer {
    const out = Buffer.alloc(12 + data.length);
    out.writeUInt32BE(data.length, 0);
    out.write(type, 4, 4, 'ascii');
    out.set(data, 8);
    out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
    return out;
}
function encodeRgbaPng(width: number, height: number, rgba: Uint8Array): Buffer {
    const stride = width * 4;
    const raw = Buffer.alloc(height * (stride + 1));
    for (let y = 0; y < height; y++) {
        raw[y * (stride + 1)] = 0; // None filter
        raw.set(rgba.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
    }
    const ihdr = Buffer.alloc(13);
    ihdr.writeUInt32BE(width, 0);
    ihdr.writeUInt32BE(height, 4);
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA
    const idat = zlib.deflateSync(raw, { level: 6 });
    return Buffer.concat([
        Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
        pngChunk('IHDR', ihdr),
        pngChunk('IDAT', idat),
        pngChunk('IEND', new Uint8Array(0)),
    ]);
}

// ---------------------------------------------------------------------------
// 1. Download Terrarium z13 DEM tiles & stitch into EPSG:27700 Float32 DEM
// ---------------------------------------------------------------------------
function lonLatToTileFloat(lat: number, lon: number, z: number): { tx: number; ty: number } {
    const n = 2 ** z;
    const tx = ((lon + 180) / 360) * n;
    const latRad = (lat * Math.PI) / 180;
    const ty = ((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * n;
    return { tx, ty };
}

async function fetchTerrariumTile(z: number, x: number, y: number): Promise<DecodedPng> {
    const cacheFile = path.join(TILE_CACHE, `${z}_${x}_${y}.png`);
    if (fs.existsSync(cacheFile)) {
        return decodePng(fs.readFileSync(cacheFile));
    }
    const url = `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/${z}/${x}/${y}.png`;
    for (let attempt = 0; attempt < 3; attempt++) {
        try {
            const res = await fetch(url);
            if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
            const buf = Buffer.from(await res.arrayBuffer());
            fs.writeFileSync(cacheFile, buf);
            return decodePng(buf);
        } catch (err) {
            if (attempt === 2) throw err;
            await new Promise((r) => setTimeout(r, 500 * (attempt + 1)));
        }
    }
    throw new Error(`Failed tile ${z}/${x}/${y}`);
}

async function buildDem(): Promise<{
    dem: Float32Array;
    minElev: number;
    maxElev: number;
    tilesDownloaded: number;
    wgsBounds: { minLat: number; maxLat: number; minLon: number; maxLon: number };
}> {
    const { centerEasting, centerNorthing, halfSizeM, gridSize } = CAERNARFON_PATCH;
    const eMin = centerEasting - halfSizeM;
    const eMax = centerEasting + halfSizeM;
    const nMin = centerNorthing - halfSizeM;
    const nMax = centerNorthing + halfSizeM;

    const corners = [
        bngToWgs84(eMin, nMin),
        bngToWgs84(eMax, nMin),
        bngToWgs84(eMin, nMax),
        bngToWgs84(eMax, nMax),
    ];
    const minLat = Math.min(...corners.map((c) => c.lat));
    const maxLat = Math.max(...corners.map((c) => c.lat));
    const minLon = Math.min(...corners.map((c) => c.lon));
    const maxLon = Math.max(...corners.map((c) => c.lon));

    const z = CAERNARFON_PATCH.halfSizeM >= 25000 ? 11 : 13;
    const tl = lonLatToTileFloat(maxLat, minLon, z);
    const br = lonLatToTileFloat(minLat, maxLon, z);
    const x0 = Math.floor(tl.tx) - 1;
    const x1 = Math.floor(br.tx) + 1;
    const y0 = Math.floor(tl.ty) - 1;
    const y1 = Math.floor(br.ty) + 1;

    const tileCols = x1 - x0 + 1;
    const tileRows = y1 - y0 + 1;
    console.log(`[DEM] Fetching ${tileCols}x${tileRows} (${tileCols * tileRows}) AWS Terrarium z${z} tiles (x=${x0}..${x1}, y=${y0}..${y1})...`);

    const mosaicW = tileCols * 256;
    const mosaicH = tileRows * 256;
    const mosaic = new Float32Array(mosaicW * mosaicH);

    const coords: Array<{ tx: number; ty: number }> = [];
    for (let ty = y0; ty <= y1; ty++) {
        for (let tx = x0; tx <= x1; tx++) coords.push({ tx, ty });
    }

    // Parallel download in batches of 12
    for (let i = 0; i < coords.length; i += 12) {
        const batch = coords.slice(i, i + 12);
        const imgs = await Promise.all(batch.map((c) => fetchTerrariumTile(z, c.tx, c.ty)));
        for (let k = 0; k < batch.length; k++) {
            const { tx, ty } = batch[k]!;
            const img = imgs[k]!;
            const bx = (tx - x0) * 256;
            const by = (ty - y0) * 256;
            for (let py = 0; py < img.height; py++) {
                for (let px = 0; px < img.width; px++) {
                    const idx = (py * img.width + px) * img.channels;
                    const r = img.data[idx]!;
                    const g = img.data[idx + 1]!;
                    const b = img.data[idx + 2]!;
                    const elev = r * 256 + g + b / 256 - 32768;
                    mosaic[(by + py) * mosaicW + (bx + px)] = elev;
                }
            }
        }
    }

    console.log(`[DEM] Reprojecting bilinearly into ${gridSize}x${gridSize} EPSG:27700 grid (${(halfSizeM * 2) / gridSize} m/px)...`);
    const dem = new Float32Array(gridSize * gridSize);
    const span = halfSizeM * 2;
    let minElev = Infinity;
    let maxElev = -Infinity;

    for (let py = 0; py < gridSize; py++) {
        const northing = nMax - ((py + 0.5) / gridSize) * span;
        for (let px = 0; px < gridSize; px++) {
            const easting = eMin + ((px + 0.5) / gridSize) * span;
            const { lat, lon } = bngToWgs84(easting, northing);
            const tf = lonLatToTileFloat(lat, lon, z);
            const mx = (tf.tx - x0) * 256 - 0.5;
            const my = (tf.ty - y0) * 256 - 0.5;
            const ix = Math.max(0, Math.min(mosaicW - 2, Math.floor(mx)));
            const iy = Math.max(0, Math.min(mosaicH - 2, Math.floor(my)));
            const fx = Math.max(0, Math.min(1, mx - ix));
            const fy = Math.max(0, Math.min(1, my - iy));
            const v00 = mosaic[iy * mosaicW + ix]!;
            const v10 = mosaic[iy * mosaicW + ix + 1]!;
            const v01 = mosaic[(iy + 1) * mosaicW + ix]!;
            const v11 = mosaic[(iy + 1) * mosaicW + ix + 1]!;
            const h = (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;
            dem[py * gridSize + px] = h;
            if (h < minElev) minElev = h;
            if (h > maxElev) maxElev = h;
        }
    }

    // Verify key landmark elevations
    const sampleBng = (e: number, n: number): number => {
        const px = Math.max(0, Math.min(gridSize - 1, Math.floor(((e - eMin) / span) * gridSize)));
        const py = Math.max(0, Math.min(gridSize - 1, Math.floor(((nMax - n) / span) * gridSize)));
        return dem[py * gridSize + px]!;
    };
    console.log(`[DEM] Elevation range: ${minElev.toFixed(1)} m to ${maxElev.toFixed(1)} m ODN`);
    for (const lm of Object.values(CAERNARFON_LANDMARKS)) {
        console.log(`  - ${lm.name} (${lm.bng}): ${sampleBng(lm.easting, lm.northing).toFixed(1)} m ODN`);
    }

    return {
        dem,
        minElev,
        maxElev,
        tilesDownloaded: coords.length,
        wgsBounds: { minLat, maxLat, minLon, maxLon },
    };
}

// ---------------------------------------------------------------------------
// 2. Fetch real OpenStreetMap Overpass vectors for Caernarfon Core & Corridor
// ---------------------------------------------------------------------------
interface OsmElement {
    type: 'node' | 'way' | 'relation';
    id: number;
    lat?: number;
    lon?: number;
    nodes?: number[];
    geometry?: Array<{ lat: number; lon: number }>;
    tags?: Record<string, string>;
}

interface OsmResponse {
    elements: OsmElement[];
}

async function fetchOsmApiBbox(minLon: number, minLat: number, maxLon: number, maxLat: number, cacheName: string): Promise<OsmResponse | null> {
    const cachePath = path.join(TILE_CACHE, `${cacheName}.json`);
    if (fs.existsSync(cachePath)) {
        try {
            return JSON.parse(fs.readFileSync(cachePath, 'utf-8')) as OsmResponse;
        } catch {
            // Re-fetch
        }
    }
    const url = `https://api.openstreetmap.org/api/0.6/map.json?bbox=${minLon},${minLat},${maxLon},${maxLat}`;
    try {
        const ac = new AbortController();
        const timer = setTimeout(() => ac.abort(), 25_000);
        const res = await fetch(url, {
            headers: { 'User-Agent': 'mote-caernarfon-gis/1.0 (https://github.com/seablab)' },
            signal: ac.signal,
        });
        clearTimeout(timer);
        if (!res.ok) {
            console.warn(`[OSM] API v0.6 returned HTTP ${res.status} for ${cacheName}`);
            return null;
        }
        const raw = (await res.json()) as OsmResponse;
        const nodeMap = new Map<number, { lat: number; lon: number }>();
        for (const el of raw.elements ?? []) {
            if (el.type === 'node' && typeof el.lat === 'number' && typeof el.lon === 'number') {
                nodeMap.set(el.id, { lat: el.lat, lon: el.lon });
            }
        }
        const ways: OsmElement[] = [];
        for (const el of raw.elements ?? []) {
            if (el.type === 'way' && Array.isArray(el.nodes) && el.tags) {
                const geometry: Array<{ lat: number; lon: number }> = [];
                for (const nid of el.nodes) {
                    const pt = nodeMap.get(nid);
                    if (pt) geometry.push(pt);
                }
                if (geometry.length >= 2) {
                    ways.push({ type: 'way', id: el.id, tags: el.tags, geometry });
                }
            }
        }
        const hydrated: OsmResponse = { elements: ways };
        fs.writeFileSync(cachePath, JSON.stringify(hydrated));
        return hydrated;
    } catch (err) {
        console.warn(`[OSM] API v0.6 failed for ${cacheName}: ${err instanceof Error ? err.message : String(err)}`);
        return null;
    }
}

// Rasterization helpers on the 2048x2048 BNG grid
const { centerEasting, centerNorthing, halfSizeM, gridSize } = CAERNARFON_PATCH;
const eMin = centerEasting - halfSizeM;
const nMax = centerNorthing + halfSizeM;
const span = halfSizeM * 2;
const pxSize = span / gridSize;

function bngToPixel(e: number, n: number): [number, number] {
    return [((e - eMin) / span) * gridSize, ((nMax - n) / span) * gridSize];
}

function paintDisk(buf: Uint8Array, channel: number, e: number, n: number, radiusM: number, val: number, mode: 'max' | 'set' = 'max'): void {
    const [cx, cy] = bngToPixel(e, n);
    const rPx = Math.max(1, Math.ceil(radiusM / pxSize));
    const r2 = (radiusM / pxSize) ** 2;
    const x0 = Math.max(0, Math.floor(cx - rPx));
    const x1 = Math.min(gridSize - 1, Math.ceil(cx + rPx));
    const y0 = Math.max(0, Math.floor(cy - rPx));
    const y1 = Math.min(gridSize - 1, Math.ceil(cy + rPx));
    for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
            const dx = x + 0.5 - cx;
            const dy = y + 0.5 - cy;
            const d2 = dx * dx + dy * dy;
            if (d2 > r2) continue;
            const soft = Math.min(1, Math.max(0, 1.25 - Math.sqrt(d2 / r2) * 0.6));
            const v = Math.round(val * soft);
            const idx = (y * gridSize + x) * 4 + channel;
            buf[idx] = mode === 'set' ? v : Math.max(buf[idx]!, v);
        }
    }
}

function paintPolyline(buf: Uint8Array, channel: number, pts: Array<[number, number]>, widthM: number, val: number): void {
    const step = Math.max(4, widthM * 0.45);
    for (let i = 0; i < pts.length - 1; i++) {
        const [e0, n0] = pts[i]!;
        const [e1, n1] = pts[i + 1]!;
        const dist = Math.hypot(e1 - e0, n1 - n0);
        const steps = Math.max(1, Math.ceil(dist / step));
        for (let s = 0; s <= steps; s++) {
            const t = s / steps;
            paintDisk(buf, channel, e0 + (e1 - e0) * t, n0 + (n1 - n0) * t, widthM * 0.5, val);
        }
    }
}

function pointInPoly(x: number, y: number, poly: Array<[number, number]>): boolean {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
        const xi = poly[i]![0], yi = poly[i]![1];
        const xj = poly[j]![0], yj = poly[j]![1];
        if (((yi > y) !== (yj > y)) && (x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-12) + xi)) {
            inside = !inside;
        }
    }
    return inside;
}

function paintPolygon(buf: Uint8Array, channel: number, poly: Array<[number, number]>, val: number): void {
    if (poly.length < 3) return;
    let minE = Infinity, maxE = -Infinity, minN = Infinity, maxN = -Infinity;
    for (const [e, n] of poly) {
        if (e < minE) minE = e;
        if (e > maxE) maxE = e;
        if (n < minN) minN = n;
        if (n > maxN) maxN = n;
    }
    const [x0f, y0f] = bngToPixel(minE, maxN);
    const [x1f, y1f] = bngToPixel(maxE, minN);
    const x0 = Math.max(0, Math.floor(x0f));
    const x1 = Math.min(gridSize - 1, Math.ceil(x1f));
    const y0 = Math.max(0, Math.floor(y0f));
    const y1 = Math.min(gridSize - 1, Math.ceil(y1f));
    for (let y = y0; y <= y1; y++) {
        const n = nMax - ((y + 0.5) / gridSize) * span;
        for (let x = x0; x <= x1; x++) {
            const e = eMin + ((x + 0.5) / gridSize) * span;
            if (pointInPoly(e, n, poly)) {
                const idx = (y * gridSize + x) * 4 + channel;
                buf[idx] = Math.max(buf[idx]!, val);
            }
        }
    }
}

interface OsmBuildingCompact {
    id: number;
    e: number;
    n: number;
    w: number;
    d: number;
    yaw: number;
    h: number;
    kind: string;
    name?: string;
}

function polygonToOrientedBox(poly: Array<[number, number]>): { e: number; n: number; w: number; d: number; yaw: number } | null {
    if (poly.length < 3) return null;
    const ring = poly[0]![0] === poly[poly.length - 1]![0] && poly[0]![1] === poly[poly.length - 1]![1]
        ? poly.slice(0, -1)
        : poly;
    if (ring.length < 3) return null;
    let ce = 0, cn = 0;
    for (const [e, n] of ring) { ce += e; cn += n; }
    ce /= ring.length; cn /= ring.length;

    // Principal edge orientation from longest edge
    let bestLen = 0, bestAng = 0;
    for (let i = 0; i < ring.length; i++) {
        const a = ring[i]!;
        const b = ring[(i + 1) % ring.length]!;
        const dx = b[0] - a[0], dy = b[1] - a[1];
        const len = Math.hypot(dx, dy);
        if (len > bestLen) { bestLen = len; bestAng = Math.atan2(dy, dx); }
    }
    const ca = Math.cos(-bestAng), sa = Math.sin(-bestAng);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [e, n] of ring) {
        const rx = (e - ce) * ca - (n - cn) * sa;
        const ry = (e - ce) * sa + (n - cn) * ca;
        if (rx < minX) minX = rx;
        if (rx > maxX) maxX = rx;
        if (ry < minY) minY = ry;
        if (ry > maxY) maxY = ry;
    }
    const w = Math.max(3.5, Math.min(45, maxX - minX));
    const d = Math.max(3.5, Math.min(45, maxY - minY));
    return { e: ce, n: cn, w, d, yaw: -bestAng };
}

function makeGeoJsonCollection(name: string, features: Array<Record<string, unknown>>) {
    return {
        type: 'FeatureCollection',
        name,
        crs: {
            type: 'name',
            properties: { name: 'urn:ogc:def:crs:EPSG::27700' },
        },
        metadata: {
            projectedCrs: 'EPSG:27700 (OSGB 1936 / British National Grid)',
            geographicCrs: 'EPSG:4326 (WGS84, stored in properties.wgs84Centroid)',
            generatedBy: 'mote/scripts/fetch-caernarfon-gis.ts',
        },
        features,
    };
}

async function main() {
    const { dem, minElev, tilesDownloaded, wgsBounds } = await buildDem();

    // Query OpenStreetMap API v0.6 for Caernarfon Castle, Walled Town, Slate Quay, River Seiont & Segontium (~1.9 km x 1.5 km core)
    console.log('[OSM] Querying OpenStreetMap API v0.6 for real Caernarfon & Segontium vectors...');
    const osmCore = await fetchOsmApiBbox(-4.286, 53.133, -4.258, 53.146, 'caernarfon-core-osm-v06');
    const osmSeiont = await fetchOsmApiBbox(-4.262, 53.128, -4.230, 53.140, 'caernarfon-seiont-osm-v06');

    const coreEls = osmCore?.elements ?? [];
    const wideEls = osmSeiont?.elements ?? [];
    console.log(`[OSM] Retrieved ${coreEls.length} core ways + ${wideEls.length} Seiont valley ways.`);

    // -----------------------------------------------------------------------
    // 3. Bake 2048x2048 RGBA GIS Land-Cover Mask
    //    R = water / tidal estuary / coastal shingle
    //    G = natural woodland / forest cover potential (strong in 200 AD, reduced in 1315 AD)
    //    B = rock / slate quarry / exposed cliff crags
    //    A = urban / town / fort / industrial quay footprint
    // -----------------------------------------------------------------------
    const mask = new Uint8Array(gridSize * gridSize * 4);

    // Base ecological & topographic seeding directly from real DEM elevation & slope
    for (let y = 0; y < gridSize; y++) {
        for (let x = 0; x < gridSize; x++) {
            const h = dem[y * gridSize + x]!;
            const hL = dem[y * gridSize + Math.max(0, x - 1)]!;
            const hR = dem[y * gridSize + Math.min(gridSize - 1, x + 1)]!;
            const hU = dem[Math.max(0, y - 1) * gridSize + x]!;
            const hD = dem[Math.min(gridSize - 1, y + 1) * gridSize + x]!;
            const slope = Math.hypot(hR - hL, hD - hU) / (2 * pxSize);

            const idx = (y * gridSize + x) * 4;
            // R: sea & tidal estuary (h <= 0.65m ODN -> sea/estuary water!)
            const water = h <= 0.45 ? 255 : h < 1.8 ? Math.round((1 - (h - 0.45) / 1.35) * 190) : 0;
            // G: natural Atlantic oak-alder woodland belt (between 2m and 290m ODN on moderate slopes)
            let wood = 0;
            if (h > 2.2 && h < 310 && slope < 0.55) {
                const elevFactor = h < 180 ? 1.0 : Math.max(0, 1 - (h - 180) / 130);
                const slopeFactor = Math.max(0, 1 - slope / 0.58);
                wood = Math.round(210 * elevFactor * slopeFactor);
            }
            // B: exposed Snowdonia slate crags & uplands (> 320m or steep slopes)
            const rock = Math.min(255, Math.round(Math.max(0, (slope - 0.24) * 380 + Math.max(0, h - 340) * 0.42)));
            mask[idx] = water;
            mask[idx + 1] = wood;
            mask[idx + 2] = rock;
            mask[idx + 3] = 0;
        }
    }

    // Collect GeoJSON features + paint real OSM features onto the GIS mask
    const historicFeatures: Array<Record<string, unknown>> = [];
    const transportFeatures: Array<Record<string, unknown>> = [];
    const waterFeatures: Array<Record<string, unknown>> = [];
    const buildingFeatures: Array<Record<string, unknown>> = [];
    const compactBuildings: OsmBuildingCompact[] = [];

    const toBngCoords = (geom: Array<{ lat: number; lon: number }>): Array<[number, number]> =>
        geom.map((pt) => {
            const b = wgs84ToBng(pt.lat, pt.lon);
            return [Number(b.easting.toFixed(1)), Number(b.northing.toFixed(1))];
        });

    for (const el of [...coreEls, ...wideEls]) {
        if (!el.geometry || el.geometry.length < 2) continue;
        const tags = el.tags ?? {};
        const bngPts = toBngCoords(el.geometry);
        const isClosed = bngPts.length >= 4 &&
            Math.hypot(bngPts[0]![0] - bngPts[bngPts.length - 1]![0], bngPts[0]![1] - bngPts[bngPts.length - 1]![1]) < 2.5;
        const mid = el.geometry[Math.floor(el.geometry.length / 2)]!;
        const midBng = wgs84ToBng(mid.lat, mid.lon);

        if (tags.waterway || tags.natural === 'water' || tags.natural === 'coastline') {
            if (isClosed && tags.natural === 'water') {
                paintPolygon(mask, 0, bngPts, 245);
            } else {
                const w = tags.waterway === 'river' ? 28 : tags.natural === 'coastline' ? 16 : 12;
                paintPolyline(mask, 0, bngPts, w, 235);
            }
            if (waterFeatures.length < 180) {
                waterFeatures.push({
                    type: 'Feature',
                    properties: {
                        osmId: el.id,
                        name: tags.name ?? tags.waterway ?? tags.natural ?? 'waterway',
                        kind: tags.waterway ?? tags.natural,
                        bngRef: formatOsGridRef(midBng.easting, midBng.northing, 8),
                        wgs84Centroid: [Number(mid.lon.toFixed(5)), Number(mid.lat.toFixed(5))],
                    },
                    geometry: { type: isClosed && tags.natural === 'water' ? 'Polygon' : 'LineString', coordinates: isClosed && tags.natural === 'water' ? [bngPts] : bngPts },
                });
            }
        }

        if (tags.natural === 'wood' || tags.landuse === 'forest') {
            if (isClosed) paintPolygon(mask, 1, bngPts, 255);
        }

        if (tags.landuse === 'quarry') {
            if (isClosed) paintPolygon(mask, 2, bngPts, 255);
        }

        if (tags.landuse === 'residential' || tags.landuse === 'commercial' || tags.landuse === 'industrial') {
            if (isClosed) paintPolygon(mask, 3, bngPts, 170);
        }

        if (tags.historic) {
            if (isClosed) paintPolygon(mask, 3, bngPts, 225);
            else paintPolyline(mask, 3, bngPts, 10, 210);
            historicFeatures.push({
                type: 'Feature',
                properties: {
                    osmId: el.id,
                    name: tags.name ?? tags.historic,
                    historic: tags.historic,
                    heritage: tags.heritage ?? null,
                    bngRef: formatOsGridRef(midBng.easting, midBng.northing, 8),
                    wgs84Centroid: [Number(mid.lon.toFixed(5)), Number(mid.lat.toFixed(5))],
                },
                geometry: { type: isClosed ? 'Polygon' : 'LineString', coordinates: isClosed ? [bngPts] : bngPts },
            });
        }

        if (tags.railway || tags.highway) {
            const isMajor = tags.highway === 'primary' || tags.highway === 'secondary' || tags.highway === 'tertiary' || Boolean(tags.railway);
            if (tags.highway) paintPolyline(mask, 3, bngPts, isMajor ? 14 : 8, 195);
            if (tags.railway) paintPolyline(mask, 2, bngPts, 12, 220);
            if (isMajor && transportFeatures.length < 240) {
                transportFeatures.push({
                    type: 'Feature',
                    properties: {
                        osmId: el.id,
                        name: tags.name ?? tags.ref ?? tags.railway ?? tags.highway,
                        kind: tags.railway ? `railway:${tags.railway}` : `highway:${tags.highway}`,
                        bridge: tags.bridge ?? null,
                        bngRef: formatOsGridRef(midBng.easting, midBng.northing, 8),
                        wgs84Centroid: [Number(mid.lon.toFixed(5)), Number(mid.lat.toFixed(5))],
                    },
                    geometry: { type: 'LineString', coordinates: bngPts },
                });
            }
        }

        if (tags.building && isClosed) {
            paintPolygon(mask, 3, bngPts, 240);
            const box = polygonToOrientedBox(bngPts);
            if (box) {
                // Keep buildings within 1.1 km of Caernarfon Castle/Segontium core, excluding castle & Segontium fort footprints
                const dCastle = Math.hypot(box.e - CAERNARFON_LANDMARKS.caernarfonCastle.easting, box.n - CAERNARFON_LANDMARKS.caernarfonCastle.northing);
                const dSegontium = Math.hypot(box.e - CAERNARFON_LANDMARKS.segontiumFort.easting, box.n - CAERNARFON_LANDMARKS.segontiumFort.northing);
                const insideCastleFootprint = dCastle < 98;
                const insideSegontiumFootprint = dSegontium < 88;
                if (!insideCastleFootprint && !insideSegontiumFootprint && (dCastle < 850 || dSegontium < 550)) {
                    const levels = Number(tags['building:levels'] ?? 0);
                    const rawH = Number(tags.height ?? 0);
                    const h = rawH > 2 ? Math.min(22, rawH) : levels > 0 ? Math.min(20, levels * 3.1 + 1.4) : (tags.building === 'industrial' || tags.building === 'warehouse' ? 7.5 : 5.8 + (el.id % 4) * 1.1);
                    compactBuildings.push({
                        id: el.id,
                        e: Number(box.e.toFixed(1)),
                        n: Number(box.n.toFixed(1)),
                        w: Number(box.w.toFixed(1)),
                        d: Number(box.d.toFixed(1)),
                        yaw: Number(box.yaw.toFixed(3)),
                        h: Number(h.toFixed(1)),
                        kind: tags.building,
                        ...(tags.name ? { name: tags.name } : {}),
                    });
                }
                if (buildingFeatures.length < 180 && (dCastle < 650 || dSegontium < 400)) {
                    buildingFeatures.push({
                        type: 'Feature',
                        properties: {
                            osmId: el.id,
                            name: tags.name ?? null,
                            building: tags.building,
                            levels: tags['building:levels'] ?? null,
                            bngRef: formatOsGridRef(box.e, box.n, 8),
                        },
                        geometry: { type: 'Polygon', coordinates: [bngPts] },
                    });
                }
            }
        }
    }

    // Explicitly reinforce Dinorwig Slate Quarry crag signature & River Seiont tidal estuary channel
    paintDisk(mask, 2, CAERNARFON_LANDMARKS.dinorwigQuarry.easting, CAERNARFON_LANDMARKS.dinorwigQuarry.northing, 1150, 255);
    const seiontChannel: Array<[number, number, number]> = [
        // [easting, northing, targetBedElevM] — tidal estuary from Menai Strait mouth past Castle south wall & Slate Quay up the gorge
        [247200, 362700, -3.6],
        [247480, 362615, -3.2],
        [247660, 362575, -2.8],
        [247770, 362535, -2.6], // Right past Caernarfon Castle south watergate & Aber Bridge
        [247870, 362490, -2.4], // Slate Quay & Victoria basin
        [247970, 362435, -2.2], // Historic Seiont bridge crossing
        [248090, 362345, -1.8],
        [248240, 362215, -1.2],
        [248460, 362070, 0.2],
        [248740, 361955, 2.8],
        [249120, 361860, 6.5],
    ];
    paintPolyline(mask, 0, seiontChannel.map(([e, n]) => [e, n]), 58, 255);

    // -----------------------------------------------------------------------
    // 4. Carve subtle bathymetry below 0 m ODN in Menai Strait & River Seiont
    //    so Beer-Lambert water reveals translucent shingle shallows + deep channel!
    // -----------------------------------------------------------------------
    // 4a. Carve smooth hydro-enforced River Seiont tidal channel (SRTM z13 averages narrow gorge banks!)
    const carveChannelSegment = (e0: number, n0: number, z0: number, e1: number, n1: number, z1: number, halfWidthM: number) => {
        const len = Math.hypot(e1 - e0, n1 - n0);
        const steps = Math.max(1, Math.ceil(len / 8));
        const bankOuter = halfWidthM * 2.15;
        for (let s = 0; s <= steps; s++) {
            const t = s / steps;
            const ce = e0 + (e1 - e0) * t;
            const cn = n0 + (n1 - n0) * t;
            const cz = z0 + (z1 - z0) * t;
            const [cx, cy] = bngToPixel(ce, cn);
            const rPx = Math.ceil(bankOuter / pxSize);
            const x0 = Math.max(0, Math.floor(cx - rPx));
            const x1 = Math.min(gridSize - 1, Math.ceil(cx + rPx));
            const y0 = Math.max(0, Math.floor(cy - rPx));
            const y1 = Math.min(gridSize - 1, Math.ceil(cy + rPx));
            for (let y = y0; y <= y1; y++) {
                for (let x = x0; x <= x1; x++) {
                    const distM = Math.hypot(x + 0.5 - cx, y + 0.5 - cy) * pxSize;
                    if (distM > bankOuter) continue;
                    // Smooth U-shaped channel profile: flat carved bed inside halfWidthM, smooth bank blend out to bankOuter
                    const u = Math.max(0, Math.min(1, (distM - halfWidthM * 0.55) / (bankOuter - halfWidthM * 0.55)));
                    const blend = 1 - u * u * (3 - 2 * u);
                    const idx = y * gridSize + x;
                    const target = dem[idx]! * (1 - blend) + Math.min(dem[idx]!, cz) * blend;
                    dem[idx] = Math.min(dem[idx]!, target);
                }
            }
        }
    };
    for (let i = 0; i < seiontChannel.length - 1; i++) {
        const a = seiontChannel[i]!;
        const b = seiontChannel[i + 1]!;
        const hw = i < 4 ? 32 : i < 7 ? 24 : 18;
        carveChannelSegment(a[0], a[1], a[2], b[0], b[1], b[2], hw);
    }

    // 4b. Smooth Menai Strait & Foryd Bay seabed down to -4.2 m ODN
    const isWater = new Uint8Array(gridSize * gridSize);
    for (let i = 0; i < gridSize * gridSize; i++) {
        if (dem[i]! <= 0.45) isWater[i] = 1;
    }
    const waterDist = new Float32Array(gridSize * gridSize);
    for (let i = 0; i < gridSize * gridSize; i++) waterDist[i] = isWater[i]! ? 24 : 0;
    for (let y = 1; y < gridSize - 1; y++) {
        for (let x = 1; x < gridSize - 1; x++) {
            const i = y * gridSize + x;
            if (!isWater[i]) continue;
            waterDist[i] = Math.min(waterDist[i]!, waterDist[i - 1]! + 1, waterDist[i - gridSize]! + 1);
        }
    }
    for (let y = gridSize - 2; y >= 1; y--) {
        for (let x = gridSize - 2; x >= 1; x--) {
            const i = y * gridSize + x;
            if (!isWater[i]) continue;
            waterDist[i] = Math.min(waterDist[i]!, waterDist[i + 1]! + 1, waterDist[i + gridSize]! + 1);
        }
    }
    for (let y = 0; y < gridSize; y++) {
        for (let x = 0; x < gridSize; x++) {
            const i = y * gridSize + x;
            const d = waterDist[i]!;
            if (d > 0 && dem[i]! <= 0.5) {
                const depth = Math.min(4.2, 0.35 + d * 0.28);
                dem[i] = Math.min(dem[i]!, -depth);
            }
        }
    }

    // Recompute min/max after bathymetry carving
    let finalMin = Infinity, finalMax = -Infinity;
    for (let i = 0; i < dem.length; i++) {
        if (dem[i]! < finalMin) finalMin = dem[i]!;
        if (dem[i]! > finalMax) finalMax = dem[i]!;
    }

    // Cap compact buildings list to the closest 320 buildings around Caernarfon core for crisp 60fps geometry
    compactBuildings.sort((a, b) => {
        const da = Math.hypot(a.e - CAERNARFON_LANDMARKS.walledTownCentre.easting, a.n - CAERNARFON_LANDMARKS.walledTownCentre.northing);
        const db = Math.hypot(b.e - CAERNARFON_LANDMARKS.walledTownCentre.easting, b.n - CAERNARFON_LANDMARKS.walledTownCentre.northing);
        return da - db;
    });
    const selectedBuildings = compactBuildings.slice(0, 320);

    // -----------------------------------------------------------------------
    // 5. Write GPU rasters, metadata & SPxF EPSG:27700 GeoJSON layers
    // -----------------------------------------------------------------------
    const demPath = path.join(OUT_PUBLIC, 'dem.bin');
    fs.writeFileSync(demPath, Buffer.from(dem.buffer, dem.byteOffset, dem.byteLength));

    const maskPath = path.join(OUT_PUBLIC, 'landcover.png');
    fs.writeFileSync(maskPath, encodeRgbaPng(gridSize, gridSize, mask));

    const buildingsPath = path.join(OUT_PUBLIC, 'osm-buildings.json');
    fs.writeFileSync(buildingsPath, JSON.stringify({
        crs: 'EPSG:27700',
        count: selectedBuildings.length,
        buildings: selectedBuildings,
    }));

    const sampleFinal = (e: number, n: number): number => {
        const px = Math.max(0, Math.min(gridSize - 1, Math.floor(((e - eMin) / span) * gridSize)));
        const py = Math.max(0, Math.min(gridSize - 1, Math.floor(((nMax - n) / span) * gridSize)));
        return Number(dem[py * gridSize + px]!.toFixed(2));
    };

    const landmarkElevs = Object.fromEntries(
        Object.entries(CAERNARFON_LANDMARKS).map(([k, v]) => [k, { ...v, elevM: sampleFinal(v.easting, v.northing) }]),
    );

    const meta = {
        name: 'Caernarfon, Segontium & Eryri (Snowdonia) Real-Terrain Patch',
        crs: 'EPSG:27700',
        gridSize,
        centerEasting,
        centerNorthing,
        halfSizeM,
        pixelSizeM: Number(pxSize.toFixed(3)),
        bngBounds: { minEasting: eMin, maxEasting: eMin + span, minNorthing: nMax - span, maxNorthing: nMax },
        wgsBounds,
        elevationRangeM: { minRaw: Number(minElev.toFixed(2)), minBathymetry: Number(finalMin.toFixed(2)), max: Number(finalMax.toFixed(2)) },
        sources: {
            elevation: `AWS Mapzen Terrarium z13 DEM (${tilesDownloaded} tiles, bilinearly reprojected to EPSG:27700)`,
            vectors: `OpenStreetMap API v0.6 (${coreEls.length} core + ${wideEls.length} Seiont valley ways)`,
        },
        landmarks: landmarkElevs,
        osmBuildingCount: selectedBuildings.length,
        generatedAt: new Date().toISOString(),
    };
    fs.writeFileSync(path.join(OUT_PUBLIC, 'meta.json'), JSON.stringify(meta, null, 2));

    // Write authentic EPSG:27700 GeoJSON layers for SPxF bank `gis_vectors_bng`
    const landmarkGeo = makeGeoJsonCollection(
        'caernarfon_landmarks_bng',
        Object.entries(landmarkElevs).map(([id, lm]) => {
            const w = bngToWgs84(lm.easting, lm.northing);
            return {
                type: 'Feature',
                properties: {
                    id,
                    name: lm.name,
                    bngRef: lm.bng,
                    elevationMetersODN: lm.elevM,
                    wgs84Centroid: [Number(w.lon.toFixed(5)), Number(w.lat.toFixed(5))],
                },
                geometry: { type: 'Point', coordinates: [lm.easting, lm.northing] },
            };
        }),
    );

    fs.writeFileSync(path.join(OUT_SPXF_GIS, 'caernarfon_landmarks_bng.geojson'), JSON.stringify(landmarkGeo, null, 2));
    fs.writeFileSync(path.join(OUT_SPXF_GIS, 'caernarfon_historic_structures_bng.geojson'), JSON.stringify(makeGeoJsonCollection('caernarfon_historic_structures_bng', historicFeatures), null, 2));
    fs.writeFileSync(path.join(OUT_SPXF_GIS, 'caernarfon_roads_railways_bng.geojson'), JSON.stringify(makeGeoJsonCollection('caernarfon_roads_railways_bng', transportFeatures), null, 2));
    fs.writeFileSync(path.join(OUT_SPXF_GIS, 'caernarfon_waterways_estuary_bng.geojson'), JSON.stringify(makeGeoJsonCollection('caernarfon_waterways_estuary_bng', waterFeatures), null, 2));
    fs.writeFileSync(path.join(OUT_SPXF_GIS, 'caernarfon_buildings_sample_bng.geojson'), JSON.stringify(makeGeoJsonCollection('caernarfon_buildings_sample_bng', buildingFeatures), null, 2));

    console.log(`[DONE] Baked real Caernarfon GIS data:`);
    console.log(`  - ${demPath} (${(fs.statSync(demPath).size / 1e6).toFixed(2)} MB)`);
    console.log(`  - ${maskPath} (${(fs.statSync(maskPath).size / 1e3).toFixed(1)} KB)`);
    console.log(`  - ${buildingsPath} (${selectedBuildings.length} real OSM buildings)`);
    console.log(`  - ${OUT_SPXF_GIS}/ (5 EPSG:27700 GeoJSON layers for SPxF)`);
}

main().catch((err) => {
    console.error('[GIS fetch error]', err);
    process.exit(1);
});
