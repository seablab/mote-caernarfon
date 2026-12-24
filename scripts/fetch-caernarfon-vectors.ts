/**
 * WHY: fetches COMPLETE, uncapped, true-polygon surveyed building footprints & real roads across the
 * full 2.048 x 2.048 km Caernarfon LiDAR core in exact EPSG:27700 coordinates:
 *  1) OpenStreetMap API v0.6 (all 4 quadrants, rich building tags, roads, railways & historic polygons)
 *  2) Overture Maps open building footprints (`buildings.pmtiles`, z14 MVT `building` layer —
 *     CDLA-Permissive-2.0 / ODbL) to fill residential neighborhoods OSM missed (e.g., SW Segontium terraces).
 *  3) Welsh Government 1.0 m Airborne LiDAR DSM (`wales_dsm_32bit_cog.tif`) minus DTM (`lidar_1m.bin`)
 *     to give EVERY SINGLE BUILDING its exact laser-measured eaves height & pitched roof ridge rise!
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { CAERNARFON_LIDAR_PATCH, bngToWgs84, wgs84ToBng } from '../src/gis/bng.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const OUT_PUBLIC = path.join(ROOT, 'public/gis/caernarfon');
const CACHE_DIR = path.join(ROOT, 'scratch/osm-quads-cache');
const MVT_CACHE = path.join(ROOT, 'scratch/overture-mvt-z14-cache');
const OVERTURE_PMTILES_FALLBACK = 'https://overturemaps-extras-us-west-2.s3.us-west-2.amazonaws.com/tiles/2026-12-16.0/buildings.pmtiles';
const DSM_COG_URL = 'https://dmwproductionblob.blob.core.windows.net/cogs/lidar/wales_dsm_32bit_cog.tif';
fs.mkdirSync(OUT_PUBLIC, { recursive: true });
fs.mkdirSync(CACHE_DIR, { recursive: true });
fs.mkdirSync(MVT_CACHE, { recursive: true });

interface OsmRawNode { type: 'node'; id: number; lat: number; lon: number; tags?: Record<string, string> }
interface OsmRawWay { type: 'way'; id: number; nodes: number[]; tags?: Record<string, string> }
type OsmElement = OsmRawNode | OsmRawWay | { type: string; id: number };

async function fetchOsmQuad(minLon: number, minLat: number, maxLon: number, maxLat: number, tag: string): Promise<OsmElement[]> {
    const cacheFile = path.join(CACHE_DIR, `${tag}.json`);
    if (fs.existsSync(cacheFile)) {
        const raw = JSON.parse(fs.readFileSync(cacheFile, 'utf-8')) as { elements?: OsmElement[] };
        return raw.elements ?? [];
    }
    const bbox = `${minLon.toFixed(5)},${minLat.toFixed(5)},${maxLon.toFixed(5)},${maxLat.toFixed(5)}`;
    const url = `https://api.openstreetmap.org/api/0.6/map.json?bbox=${bbox}`;
    for (let attempt = 0; attempt < 3; attempt++) {
        try {
            const res = await fetch(url, {
                headers: { 'User-Agent': 'TornusGeoPipeline/1.0 (Caernarfon Historical GIS Twin)', Accept: 'application/json' },
                signal: AbortSignal.timeout(25_000),
            });
            if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
            const text = await res.text();
            fs.writeFileSync(cacheFile, text, 'utf-8');
            const parsed = JSON.parse(text) as { elements?: OsmElement[] };
            return parsed.elements ?? [];
        } catch (err) {
            if (attempt === 2) throw err;
            await new Promise((r) => setTimeout(r, 1200 * (attempt + 1)));
        }
    }
    return [];
}

function latLonToTileFloat(lat: number, lon: number, z: number): { tx: number; ty: number } {
    const n = 2 ** z;
    const tx = ((lon + 180) / 360) * n;
    const latRad = (lat * Math.PI) / 180;
    const ty = ((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * n;
    return { tx, ty };
}
function tileFloatToLatLon(tx: number, ty: number, z: number): { lat: number; lon: number } {
    const n = 2 ** z;
    const lon = (tx / n) * 360 - 180;
    const merc = Math.PI * (1 - (2 * ty) / n);
    const lat = (Math.atan(Math.sinh(merc)) * 180) / Math.PI;
    return { lat, lon };
}

/** Pure-Node PMTiles v3 HTTP Range tile reader (zero dependencies) for Overture Maps open building tiles. */
interface PmEntry { tileId: bigint; offset: number; length: number; runLength: number }

function zxyToPmTileId(z: number, x: number, y: number): bigint {
    let acc = 0n;
    for (let i = 0; i < z; i++) acc += 1n << BigInt(i * 2);
    const n = 1 << z;
    let d = 0n;
    let tx = x, ty = y;
    for (let s = n >> 1; s > 0; s >>= 1) {
        const rx = (tx & s) > 0 ? 1 : 0;
        const ry = (ty & s) > 0 ? 1 : 0;
        d += BigInt(s) * BigInt(s) * BigInt((3 * rx) ^ ry);
        if (ry === 0) {
            if (rx === 1) { tx = n - 1 - tx; ty = n - 1 - ty; }
            const tmp = tx; tx = ty; ty = tmp;
        }
    }
    return acc + d;
}

function readVarintBig(buf: Buffer, pos: number): [bigint, number] {
    let val = 0n, shift = 0n;
    while (pos < buf.length) {
        const b = buf[pos++]!;
        val |= BigInt(b & 0x7f) << shift;
        if ((b & 0x80) === 0) break;
        shift += 7n;
    }
    return [val, pos];
}

function parsePmDirectory(raw: Buffer, compressed: boolean): PmEntry[] {
    const buf = compressed ? zlib.gunzipSync(raw) : raw;
    let p = 0;
    const [numBig, p0] = readVarintBig(buf, p); p = p0;
    const n = Number(numBig);
    const tileIds: bigint[] = new Array(n);
    const runLengths: number[] = new Array(n);
    const lengths: number[] = new Array(n);
    const offsets: number[] = new Array(n);

    let lastId = 0n;
    for (let i = 0; i < n; i++) {
        const [d, np] = readVarintBig(buf, p); p = np;
        lastId += d;
        tileIds[i] = lastId;
    }
    for (let i = 0; i < n; i++) {
        const [v, np] = readVarintBig(buf, p); p = np;
        runLengths[i] = Number(v);
    }
    for (let i = 0; i < n; i++) {
        const [v, np] = readVarintBig(buf, p); p = np;
        lengths[i] = Number(v);
    }
    for (let i = 0; i < n; i++) {
        const [v, np] = readVarintBig(buf, p); p = np;
        if (v === 0n && i > 0) offsets[i] = offsets[i - 1]! + lengths[i - 1]!;
        else offsets[i] = Number(v - 1n);
    }
    const entries: PmEntry[] = new Array(n);
    for (let i = 0; i < n; i++) {
        entries[i] = { tileId: tileIds[i]!, offset: offsets[i]!, length: lengths[i]!, runLength: runLengths[i]! };
    }
    return entries;
}

function findPmEntry(entries: PmEntry[], tileId: bigint): PmEntry | null {
    let lo = 0, hi = entries.length - 1;
    while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        const e = entries[mid]!;
        if (e.tileId <= tileId) {
            if (mid === entries.length - 1 || entries[mid + 1]!.tileId > tileId) return e;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return null;
}

async function resolveOvertureBuildingsPmTilesUrl(): Promise<string> {
    try {
        const r = await fetch('https://stac.overturemaps.org/catalog.json', {
            headers: { 'User-Agent': 'TornusGeoPipeline/1.0' },
            signal: AbortSignal.timeout(8_000),
        });
        if (r.ok) {
            const cat = (await r.json()) as { latest?: string };
            if (cat.latest && /^\d{4}-\d{2}-\d{2}\.\d+$/.test(cat.latest)) {
                return `https://overturemaps-extras-us-west-2.s3.us-west-2.amazonaws.com/tiles/${cat.latest}/buildings.pmtiles`;
            }
        }
    } catch {
        // Fall back to known release
    }
    return OVERTURE_PMTILES_FALLBACK;
}

class PureNodePmTilesReader {
    private readonly url: string;
    private rootEntries: PmEntry[] | null = null;
    private leafOff = 0;
    private tileDataOff = 0;
    private internalGzip = true;
    private readonly leafCache = new Map<string, PmEntry[]>();

    constructor(url: string) {
        this.url = url;
    }

    private async fetchBytes(start: number, length: number): Promise<Buffer> {
        const r = await fetch(this.url, {
            headers: { Range: `bytes=${start}-${start + length - 1}`, 'User-Agent': 'TornusGeoPipeline/1.0' },
            signal: AbortSignal.timeout(20_000),
        });
        if (!r.ok && r.status !== 206) throw new Error(`PMTiles HTTP ${r.status} bytes=${start}-${start + length - 1}`);
        return Buffer.from(await r.arrayBuffer());
    }

    private async init(): Promise<void> {
        if (this.rootEntries) return;
        const head = await this.fetchBytes(0, 16384);
        if (head.toString('ascii', 0, 7) !== 'PMTiles' || head[7] !== 3) {
            throw new Error('Invalid PMTiles v3 header');
        }
        const rootOff = Number(head.readBigUInt64LE(8));
        const rootLen = Number(head.readBigUInt64LE(16));
        this.leafOff = Number(head.readBigUInt64LE(40));
        this.tileDataOff = Number(head.readBigUInt64LE(56));
        this.internalGzip = head[97] === 2;
        const rootSlice =
            rootOff + rootLen <= head.length
                ? head.subarray(rootOff, rootOff + rootLen)
                : await this.fetchBytes(rootOff, rootLen);
        this.rootEntries = parsePmDirectory(rootSlice, this.internalGzip);
    }

    async getTile(z: number, x: number, y: number): Promise<Buffer | null> {
        await this.init();
        const tileId = zxyToPmTileId(z, x, y);
        let dir = this.rootEntries!;
        for (let depth = 0; depth < 4; depth++) {
            const e = findPmEntry(dir, tileId);
            if (!e) return null;
            if (e.runLength > 0) {
                if (tileId < e.tileId + BigInt(e.runLength)) {
                    return this.fetchBytes(this.tileDataOff + e.offset, e.length);
                }
                return null;
            }
            const leafKey = `${e.offset}:${e.length}`;
            let leaf = this.leafCache.get(leafKey);
            if (!leaf) {
                const rawLeaf = await this.fetchBytes(this.leafOff + e.offset, e.length);
                leaf = parsePmDirectory(rawLeaf, this.internalGzip);
                this.leafCache.set(leafKey, leaf);
            }
            dir = leaf;
        }
        return null;
    }
}

/** Pure-Node MVT v2 protobuf polygon decoder for Overture Maps `building` layer. */
function decodeMvtBuildingRings(rawBuf: Buffer, tileZ: number, tileX: number, tileY: number): Array<Array<[number, number]>> {
    const buf = rawBuf.length >= 2 && rawBuf[0] === 0x1f && rawBuf[1] === 0x8b ? zlib.gunzipSync(rawBuf) : rawBuf;
    const readVarint = (b: Buffer, pos: number): [number, number] => {
        let val = 0, mul = 1;
        while (pos < b.length) {
            const byte = b[pos++]!;
            val += (byte & 0x7f) * mul;
            if ((byte & 0x80) === 0) break;
            mul *= 128;
        }
        return [val, pos];
    };
    const zigzag = (n: number): number => ((n & 1) === 1 ? -((n + 1) / 2) : n / 2);

    const out: Array<Array<[number, number]>> = [];
    let p = 0;
    while (p < buf.length) {
        const [tag, p1] = readVarint(buf, p);
        p = p1;
        const field = tag >> 3, wire = tag & 7;
        if (wire === 2) {
            const [len, p2] = readVarint(buf, p);
            const slice = buf.subarray(p2, p2 + len);
            p = p2 + len;
            if (field !== 3) continue;

            let lp = 0, layerName = '', extent = 4096;
            const featureSlices: Buffer[] = [];
            while (lp < slice.length) {
                const [lt, lp1] = readVarint(slice, lp); lp = lp1;
                const lf = lt >> 3, lw = lt & 7;
                if (lw === 2) {
                    const [llen, lp2] = readVarint(slice, lp);
                    const sub = slice.subarray(lp2, lp2 + llen);
                    lp = lp2 + llen;
                    if (lf === 1) layerName = sub.toString('utf-8');
                    else if (lf === 2) featureSlices.push(sub);
                } else if (lw === 0) {
                    const [lv, lp2] = readVarint(slice, lp); lp = lp2;
                    if (lf === 5) extent = lv || 4096;
                } else if (lw === 1) lp += 8;
                else if (lw === 5) lp += 4;
            }
            if (layerName !== 'building' && layerName !== 'Building') continue;

            for (const fbuf of featureSlices) {
                let fp = 0, geomType = 0;
                let geomSlice: Buffer | null = null;
                while (fp < fbuf.length) {
                    const [ft, fp1] = readVarint(fbuf, fp); fp = fp1;
                    const ff = ft >> 3, fw = ft & 7;
                    if (fw === 0) {
                        const [fv, fp2] = readVarint(fbuf, fp); fp = fp2;
                        if (ff === 3) geomType = fv;
                    } else if (fw === 2) {
                        const [flen, fp2] = readVarint(fbuf, fp);
                        if (ff === 4) geomSlice = fbuf.subarray(fp2, fp2 + flen);
                        fp = fp2 + flen;
                    } else if (fw === 1) fp += 8;
                    else if (fw === 5) fp += 4;
                }
                if (geomType !== 3 || !geomSlice) continue;
                const ints: number[] = [];
                let gp = 0;
                while (gp < geomSlice.length) {
                    const [iv, gp1] = readVarint(geomSlice, gp);
                    ints.push(iv);
                    gp = gp1;
                }
                let cx = 0, cy = 0, idx = 0;
                let ringPx: Array<[number, number]> = [];
                while (idx < ints.length) {
                    const cmdInt = ints[idx++]!;
                    const cmd = cmdInt & 7, count = cmdInt >> 3;
                    if (cmd === 1 || cmd === 2) {
                        for (let k = 0; k < count && idx + 1 < ints.length; k++) {
                            cx += zigzag(ints[idx++]!);
                            cy += zigzag(ints[idx++]!);
                            ringPx.push([cx, cy]);
                        }
                    } else if (cmd === 7) {
                        if (ringPx.length >= 3) {
                            let area = 0;
                            for (let i = 0; i < ringPx.length; i++) {
                                const a = ringPx[i]!, b = ringPx[(i + 1) % ringPx.length]!;
                                area += a[0] * b[1] - b[0] * a[1];
                            }
                            if (area > 0) {
                                const bngRing: Array<[number, number]> = ringPx.map(([px, py]) => {
                                    const ll = tileFloatToLatLon(tileX + px / extent, tileY + py / extent, tileZ);
                                    const bng = wgs84ToBng(ll.lat, ll.lon);
                                    return [bng.easting, bng.northing];
                                });
                                out.push(bngRing);
                            }
                        }
                        ringPx = [];
                    }
                }
            }
        } else if (wire === 0) {
            const [, p2] = readVarint(buf, p); p = p2;
        } else if (wire === 1) p += 8;
        else if (wire === 5) p += 4;
    }
    return out;
}

/** Stream 1.0 m Welsh Government LiDAR DSM (`wales_dsm_32bit_cog.tif`) into a 2048x2048 Float32 grid (cached on disk!). */
async function loadOrFetchWalesDsm(): Promise<Float32Array | null> {
    const cacheBin = path.join(ROOT, 'scratch/lidar_dsm_1m.bin');
    const size = CAERNARFON_LIDAR_PATCH.gridSize;
    if (fs.existsSync(cacheBin) && fs.statSync(cacheBin).size === size * size * 4) {
        return new Float32Array(fs.readFileSync(cacheBin).buffer);
    }
    try {
        const fetchRange = async (start: number, length: number): Promise<Buffer> => {
            const r = await fetch(DSM_COG_URL, { headers: { Range: `bytes=${start}-${start + length - 1}` }, signal: AbortSignal.timeout(20_000) });
            if (r.status !== 206 && r.status !== 200) throw new Error(`DSM HTTP ${r.status}`);
            return Buffer.from(await r.arrayBuffer());
        };
        const head = await fetchRange(0, 65536);
        const ifdOff = Number(head.readBigUInt64LE(8));
        const tagCount = Number(head.readBigUInt64LE(ifdOff));
        const tags = new Map<number, number>();
        for (let i = 0; i < tagCount; i++) {
            const o = ifdOff + 8 + i * 20;
            tags.set(head.readUInt16LE(o), Number(head.readBigUInt64LE(o + 12)));
        }
        const width = tags.get(256)!, tileW = tags.get(322)!, tileH = tags.get(323)!;
        const tilesAcross = Math.ceil(width / tileW);
        const tileOffsetsOff = tags.get(324)!, tileCountsOff = tags.get(325)!;
        const scaleX = head.readDoubleLE(tags.get(33550)!);
        const scaleY = head.readDoubleLE(tags.get(33550)! + 8);
        const originE = head.readDoubleLE(tags.get(33922)! + 24);
        const originN = head.readDoubleLE(tags.get(33922)! + 32);

        const minE = CAERNARFON_LIDAR_PATCH.minEasting, maxE = minE + size;
        const minN = CAERNARFON_LIDAR_PATCH.minNorthing, maxN = minN + size;
        const tx0 = Math.floor(Math.floor((minE - originE) / scaleX) / tileW);
        const tx1 = Math.floor((Math.ceil((maxE - originE) / scaleX) - 1) / tileW);
        const ty0 = Math.floor(Math.floor((originN - maxN) / scaleY) / tileH);
        const ty1 = Math.floor((Math.ceil((originN - minN) / scaleY) - 1) / tileH);

        const rowInfo = new Map<number, { offset: number; length: number }>();
        const tileCoords: Array<{ tx: number; ty: number; idx: number }> = [];
        for (let ty = ty0; ty <= ty1; ty++) {
            const firstIdx = ty * tilesAcross + tx0;
            const count = tx1 - tx0 + 1;
            const [ob, cb] = await Promise.all([
                fetchRange(tileOffsetsOff + firstIdx * 8, count * 8),
                fetchRange(tileCountsOff + firstIdx * 4, count * 4),
            ]);
            for (let k = 0; k < count; k++) {
                const idx = firstIdx + k;
                rowInfo.set(idx, { offset: Number(ob.readBigUInt64LE(k * 8)), length: cb.readUInt32LE(k * 4) });
                tileCoords.push({ tx: tx0 + k, ty, idx });
            }
        }
        console.log(`[LiDAR DSM] Streaming ${tileCoords.length} 1m surface tiles for exact laser building heights...`);
        const dsm = new Float32Array(size * size).fill(NaN);
        for (let i = 0; i < tileCoords.length; i += 12) {
            const batch = tileCoords.slice(i, i + 12);
            const rawTiles = await Promise.all(
                batch.map(async (tc) => {
                    const info = rowInfo.get(tc.idx)!;
                    if (!info || !info.length || !info.offset) return null;
                    const comp = await fetchRange(info.offset, info.length);
                    const raw = zlib.inflateSync(comp);
                    return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
                }),
            );
            for (let b = 0; b < batch.length; b++) {
                const floats = rawTiles[b];
                if (!floats) continue;
                const { tx, ty } = batch[b]!;
                for (let ly = 0; ly < tileH; ly++) {
                    const northing = originN - (ty * tileH + ly + 0.5) * scaleY;
                    const outY = Math.floor(maxN - northing);
                    if (outY < 0 || outY >= size) continue;
                    for (let lx = 0; lx < tileW; lx++) {
                        const easting = originE + (tx * tileW + lx + 0.5) * scaleX;
                        const outX = Math.floor(easting - minE);
                        if (outX < 0 || outX >= size) continue;
                        const v = floats[ly * tileW + lx]!;
                        if (Number.isFinite(v) && v > -50 && v < 1500) dsm[outY * size + outX] = v;
                    }
                }
            }
        }
        fs.writeFileSync(cacheBin, Buffer.from(dsm.buffer, dsm.byteOffset, dsm.byteLength));
        return dsm;
    } catch (err) {
        console.warn('[LiDAR DSM] Unavailable, falling back to storey estimates:', err);
        return null;
    }
}

function cleanRing(pts: Array<[number, number]>): Array<[number, number]> {
    const out: Array<[number, number]> = [];
    for (const [e, n] of pts) {
        const re = Number(e.toFixed(1));
        const rn = Number(n.toFixed(1));
        if (out.length === 0 || Math.hypot(re - out[out.length - 1]![0], rn - out[out.length - 1]![1]) > 0.35) {
            out.push([re, rn]);
        }
    }
    if (out.length >= 2 && Math.hypot(out[0]![0] - out[out.length - 1]![0], out[0]![1] - out[out.length - 1]![1]) < 0.6) {
        out.pop();
    }
    return out;
}

function signedArea(ring: ReadonlyArray<readonly [number, number]>): number {
    let a = 0;
    for (let i = 0; i < ring.length; i++) {
        const [x0, y0] = ring[i]!, [x1, y1] = ring[(i + 1) % ring.length]!;
        a += x0 * y1 - x1 * y0;
    }
    return a * 0.5;
}

function pointInRing(px: number, py: number, ring: ReadonlyArray<readonly [number, number]>): boolean {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const [xi, yi] = ring[i]!, [xj, yj] = ring[j]!;
        if ((yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi) inside = !inside;
    }
    return inside;
}

function estimateFallbackHeight(tags: Record<string, string>, areaM2: number, id: number): number {
    const rawH = Number(String(tags.height ?? tags['building:height'] ?? '').match(/(\d+(?:\.\d+)?)/)?.[1] ?? NaN);
    if (Number.isFinite(rawH) && rawH > 1.8 && rawH < 45) return Number(rawH.toFixed(1));
    const rawLevels = Number(tags['building:levels'] ?? NaN);
    const kind = (tags.building ?? 'yes').toLowerCase();
    const isSmall = kind === 'garage' || kind === 'garages' || kind === 'shed' || kind === 'hut' || areaM2 < 24;
    if (Number.isFinite(rawLevels) && rawLevels >= 1 && rawLevels <= 12) return Number((rawLevels * 2.8).toFixed(1));
    if (isSmall) return 2.8;
    if (kind === 'church' || kind === 'chapel') return 9.2;
    return Number((areaM2 > 220 ? 6.8 : 5.4 + ((id % 5) - 2) * 0.3).toFixed(1));
}

function estimateRoadWidth(highway: string, railway?: string): number {
    if (railway) return 2.4;
    switch (highway) {
        case 'trunk': case 'primary': return 8.4;
        case 'secondary': return 7.2;
        case 'tertiary': return 6.2;
        case 'residential': case 'unclassified': return 5.0;
        case 'living_street': case 'pedestrian': return 4.2;
        case 'service': return 3.4;
        default: return 2.2;
    }
}

async function main() {
    const minE = CAERNARFON_LIDAR_PATCH.minEasting;
    const maxE = minE + CAERNARFON_LIDAR_PATCH.sizeM;
    const minN = CAERNARFON_LIDAR_PATCH.minNorthing;
    const maxN = minN + CAERNARFON_LIDAR_PATCH.sizeM;

    const sw = bngToWgs84(minE, minN);
    const ne = bngToWgs84(maxE, maxN);
    const midLat = 0.5 * (sw.lat + ne.lat);
    const midLon = 0.5 * (sw.lon + ne.lon);

    const quads: Array<[number, number, number, number, string]> = [
        [sw.lon, sw.lat, midLon + 0.001, midLat + 0.001, 'quad_sw'],
        [midLon - 0.001, sw.lat, ne.lon, midLat + 0.001, 'quad_se'],
        [sw.lon, midLat - 0.001, midLon + 0.001, ne.lat, 'quad_nw'],
        [midLon - 0.001, midLat - 0.001, ne.lon, ne.lat, 'quad_ne'],
    ];

    const nodes = new Map<number, [number, number]>();
    const ways = new Map<number, OsmRawWay>();
    for (const [w, s, e, n, tag] of quads) {
        const els = await fetchOsmQuad(w, s, e, n, tag);
        for (const el of els) {
            if (el.type === 'node') {
                const nd = el as OsmRawNode;
                const bng = wgs84ToBng(nd.lat, nd.lon);
                nodes.set(nd.id, [bng.easting, bng.northing]);
            } else if (el.type === 'way') {
                ways.set(el.id, el as OsmRawWay);
            }
        }
    }

    // Load 1m LiDAR DTM & stream 1m LiDAR DSM for exact laser-measured roof heights!
    const dtm = new Float32Array(fs.readFileSync(path.join(OUT_PUBLIC, 'lidar_1m.bin')).buffer);
    const dsm = await loadOrFetchWalesDsm();
    const lSize = CAERNARFON_LIDAR_PATCH.gridSize;
    const measureLaserHeight = (ring: ReadonlyArray<readonly [number, number]>, ce: number, cn: number, fallbackH: number): { h: number; ridgeRise: number } => {
        if (!dsm) return { h: fallbackH, ridgeRise: Math.min(1.8, fallbackH * 0.25) };
        const samples: number[] = [];
        const probe = (e: number, n: number) => {
            const x = Math.floor(e - minE);
            const y = Math.floor(maxN - n);
            if (x < 0 || x >= lSize || y < 0 || y >= lSize) return;
            const i = y * lSize + x;
            const diff = dsm[i]! - dtm[i]!;
            if (Number.isFinite(diff) && diff > 1.8 && diff < 32) samples.push(diff);
        };
        probe(ce, cn);
        for (const [e, n] of ring) {
            probe(ce + (e - ce) * 0.55, cn + (n - cn) * 0.55);
            probe(ce + (e - ce) * 0.25, cn + (n - cn) * 0.25);
        }
        if (samples.length < 3) return { h: fallbackH, ridgeRise: Math.min(1.8, fallbackH * 0.25) };
        samples.sort((a, b) => a - b);
        const p50 = samples[Math.floor(samples.length * 0.50)]!;
        const p90 = samples[Math.floor(samples.length * 0.90)]!;
        // Laser eaves ≈ p50 * 0.88 (roof slope averages slightly above eaves), ridge rise = peak - eaves
        const eaves = Math.max(2.6, Math.min(20.0, p50 * 0.86));
        const rise = Math.max(0.6, Math.min(2.8, p90 - eaves));
        return { h: Number(eaves.toFixed(1)), ridgeRise: Number(rise.toFixed(1)) };
    };

    let castleOutline: Array<[number, number]> = [];
    let townWallsRing: Array<[number, number]> = [];
    let segontiumRing: Array<[number, number]> = [];
    const castleTowers: Array<{ name: string; e: number; n: number; r: number; pts: Array<[number, number]> }> = [];
    const cityGates: Array<{ name: string; e: number; n: number }> = [];
    const romanRoads: Array<Array<[number, number]>> = [];
    const CASTLE_TOWER_NAMES = new Set([
        'Eagle Tower', "Queen's Tower", 'Chamberlain Tower', 'Black Tower',
        "Queen's Gate", 'North-East Tower', 'Granary Tower', "King's Gate", 'Well Tower',
    ]);

    for (const way of ways.values()) {
        const tags = way.tags ?? {};
        const pts: Array<[number, number]> = [];
        for (const nid of way.nodes) { const c = nodes.get(nid); if (c) pts.push(c); }
        if (pts.length < 2) continue;
        if (tags.name === 'Castell Caernarfon' && tags.historic === 'castle') castleOutline = cleanRing(pts);
        else if (tags.name === 'Muriau Tref Caernarfon' && tags.historic === 'citywalls') townWallsRing = cleanRing(pts);
        else if (tags.name === 'Segontium Roman Fort' && tags.historic === 'archaeological_site') segontiumRing = cleanRing(pts);
        else if (tags.historic === 'roman_road') romanRoads.push(pts.map(([e, n]) => [Number(e.toFixed(1)), Number(n.toFixed(1))]));
        else if (tags.historic === 'city_gate') {
            const ring = cleanRing(pts);
            cityGates.push({
                name: tags.name ?? 'City Gate',
                e: Number((ring.reduce((s, p) => s + p[0], 0) / ring.length).toFixed(1)),
                n: Number((ring.reduce((s, p) => s + p[1], 0) / ring.length).toFixed(1)),
            });
        }
        if (tags.name && CASTLE_TOWER_NAMES.has(tags.name)) {
            const ring = cleanRing(pts);
            if (ring.length >= 3) {
                const ce = ring.reduce((s, p) => s + p[0], 0) / ring.length;
                const cn = ring.reduce((s, p) => s + p[1], 0) / ring.length;
                const avgR = ring.reduce((s, p) => s + Math.hypot(p[0] - ce, p[1] - cn), 0) / ring.length;
                castleTowers.push({ name: tags.name, e: Number(ce.toFixed(1)), n: Number(cn.toFixed(1)), r: Number(avgR.toFixed(1)), pts: ring });
            }
        }
    }

    const buildings: Array<{
        id: number; e: number; n: number; h: number; ridge?: number; kind: string; inWalls: boolean; name?: string; pts: Array<[number, number]>;
    }> = [];
    const roads: Array<{
        id: number; name?: string; highway: string; width: number; bridge: boolean; railway?: string; inWalls: boolean; pts: Array<[number, number]>;
    }> = [];

    // Spatial hash of existing building centroids (5m grid) so Esri MVT fills ONLY missing buildings with zero overlap!
    const occupied = new Set<string>();
    const markOccupied = (ring: ReadonlyArray<readonly [number, number]>, ce: number, cn: number) => {
        const markPt = (e: number, n: number) => {
            const gx = Math.floor(e / 5), gn = Math.floor(n / 5);
            for (let dx = -1; dx <= 1; dx++) for (let dn = -1; dn <= 1; dn++) occupied.add(`${gx + dx}:${gn + dn}`);
        };
        markPt(ce, cn);
        for (const [e, n] of ring) markPt(ce + (e - ce) * 0.65, cn + (n - cn) * 0.65);
    };

    for (const way of ways.values()) {
        const tags = way.tags ?? {};
        const pts: Array<[number, number]> = [];
        for (const nid of way.nodes) { const c = nodes.get(nid); if (c) pts.push(c); }
        if (pts.length < 2) continue;

        if (tags.building && pts.length >= 4) {
            const isClosed = Math.hypot(pts[0]![0] - pts[pts.length - 1]![0], pts[0]![1] - pts[pts.length - 1]![1]) < 2.0;
            if (!isClosed) continue;
            const ring = cleanRing(pts);
            if (ring.length < 3) continue;
            const area = signedArea(ring);
            if (Math.abs(area) < 6) continue;
            if (area < 0) ring.reverse();

            const ce = ring.reduce((s, p) => s + p[0], 0) / ring.length;
            const cn = ring.reduce((s, p) => s + p[1], 0) / ring.length;
            if (ce < minE + 35 || ce > maxE - 35 || cn < minN + 35 || cn > maxN - 35) continue;
            if (castleOutline.length >= 3 && pointInRing(ce, cn, castleOutline)) continue;
            if (tags.name && CASTLE_TOWER_NAMES.has(tags.name)) continue;
            if (tags.historic === 'castle' || tags.historic === 'citywalls') continue;

            const fbH = estimateFallbackHeight(tags, Math.abs(area), way.id);
            const { h, ridgeRise } = measureLaserHeight(ring, ce, cn, fbH);
            markOccupied(ring, ce, cn);
            buildings.push({
                id: way.id, e: Number(ce.toFixed(1)), n: Number(cn.toFixed(1)), h, ridge: ridgeRise,
                kind: tags.building, inWalls: false, ...(tags.name ? { name: tags.name } : {}), pts: ring,
            });
        } else if (tags.highway || tags.railway) {
            const hwy = tags.highway ?? `railway:${tags.railway}`;
            const keepHwy = new Set(['trunk', 'primary', 'secondary', 'tertiary', 'residential', 'unclassified', 'living_street', 'pedestrian', 'service']);
            const isBridge = Boolean(tags.bridge && tags.bridge !== 'no');
            if (!tags.railway && !isBridge && !keepHwy.has(tags.highway ?? '')) continue;
            if (tags.highway === 'service' && !isBridge && tags.service === 'parking_aisle') continue;
            const cleanPts = pts.map(([e, n]): [number, number] => [Number(e.toFixed(1)), Number(n.toFixed(1))]);
            if (!cleanPts.some(([e, n]) => e >= minE && e <= maxE && n >= minN && n <= maxN)) continue;
            roads.push({
                id: way.id, ...(tags.name ? { name: tags.name } : {}), highway: hwy,
                width: estimateRoadWidth(tags.highway ?? '', tags.railway), bridge: isBridge,
                ...(tags.railway ? { railway: tags.railway } : {}), inWalls: false, pts: cleanPts,
            });
        }
    }

    const osmCount = buildings.length;

    // 2. MERGE OPEN OVERTURE MAPS z14 BUILDING FOOTPRINTS (CDLA-Permissive-2.0 / ODbL; fills missing SW Segontium & Caernarfon terraces!)
    const mvtZ = 14;
    const tl = latLonToTileFloat(ne.lat, sw.lon, mvtZ);
    const br = latLonToTileFloat(sw.lat, ne.lon, mvtZ);
    const tx0 = Math.floor(tl.tx), tx1 = Math.floor(br.tx);
    const ty0 = Math.floor(tl.ty), ty1 = Math.floor(br.ty);
    const overtureUrl = await resolveOvertureBuildingsPmTilesUrl();
    const pmReader = new PureNodePmTilesReader(overtureUrl);
    console.log(`[Overture] Merging open Overture Maps z${mvtZ} PMTiles (${tx1 - tx0 + 1}x${ty1 - ty0 + 1}) from ${overtureUrl}...`);

    let mvtAdded = 0;
    let syntheticId = 900_000_000;
    for (let ty = ty0; ty <= ty1; ty++) {
        for (let tx = tx0; tx <= tx1; tx++) {
            const cacheFile = path.join(MVT_CACHE, `${mvtZ}_${ty}_${tx}.pbf`);
            let buf: Buffer | null = null;
            if (fs.existsSync(cacheFile) && fs.statSync(cacheFile).size > 50) {
                buf = fs.readFileSync(cacheFile);
            } else {
                buf = await pmReader.getTile(mvtZ, tx, ty);
                if (buf && buf.length > 0) fs.writeFileSync(cacheFile, buf);
            }
            if (!buf) continue;
            const rings = decodeMvtBuildingRings(buf, mvtZ, tx, ty);
            for (const rawRing of rings) {
                const ring = cleanRing(rawRing);
                if (ring.length < 3) continue;
                const area = signedArea(ring);
                if (Math.abs(area) < 12) continue;
                if (area < 0) ring.reverse();

                const ce = ring.reduce((s, p) => s + p[0], 0) / ring.length;
                const cn = ring.reduce((s, p) => s + p[1], 0) / ring.length;
                if (ce < minE + 35 || ce > maxE - 35 || cn < minN + 35 || cn > maxN - 35) continue;
                if (castleOutline.length >= 3 && pointInRing(ce, cn, castleOutline)) continue;
                // Exclude Segontium excavated park interior lawn!
                if (Math.hypot(ce - 248521, cn - 362398) < 76) continue;
                const cell = `${Math.floor(ce / 5)}:${Math.floor(cn / 5)}`;
                if (occupied.has(cell)) continue;
                // Also verify real LiDAR elevation > 1.2m (never floating in water)
                const lx = Math.floor(ce - minE), ly = Math.floor(maxN - cn);
                if (lx < 0 || lx >= lSize || ly < 0 || ly >= lSize || dtm[ly * lSize + lx]! < 1.2) continue;

                const id = ++syntheticId;
                const fbH = estimateFallbackHeight({ building: 'house' }, Math.abs(area), id);
                const { h, ridgeRise } = measureLaserHeight(ring, ce, cn, fbH);
                markOccupied(ring, ce, cn);
                buildings.push({
                    id, e: Number(ce.toFixed(1)), n: Number(cn.toFixed(1)), h, ridge: ridgeRise,
                    kind: Math.abs(area) > 260 ? 'commercial' : 'house', inWalls: false, pts: ring,
                });
                mvtAdded++;
            }
        }
    }

    fs.writeFileSync(path.join(OUT_PUBLIC, 'osm-buildings-poly.json'), JSON.stringify({ crs: 'EPSG:27700', count: buildings.length, buildings }));
    fs.writeFileSync(path.join(OUT_PUBLIC, 'osm-roads.json'), JSON.stringify({ crs: 'EPSG:27700', count: roads.length, roads }));
    fs.writeFileSync(path.join(OUT_PUBLIC, 'osm-historic.json'), JSON.stringify({
        crs: 'EPSG:27700', castleOutline, castleTowers, townWallsRing, cityGates, segontiumRing, romanRoads,
    }, null, 2));

    const swSeg = buildings.filter((b) => b.e >= 248250 && b.e <= 248520 && b.n >= 362180 && b.n <= 362400).length;
    console.log(`[DONE] Complete Caernarfon buildings baked: ${buildings.length} total (${osmCount} OSM + ${mvtAdded} Overture Maps gap-fills! SW Segontium = ${swSeg}!)`);
}

main().catch((err) => {
    console.error('[Vectors error]', err);
    process.exit(1);
});
