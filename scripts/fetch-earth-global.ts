/**
 * WHY: bakes authentic Whole-Planet Earth topography + ocean coastlines (`earth_dem.bin`, 2048x1024
 * Float32 equirectangular) and Whole-Planet Earth satellite imagery (`earth_ortho.jpg`, 2048x2048
 * equirectangular) directly from AWS Open Data Mapzen Terrarium z3 + NASA GIBS Blue Marble Next
 * Generation z4 (Public Domain, zero API key, cached locally) so zooming out in mote from Caernarfon
 * reveals real Wales -> Anglesey -> Irish Sea -> Ireland -> Great Britain -> Europe -> Planet Earth!
 *
 * Attribution: NASA Visible Earth / Blue Marble Next Generation (Public Domain) & AWS Open Data Terrarium.
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';

const ROOT = path.resolve(import.meta.dirname, '..');
const OUT_PUBLIC = path.join(ROOT, 'public/gis/caernarfon');
const CACHE = path.join(ROOT, 'scratch/earth-global-cache');
fs.mkdirSync(OUT_PUBLIC, { recursive: true });
fs.mkdirSync(CACHE, { recursive: true });

interface DecodedPng { width: number; height: number; channels: number; data: Uint8Array }

function paeth(a: number, b: number, c: number): number {
    const p = a + b - c;
    const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

function decodePng(buf: Buffer): DecodedPng {
    let offset = 8, width = 0, height = 0, colorType = 0;
    const idats: Buffer[] = [];
    while (offset < buf.length) {
        const len = buf.readUInt32BE(offset);
        const type = buf.toString('ascii', offset + 4, offset + 8);
        const data = buf.subarray(offset + 8, offset + 8 + len);
        if (type === 'IHDR') { width = data.readUInt32BE(0); height = data.readUInt32BE(4); colorType = data[9]!; }
        else if (type === 'IDAT') idats.push(data);
        else if (type === 'IEND') break;
        offset += 12 + len;
    }
    const channels = colorType === 6 ? 4 : colorType === 2 ? 3 : 1;
    const inflated = zlib.inflateSync(Buffer.concat(idats));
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

const CRC = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    CRC[n] = c >>> 0;
}
function crc32(b: Uint8Array): number {
    let c = 0xffffffff;
    for (let i = 0; i < b.length; i++) c = CRC[(c ^ b[i]!) & 0xff]! ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
}
function chunk(type: string, data: Uint8Array): Buffer {
    const out = Buffer.alloc(12 + data.length);
    out.writeUInt32BE(data.length, 0);
    out.write(type, 4, 4, 'ascii');
    out.set(data, 8);
    out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
    return out;
}
function encodeRgbPng(width: number, height: number, rgb: Uint8Array): Buffer {
    const stride = width * 3;
    const raw = Buffer.alloc(height * (stride + 1));
    for (let y = 0; y < height; y++) {
        raw[y * (stride + 1)] = 0;
        raw.set(rgb.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
    }
    const ihdr = Buffer.alloc(13);
    ihdr.writeUInt32BE(width, 0); ihdr.writeUInt32BE(height, 4); ihdr[8] = 8; ihdr[9] = 2;
    return Buffer.concat([
        Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
        chunk('IHDR', ihdr),
        chunk('IDAT', zlib.deflateSync(raw, { level: 3 })),
        chunk('IEND', new Uint8Array(0)),
    ]);
}

function latLonToMercPx(latDeg: number, lonDeg: number, mosaicPx: number): [number, number] {
    const clampedLat = Math.max(-85.051, Math.min(85.051, latDeg));
    const latRad = (clampedLat * Math.PI) / 180;
    const mx = ((lonDeg + 180) / 360) * mosaicPx - 0.5;
    const my = ((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * mosaicPx - 0.5;
    return [mx, my];
}

async function fetchCached(url: string, file: string): Promise<Buffer> {
    if (fs.existsSync(file) && fs.statSync(file).size > 200) return fs.readFileSync(file);
    for (let a = 0; a < 4; a++) {
        try {
            const res = await fetch(url, { headers: { 'User-Agent': 'TornusGeoPipeline/1.0' }, signal: AbortSignal.timeout(15_000) });
            if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
            const buf = Buffer.from(await res.arrayBuffer());
            fs.writeFileSync(file, buf);
            return buf;
        } catch (err) {
            if (a === 3) throw err;
            await new Promise((r) => setTimeout(r, 300 * (a + 1)));
        }
    }
    throw new Error(`Failed ${url}`);
}

async function main() {
    // Use z3 (8x8 = 64 tiles) for Terrarium DEM and z4 (16x16 = 256 tiles) for crisp NASA Blue Marble Next Generation!
    const z = 3;
    const n = 2 ** z;
    const mosaicPx = n * 256; // 2048

    const imgZ = 4;
    const imgN = 2 ** imgZ;
    const imgMosaicPx = imgN * 256; // 4096

    const demDir = path.join(CACHE, `terrarium-z${z}`);
    const jpgDir = path.join(CACHE, `nasa-bluemarble-z${imgZ}-jpg`);
    const pngDir = path.join(CACHE, `nasa-bluemarble-z${imgZ}-png`);
    fs.mkdirSync(demDir, { recursive: true });
    fs.mkdirSync(jpgDir, { recursive: true });
    fs.mkdirSync(pngDir, { recursive: true });

    const coords: Array<[number, number]> = [];
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) coords.push([x, y]);

    const imgCoords: Array<[number, number]> = [];
    for (let y = 0; y < imgN; y++) for (let x = 0; x < imgN; x++) imgCoords.push([x, y]);

    console.log(`[Earth] Fetching ${coords.length} AWS Terrarium z${z} + ${imgCoords.length} NASA Blue Marble z${imgZ} global tiles...`);
    const demMosaic = new Float32Array(mosaicPx * mosaicPx);
    const jpgFiles: string[] = [];

    for (let i = 0; i < coords.length; i += 16) {
        const batch = coords.slice(i, i + 16);
        await Promise.all(
            batch.map(async ([x, y]) => {
                const demBuf = await fetchCached(
                    `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/${z}/${x}/${y}.png`,
                    path.join(demDir, `${x}_${y}.png`),
                );
                const img = decodePng(demBuf);
                const bx = x * 256, by = y * 256;
                for (let py = 0; py < 256; py++) {
                    for (let px = 0; px < 256; px++) {
                        const k = (py * 256 + px) * img.channels;
                        const elev = img.data[k]! * 256 + img.data[k + 1]! + img.data[k + 2]! / 256 - 32768;
                        demMosaic[(by + py) * mosaicPx + (bx + px)] = elev;
                    }
                }
            }),
        );
    }

    for (let i = 0; i < imgCoords.length; i += 24) {
        const batch = imgCoords.slice(i, i + 24);
        await Promise.all(
            batch.map(async ([x, y]) => {
                const jpgPath = path.join(jpgDir, `${x}_${y}.jpg`);
                await fetchCached(
                    `https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/BlueMarble_NextGeneration/default/GoogleMapsCompatible_Level8/${imgZ}/${y}/${x}.jpeg`,
                    jpgPath,
                );
                jpgFiles.push(jpgPath);
            }),
        );
    }

    const missingPngs = jpgFiles.filter((jf) => !fs.existsSync(path.join(pngDir, path.basename(jf, '.jpg') + '.png')));
    if (missingPngs.length > 0) {
        for (let i = 0; i < missingPngs.length; i += 64) {
            execFileSync('sips', ['-s', 'format', 'png', ...missingPngs.slice(i, i + 64), '--out', pngDir], { stdio: 'ignore' });
        }
    }

    const rgbMosaic = new Uint8Array(imgMosaicPx * imgMosaicPx * 3);
    for (const [x, y] of imgCoords) {
        const img = decodePng(fs.readFileSync(path.join(pngDir, `${x}_${y}.png`)));
        const bx = x * 256, by = y * 256;
        for (let py = 0; py < 256; py++) {
            for (let px = 0; px < 256; px++) {
                const src = (py * 256 + px) * img.channels;
                const dst = ((by + py) * imgMosaicPx + (bx + px)) * 3;
                rgbMosaic[dst] = img.data[src]!;
                rgbMosaic[dst + 1] = img.data[src + 1]!;
                rgbMosaic[dst + 2] = img.data[src + 2]!;
            }
        }
    }

    // Reproject Mercator -> Equirectangular Float32 DEM (2048 x 1024: u = (lon+180)/360, v = (90-lat)/180)
    const demW = 2048, demH = 1024;
    const eqDem = new Float32Array(demW * demH);
    for (let py = 0; py < demH; py++) {
        const lat = 90 - ((py + 0.5) / demH) * 180;
        for (let px = 0; px < demW; px++) {
            const lon = ((px + 0.5) / demW) * 360 - 180;
            const [mx, my] = latLonToMercPx(lat, lon, mosaicPx);
            const ix0 = ((Math.floor(mx) % mosaicPx) + mosaicPx) % mosaicPx;
            const ix1 = (ix0 + 1) % mosaicPx;
            const iy0 = Math.max(0, Math.min(mosaicPx - 2, Math.floor(my)));
            const fx = Math.max(0, Math.min(1, mx - Math.floor(mx)));
            const fy = Math.max(0, Math.min(1, my - iy0));
            const v00 = demMosaic[iy0 * mosaicPx + ix0]!;
            const v10 = demMosaic[iy0 * mosaicPx + ix1]!;
            const v01 = demMosaic[(iy0 + 1) * mosaicPx + ix0]!;
            const v11 = demMosaic[(iy0 + 1) * mosaicPx + ix1]!;
            const rawElev = (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;
            // Clamp submarine bathymetry cleanly to -1.5m so planetary ocean renders right at sea level (0m) with crisp coastlines!
            eqDem[py * demW + px] = rawElev <= 0.1 ? -1.5 : rawElev;
        }
    }
    const demOut = path.join(OUT_PUBLIC, 'earth_dem.bin');
    fs.writeFileSync(demOut, Buffer.from(eqDem.buffer, eqDem.byteOffset, eqDem.byteLength));

    // Reproject Mercator -> Equirectangular 2048x2048 satellite texture (fits directly into Layer 0 of ortho_tex!)
    const imgS = 2048;
    const eqRgb = new Uint8Array(imgS * imgS * 3);
    for (let py = 0; py < imgS; py++) {
        const lat = 90 - ((py + 0.5) / imgS) * 180;
        for (let px = 0; px < imgS; px++) {
            const lon = ((px + 0.5) / imgS) * 360 - 180;
            const [mx, my] = latLonToMercPx(lat, lon, imgMosaicPx);
            const ix0 = ((Math.floor(mx) % imgMosaicPx) + imgMosaicPx) % imgMosaicPx;
            const ix1 = (ix0 + 1) % imgMosaicPx;
            const iy0 = Math.max(0, Math.min(imgMosaicPx - 2, Math.floor(my)));
            const fx = Math.max(0, Math.min(1, mx - Math.floor(mx)));
            const fy = Math.max(0, Math.min(1, my - iy0));
            const p00 = (iy0 * imgMosaicPx + ix0) * 3;
            const p10 = (iy0 * imgMosaicPx + ix1) * 3;
            const p01 = ((iy0 + 1) * imgMosaicPx + ix0) * 3;
            const p11 = ((iy0 + 1) * imgMosaicPx + ix1) * 3;
            const dst = (py * imgS + px) * 3;
            for (let c = 0; c < 3; c++) {
                const top = rgbMosaic[p00 + c]! * (1 - fx) + rgbMosaic[p10 + c]! * fx;
                const bot = rgbMosaic[p01 + c]! * (1 - fx) + rgbMosaic[p11 + c]! * fx;
                eqRgb[dst + c] = Math.round(top * (1 - fy) + bot * fy);
            }
        }
    }
    const tmpPng = path.join(OUT_PUBLIC, 'earth_ortho.tmp.png');
    const jpgOut = path.join(OUT_PUBLIC, 'earth_ortho.jpg');
    fs.writeFileSync(tmpPng, encodeRgbPng(imgS, imgS, eqRgb));
    execFileSync('sips', ['-s', 'format', 'jpeg', '-s', 'formatOptions', '86', tmpPng, '--out', jpgOut], { stdio: 'ignore' });
    fs.unlinkSync(tmpPng);

    console.log(`[DONE] Whole-Planet Earth baked:`);
    console.log(`  - ${demOut} (${(fs.statSync(demOut).size / 1e6).toFixed(2)} MB, 2048x1024 equirectangular)`);
    console.log(`  - ${jpgOut} (${(fs.statSync(jpgOut).size / 1e6).toFixed(2)} MB, 2048x2048 equirectangular)`);
}

main().catch((err) => {
    console.error('[Earth global bake error]', err);
    process.exit(1);
});
