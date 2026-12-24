/**
 * WHY: loads the real-world Caernarfon & Eryri (Snowdonia) 24 km DEM (`dem.bin`), the nested
 * 1-metre bare-earth Welsh Government airborne LiDAR DTM (`lidar_1m.bin`, 2048 x 2048 @ 1.0 m/px),
 * GIS land-cover raster (`landcover.png`), and real OpenStreetMap building footprints
 * (`osm-buildings.json`), uploading sampled textures to GPU (zero extra storage buffers!) and
 * exposing exact bilinear CPU elevation & land-cover queries in EPSG:27700 coordinates.
 */
import type { Gpu } from '../gpu/device.ts';
import { CAERNARFON_LIDAR_PATCH, CAERNARFON_PATCH } from './bng.ts';

export interface OsmBuildingFootprint {
    readonly id: number;
    readonly e: number;
    readonly n: number;
    readonly w: number;
    readonly d: number;
    readonly yaw: number;
    readonly h: number;
    readonly kind: string;
    readonly name?: string;
}

export interface OsmPolyBuilding {
    readonly id: number;
    readonly e: number;
    readonly n: number;
    readonly h: number;
    readonly ridge?: number;
    readonly kind: string;
    readonly inWalls: boolean;
    readonly name?: string;
    readonly edges?: string;
    readonly pts: readonly (readonly [number, number])[];
}

export interface OsmRoadPolyline {
    readonly id: number;
    readonly name?: string;
    readonly highway: string;
    readonly width: number;
    readonly bridge: boolean;
    readonly railway?: string;
    readonly inWalls: boolean;
    readonly pts: readonly (readonly [number, number])[];
}

export interface OsmHistoricData {
    readonly castleOutline: readonly (readonly [number, number])[];
    readonly castleTowers: readonly {
        readonly name: string;
        readonly e: number;
        readonly n: number;
        readonly r: number;
        readonly pts: readonly (readonly [number, number])[];
    }[];
    readonly townWallsRing: readonly (readonly [number, number])[];
    readonly cityGates: readonly { readonly name: string; readonly e: number; readonly n: number }[];
    readonly segontiumRing: readonly (readonly [number, number])[];
    readonly romanRoads: readonly (readonly (readonly [number, number])[])[];
}

export interface CaernarfonMeta {
    readonly name: string;
    readonly crs: string;
    readonly gridSize: number;
    readonly centerEasting: number;
    readonly centerNorthing: number;
    readonly halfSizeM: number;
    readonly pixelSizeM: number;
    readonly elevationRangeM: { minRaw: number; minBathymetry: number; max: number };
    readonly sources: { elevation: string; vectors: string };
    readonly osmBuildingCount: number;
}

export interface GisGpuResources {
    readonly enabled: boolean;
    readonly lidarEnabled: boolean;
    readonly orthoEnabled: boolean;
    readonly earthEnabled: boolean;
    readonly demTex: GPUTexture;
    readonly demView: GPUTextureView;
    readonly earthDemTex: GPUTexture;
    readonly earthDemView: GPUTextureView;
    readonly lidarTex: GPUTexture;
    readonly lidarView: GPUTextureView;
    readonly maskTex: GPUTexture;
    readonly maskView: GPUTextureView;
    readonly orthoTex: GPUTexture;
    readonly orthoView: GPUTextureView;
    readonly sampler: GPUSampler;
    readonly gridSize: number;
    readonly halfSizeM: number;
    readonly lidarMinOffsetM: readonly [number, number];
    readonly lidarSizeM: number;
    readonly demCpu: Float32Array | null;
    readonly lidarCpu: Float32Array | null;
    readonly maskCpu: Uint8Array | null;
    readonly meta: CaernarfonMeta | null;
    readonly osmBuildings: readonly OsmBuildingFootprint[];
    readonly osmPolyBuildings: readonly OsmPolyBuilding[];
    readonly osmRoads: readonly OsmRoadPolyline[];
    readonly osmHistoric: OsmHistoricData | null;
    /** Fast bilinear terrain elevation in metres ODN (1 m LiDAR inside Caernarfon core, smoothly blended to 12 m DEM outside). */
    sampleElevation(easting: number, northing: number): number;
    /** Fast nearest land-cover mask sample [water, wood, rock, urban] in 0..1 at any EPSG:27700 coordinate. */
    sampleLandcover(easting: number, northing: number): readonly [number, number, number, number];
    destroy(): void;
}

/** 1x1 dummy GPU GIS resources used for `?world=procedural` or marbles so every shader binding stays valid. */
export function createEmptyGisResources(gpu: Gpu): GisGpuResources {
    const { device } = gpu;
    const mkR32 = (label: string): GPUTexture => {
        const tex = device.createTexture({
            label,
            size: [1, 1],
            format: 'r32float',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        device.queue.writeTexture({ texture: tex }, new Float32Array([0]), { bytesPerRow: 4 }, [1, 1]);
        return tex;
    };
    const demTex = mkR32('gis-dem-dummy');
    const earthDemTex = mkR32('gis-earth-dem-dummy');
    const lidarTex = mkR32('gis-lidar-dummy');

    const maskTex = device.createTexture({
        label: 'gis-mask-dummy',
        size: [1, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: maskTex }, new Uint8Array([0, 0, 0, 0]), { bytesPerRow: 4 }, [1, 1]);

    const orthoTex = device.createTexture({
        label: 'gis-ortho-dummy',
        size: [1, 1, 3],
        format: 'rgba8unorm-srgb',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: orthoTex }, new Uint8Array([90, 108, 72, 255, 90, 108, 72, 255, 90, 108, 72, 255]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 3]);

    const sampler = device.createSampler({
        label: 'gis-linear-clamp',
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
    });

    return {
        enabled: false,
        lidarEnabled: false,
        orthoEnabled: false,
        earthEnabled: false,
        demTex,
        demView: demTex.createView(),
        earthDemTex,
        earthDemView: earthDemTex.createView(),
        lidarTex,
        lidarView: lidarTex.createView(),
        maskTex,
        maskView: maskTex.createView(),
        orthoTex,
        orthoView: orthoTex.createView({ dimension: '2d-array' }),
        sampler,
        gridSize: 1,
        halfSizeM: CAERNARFON_PATCH.halfSizeM,
        lidarMinOffsetM: [0, 0],
        lidarSizeM: 0,
        demCpu: null,
        lidarCpu: null,
        maskCpu: null,
        meta: null,
        osmBuildings: [],
        osmPolyBuildings: [],
        osmRoads: [],
        osmHistoric: null,
        sampleElevation: () => 0,
        sampleLandcover: () => [0, 0, 0, 0],
        destroy() {
            demTex.destroy();
            earthDemTex.destroy();
            lidarTex.destroy();
            maskTex.destroy();
            orthoTex.destroy();
        },
    };
}

/** Upload a 3-layer mipmapped satellite orthophoto texture array (0=Whole-Planet Earth, 1=64km Regional, 2=2km Core). */
async function uploadOrthoArray(
    device: GPUDevice,
    earthBlob: Blob | null,
    regionalBlob: Blob | null,
    coreBlob: Blob | null,
): Promise<{ orthoTex: GPUTexture; orthoView: GPUTextureView; orthoEnabled: boolean }> {
    if (!earthBlob && !regionalBlob && !coreBlob) {
        const orthoTex = device.createTexture({
            label: 'caernarfon-ortho-dummy',
            size: [1, 1, 3],
            format: 'rgba8unorm-srgb',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        device.queue.writeTexture({ texture: orthoTex }, new Uint8Array([90, 108, 72, 255, 90, 108, 72, 255, 90, 108, 72, 255]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 3]);
        return { orthoTex, orthoView: orthoTex.createView({ dimension: '2d-array' }), orthoEnabled: false };
    }

    const size = 2048;
    const mips = 10;
    const orthoTex = device.createTexture({
        label: 'caernarfon-open-ortho-3layer',
        size: [size, size, 3],
        mipLevelCount: mips,
        format: 'rgba8unorm-srgb',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });

    const uploadLayer = async (blob: Blob | null, layer: number) => {
        if (!blob) return;
        const bmp = await createImageBitmap(blob);
        for (let m = 0; m < mips; m++) {
            const s = size >> m;
            const canvas = new OffscreenCanvas(s, s);
            const ctx = canvas.getContext('2d');
            if (!ctx) continue;
            ctx.imageSmoothingEnabled = true;
            ctx.imageSmoothingQuality = 'high';
            ctx.drawImage(bmp, 0, 0, s, s);
            device.queue.copyExternalImageToTexture(
                { source: canvas },
                { texture: orthoTex, mipLevel: m, origin: [0, 0, layer] },
                [s, s],
            );
        }
        bmp.close();
    };

    await Promise.all([
        uploadLayer(earthBlob ?? regionalBlob ?? coreBlob, 0),
        uploadLayer(regionalBlob ?? coreBlob ?? earthBlob, 1),
        uploadLayer(coreBlob ?? regionalBlob ?? earthBlob, 2),
    ]);
    return { orthoTex, orthoView: orthoTex.createView({ dimension: '2d-array' }), orthoEnabled: true };
}

/** Load Whole-Planet Earth DEM + 64 km North Wales DEM + nested 1 m LiDAR DTM + 3-layer open satellite (NASA Blue Marble + Copernicus Sentinel-2) + complete OSM/Overture vectors. */
export async function loadCaernarfonGis(gpu: Gpu): Promise<GisGpuResources> {
    const base = '/gis/caernarfon';
    const [demResp, earthDemResp, lidarResp, maskResp, metaResp, bldResp, polyBldResp, roadsResp, histResp, earthOrthoResp, orthoRegResp, orthoCoreResp] = await Promise.all([
        fetch(`${base}/dem.bin`),
        fetch(`${base}/earth_dem.bin`),
        fetch(`${base}/lidar_1m.bin`),
        fetch(`${base}/landcover.png`),
        fetch(`${base}/meta.json`),
        fetch(`${base}/osm-buildings.json`),
        fetch(`${base}/osm-buildings-poly.json`),
        fetch(`${base}/osm-roads.json`),
        fetch(`${base}/osm-historic.json`),
        fetch(`${base}/earth_ortho.jpg`),
        fetch(`${base}/ortho_regional.jpg`),
        fetch(`${base}/ortho_core.jpg`),
    ]);
    if (!demResp.ok || !maskResp.ok || !metaResp.ok) {
        throw new Error(`Missing Caernarfon GIS data under ${base} (run 'node scripts/fetch-caernarfon-gis.ts')`);
    }

    const [demBuf, earthDemBuf, lidarBuf, maskBlob, meta, bldJson, polyBldJson, roadsJson, histJson, earthOrthoBlob, orthoRegBlob, orthoCoreBlob] = await Promise.all([
        demResp.arrayBuffer(),
        earthDemResp.ok ? earthDemResp.arrayBuffer() : Promise.resolve(null),
        lidarResp.ok ? lidarResp.arrayBuffer() : Promise.resolve(null),
        maskResp.blob(),
        metaResp.json() as Promise<CaernarfonMeta>,
        bldResp.ok ? (bldResp.json() as Promise<{ buildings?: OsmBuildingFootprint[] }>) : Promise.resolve({ buildings: [] }),
        polyBldResp.ok ? (polyBldResp.json() as Promise<{ buildings?: OsmPolyBuilding[] }>) : Promise.resolve({ buildings: [] }),
        roadsResp.ok ? (roadsResp.json() as Promise<{ roads?: OsmRoadPolyline[] }>) : Promise.resolve({ roads: [] }),
        histResp.ok ? (histResp.json() as Promise<OsmHistoricData>) : Promise.resolve(null),
        earthOrthoResp.ok ? earthOrthoResp.blob() : Promise.resolve(null),
        orthoRegResp.ok ? orthoRegResp.blob() : Promise.resolve(null),
        orthoCoreResp.ok ? orthoCoreResp.blob() : Promise.resolve(null),
    ]);

    const gridSize = meta.gridSize || CAERNARFON_PATCH.gridSize;
    const halfSizeM = meta.halfSizeM || CAERNARFON_PATCH.halfSizeM;
    const demCpu = new Float32Array(demBuf);
    if (demCpu.length !== gridSize * gridSize) {
        throw new Error(`DEM size mismatch: expected ${gridSize * gridSize} floats, got ${demCpu.length}`);
    }

    const lidarGrid = CAERNARFON_LIDAR_PATCH.gridSize;
    const lidarCpu = lidarBuf && lidarBuf.byteLength === lidarGrid * lidarGrid * 4 ? new Float32Array(lidarBuf) : null;
    const lidarEnabled = Boolean(lidarCpu);

    const bitmap = await createImageBitmap(maskBlob);
    const offscreen = new OffscreenCanvas(gridSize, gridSize);
    const ctx2d = offscreen.getContext('2d');
    let maskCpu: Uint8Array | null = null;
    if (ctx2d) {
        ctx2d.drawImage(bitmap, 0, 0, gridSize, gridSize);
        const imgData = ctx2d.getImageData(0, 0, gridSize, gridSize);
        maskCpu = new Uint8Array(imgData.data.buffer);
    }

    const { device } = gpu;
    const demTex = device.createTexture({
        label: 'caernarfon-dem-r32f',
        size: [gridSize, gridSize],
        format: 'r32float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
        { texture: demTex },
        demCpu.buffer,
        { bytesPerRow: gridSize * 4, rowsPerImage: gridSize },
        [gridSize, gridSize],
    );

    const earthW = 2048, earthH = 1024;
    const earthDemCpu = earthDemBuf && earthDemBuf.byteLength === earthW * earthH * 4 ? new Float32Array(earthDemBuf) : null;
    const earthEnabled = Boolean(earthDemCpu);
    const earthDemTex = device.createTexture({
        label: earthEnabled ? 'earth-global-dem-r32f' : 'earth-global-dem-dummy',
        size: earthEnabled ? [earthW, earthH] : [1, 1],
        format: 'r32float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    if (earthDemCpu) {
        device.queue.writeTexture(
            { texture: earthDemTex },
            earthDemCpu.buffer,
            { bytesPerRow: earthW * 4, rowsPerImage: earthH },
            [earthW, earthH],
        );
    } else {
        device.queue.writeTexture({ texture: earthDemTex }, new Float32Array([0]), { bytesPerRow: 4 }, [1, 1]);
    }

    const lidarTex = device.createTexture({
        label: lidarEnabled ? 'caernarfon-lidar-1m-r32f' : 'caernarfon-lidar-dummy',
        size: lidarEnabled ? [lidarGrid, lidarGrid] : [1, 1],
        format: 'r32float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    if (lidarCpu) {
        device.queue.writeTexture(
            { texture: lidarTex },
            lidarCpu.buffer,
            { bytesPerRow: lidarGrid * 4, rowsPerImage: lidarGrid },
            [lidarGrid, lidarGrid],
        );
    } else {
        device.queue.writeTexture({ texture: lidarTex }, new Float32Array([0]), { bytesPerRow: 4 }, [1, 1]);
    }

    const maskTex = device.createTexture({
        label: 'caernarfon-landcover-rgba8',
        size: [gridSize, gridSize],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    if (maskCpu) {
        device.queue.writeTexture(
            { texture: maskTex },
            maskCpu.buffer,
            { bytesPerRow: gridSize * 4, rowsPerImage: gridSize },
            [gridSize, gridSize],
        );
    } else {
        device.queue.copyExternalImageToTexture({ source: bitmap }, { texture: maskTex }, [gridSize, gridSize]);
    }
    bitmap.close();
    const { orthoTex, orthoView, orthoEnabled } = await uploadOrthoArray(device, earthOrthoBlob, orthoRegBlob, orthoCoreBlob);

    const sampler = device.createSampler({
        label: 'caernarfon-gis-linear',
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
    });

    const eMin = meta.centerEasting - halfSizeM;
    const nMax = meta.centerNorthing + halfSizeM;
    const span = halfSizeM * 2;

    const lMinE = CAERNARFON_LIDAR_PATCH.minEasting;
    const lMinN = CAERNARFON_LIDAR_PATCH.minNorthing;
    const lSize = CAERNARFON_LIDAR_PATCH.sizeM;
    const lMaxN = lMinN + lSize;

    const sampleDem = (easting: number, northing: number): number => {
        const fx = ((easting - eMin) / span) * gridSize - 0.5;
        const fy = ((nMax - northing) / span) * gridSize - 0.5;
        const x0 = Math.max(0, Math.min(gridSize - 2, Math.floor(fx)));
        const y0 = Math.max(0, Math.min(gridSize - 2, Math.floor(fy)));
        const tx = Math.max(0, Math.min(1, fx - x0));
        const ty = Math.max(0, Math.min(1, fy - y0));
        const v00 = demCpu[y0 * gridSize + x0]!;
        const v10 = demCpu[y0 * gridSize + x0 + 1]!;
        const v01 = demCpu[(y0 + 1) * gridSize + x0]!;
        const v11 = demCpu[(y0 + 1) * gridSize + x0 + 1]!;
        return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty;
    };

    const sampleElevation = (easting: number, northing: number): number => {
        const baseH = sampleDem(easting, northing);
        if (!lidarCpu) return baseH;
        const lu = (easting - lMinE) / lSize;
        const lv = (lMaxN - northing) / lSize;
        if (lu <= 0 || lu >= 1 || lv <= 0 || lv >= 1) return baseH;
        // Smooth 5% border feather matching GPU `lidar_uv_spot()`
        const edge = Math.max(Math.abs(lu - 0.5), Math.abs(lv - 0.5));
        const t = Math.max(0, Math.min(1, (0.5 - edge) / 0.05));
        const w = t * t * (3 - 2 * t);
        const fx = lu * lidarGrid - 0.5;
        const fy = lv * lidarGrid - 0.5;
        const x0 = Math.max(0, Math.min(lidarGrid - 2, Math.floor(fx)));
        const y0 = Math.max(0, Math.min(lidarGrid - 2, Math.floor(fy)));
        const tx = Math.max(0, Math.min(1, fx - x0));
        const ty = Math.max(0, Math.min(1, fy - y0));
        const v00 = lidarCpu[y0 * lidarGrid + x0]!;
        const v10 = lidarCpu[y0 * lidarGrid + x0 + 1]!;
        const v01 = lidarCpu[(y0 + 1) * lidarGrid + x0]!;
        const v11 = lidarCpu[(y0 + 1) * lidarGrid + x0 + 1]!;
        const lidarH = (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty;
        return baseH * (1 - w) + lidarH * w;
    };

    const sampleLandcover = (easting: number, northing: number): readonly [number, number, number, number] => {
        if (!maskCpu) return [0, 0, 0, 0];
        const px = Math.max(0, Math.min(gridSize - 1, Math.floor(((easting - eMin) / span) * gridSize)));
        const py = Math.max(0, Math.min(gridSize - 1, Math.floor(((nMax - northing) / span) * gridSize)));
        const i = (py * gridSize + px) * 4;
        return [maskCpu[i]! / 255, maskCpu[i + 1]! / 255, maskCpu[i + 2]! / 255, maskCpu[i + 3]! / 255];
    };

    return {
        enabled: true,
        lidarEnabled,
        orthoEnabled,
        earthEnabled,
        demTex,
        demView: demTex.createView(),
        earthDemTex,
        earthDemView: earthDemTex.createView(),
        lidarTex,
        lidarView: lidarTex.createView(),
        maskTex,
        maskView: maskTex.createView(),
        orthoTex,
        orthoView,
        sampler,
        gridSize,
        halfSizeM,
        lidarMinOffsetM: [lMinE - meta.centerEasting, lMinN - meta.centerNorthing],
        lidarSizeM: lidarEnabled ? lSize : 0,
        demCpu,
        lidarCpu,
        maskCpu,
        meta,
        osmBuildings: bldJson.buildings ?? [],
        osmPolyBuildings: polyBldJson.buildings ?? [],
        osmRoads: roadsJson.roads ?? [],
        osmHistoric: histJson,
        sampleElevation,
        sampleLandcover,
        destroy() {
            demTex.destroy();
            earthDemTex.destroy();
            lidarTex.destroy();
            maskTex.destroy();
            orthoTex.destroy();
        },
    };
}
