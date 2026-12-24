/**
 * WHY: builds the geographically snapped, true 1:1 scale 4-Era Caernarfon & Segontium (North Wales)
 * Historical GIS Temporal Twin directly onto real 1.0 m Welsh Government airborne LiDAR DTM
 * (`lidar_1m.bin`), 64 km Eryri/Snowdonia DEM (`dem.bin`), Copernicus Sentinel-2 L2A satellite
 * orthophotos (`ortho_core.jpg` + `ortho_regional.jpg`), and complete OpenStreetMap true-polygon
 * vectors (`osm-buildings-poly.json`, `osm-roads.json`, `osm-historic.json`):
 *  - True 2D ear-clipping polygon building extrusion (all 2,073 real OSM footprints, never bounding boxes!)
 *  - Continuous 5-vertex cambered terrain-draped ribbon roads with buried embankment verges (zero blocky boxes!)
 *  - All 9 Caernarfon Castle towers, 238-vertex Town Walls & gates, Pont yr Aber Swing Bridge,
 *    North-bank Slate Quay, North Victoria Dock & Segontium Fort snapped to surveyed EPSG:27700 coordinates!
 */
import type { Vec3 } from '../camera.ts';
import {
    CAERNARFON_LANDMARKS,
    bngTangentBasis,
    bngToPlanetWorld,
} from '../gis/bng.ts';
import type { GisGpuResources, OsmPolyBuilding } from '../gis/terrainData.ts';
import type { PropInstance, PropMeshData } from '../gpu/props.ts';
import { MeshBuilder, hexColor, type PropMaterial } from './meshKit.ts';

export type HistoricalEra = 'roman_200ad' | 'medieval_1315ad' | 'victorian_1890' | 'modern_2026';

export interface GisLayerVisibility {
    forest: boolean;
    structures: boolean;
    roads: boolean;
    water: boolean;
    labels: boolean;
}

export const DEFAULT_LAYER_VISIBILITY: GisLayerVisibility = {
    forest: true,
    structures: true,
    roads: true,
    water: true,
    labels: true,
};

export interface EraShaderWeights {
    readonly eraForest: number;
    readonly eraPasture: number;
    readonly eraUrban: number;
    readonly eraIndustrial: number;
    readonly eraOrtho: number;
    readonly defaultHours: number;
    readonly label: string;
    readonly subtitle: string;
}

export const ERA_CONFIG: Readonly<Record<HistoricalEra, EraShaderWeights>> = {
    roman_200ad: {
        eraForest: 1.0,
        eraPasture: 0.14,
        eraUrban: 0.06,
        eraIndustrial: 0.0,
        eraOrtho: 0.0,
        defaultHours: 15.6,
        label: '200 AD · Roman Segontium',
        subtitle: 'Auxiliary hilltop fort (164×138 m), Sarn Helen ribbon road, timber vicus & Welsh oak woodland',
    },
    medieval_1315ad: {
        eraForest: 0.28,
        eraPasture: 0.94,
        eraUrban: 0.44,
        eraIndustrial: 0.0,
        eraOrtho: 0.0,
        defaultHours: 16.0,
        label: '1315 AD · Edwardian Caernarfon',
        subtitle: 'Surveyed Caernarfon Castle, OSM town walls, planned burgage street grid & medieval stone bridge',
    },
    victorian_1890: {
        eraForest: 0.16,
        eraPasture: 0.62,
        eraUrban: 0.80,
        eraIndustrial: 1.0,
        eraOrtho: 0.0,
        defaultHours: 15.4,
        label: '1890 · Victorian Slate Port',
        subtitle: 'North-bank Slate Quay (Cei Llechi), Victoria Dock, Aber Swing Bridge & Dinorwig narrow-gauge rail',
    },
    modern_2026: {
        eraForest: 0.12,
        eraPasture: 0.30,
        eraUrban: 0.96,
        eraIndustrial: 0.45,
        eraOrtho: 1.0,
        defaultHours: 14.9,
        label: '2026 · Modern (Satellite + OSM/MVT)',
        subtitle: 'Whole-Planet Earth + 64 km Wales + 1 m LiDAR DSM + 2,672 surveyed buildings with facade PBR & pitched roofs',
    },
};

export interface CameraBookmark {
    readonly id: 'walk_castle' | 'walk_segontium' | 'walk_seiont' | 'castle' | 'segontium' | 'snowdonia' | 'regional';
    readonly label: string;
    readonly shortLabel: string;
    readonly walking?: boolean;
    /** [easting, northing, heightAboveLocalGroundM (if walking) OR absoluteAltODN (if aerial)] */
    readonly eyeBng: readonly [number, number, number];
    readonly lookBng: readonly [number, number, number];
}

export const CAERNARFON_BOOKMARKS: readonly CameraBookmark[] = [
    {
        id: 'walk_castle',
        label: 'Castle & Quay (Ground Walk)',
        shortLabel: 'Walk: Castle',
        walking: true,
        eyeBng: [247642, 362562, 2.5],
        lookBng: [247765, 362655, 13.5],
    },
    {
        id: 'walk_segontium',
        label: 'Segontium Gate (Ground Walk)',
        shortLabel: 'Walk: Segontium',
        walking: true,
        eyeBng: [248418, 362312, 2.2],
        lookBng: [248505, 362388, 5.5],
    },
    {
        id: 'walk_seiont',
        label: 'Seiont Bank (Ground Walk)',
        shortLabel: 'Walk: Seiont',
        walking: true,
        eyeBng: [247914, 362408, 2.5],
        lookBng: [247958, 362468, 5.0],
    },
    {
        id: 'castle',
        label: 'Castle & Harbour Overlook',
        shortLabel: 'Castle Air',
        eyeBng: [247465, 362420, 74],
        lookBng: [247825, 362700, 18],
    },
    {
        id: 'segontium',
        label: 'Segontium Ridge Overlook',
        shortLabel: 'Segontium Air',
        eyeBng: [248290, 362195, 128],
        lookBng: [248525, 362410, 46],
    },
    {
        id: 'snowdonia',
        label: 'Eryri / Snowdonia Panorama',
        shortLabel: 'Snowdonia',
        eyeBng: [246580, 363010, 365],
        lookBng: [249650, 361680, 70],
    },
    {
        id: 'regional',
        label: 'Menai Strait, Anglesey & Snowdonia (Regional)',
        shortLabel: 'Menai / Wales',
        eyeBng: [238800, 355200, 14500],
        lookBng: [250500, 364800, 200],
    },
];

export interface ProvenanceLabel {
    readonly id: string;
    readonly title: string;
    readonly bng: string;
    readonly detail: string;
    readonly position: Vec3;
    readonly accent: string;
}

/** Surveyed interior boundary of Muriau Tref Caernarfon (from OSM citywalls circuit). */
export const WALLED_TOWN_INTERIOR: ReadonlyArray<readonly [number, number]> = [
    [247710, 362667], [247694, 362737], [247704, 362811], [247712, 362830],
    [247722, 362890], [247739, 362957], [247774, 362954], [247814, 362936],
    [247868, 362903], [247893, 362882], [247908, 362821], [247914, 362766],
    [247867, 362708], [247865, 362660],
];

export function pointInPolygon2D(px: number, py: number, ring: ReadonlyArray<readonly [number, number]>): boolean {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const [xi, yi] = ring[i]!;
        const [xj, yj] = ring[j]!;
        if ((yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi) {
            inside = !inside;
        }
    }
    return inside;
}

function seeded(seed: number): () => number {
    let s = (seed >>> 0) || 1;
    return () => {
        s = (s * 1664525 + 1013904223) >>> 0;
        return s / 4294967296;
    };
}

const unit = (v: Vec3): Vec3 => {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
};

const cross = (a: Vec3, b: Vec3): Vec3 => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];

const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** 2D polygon signed area (>0 = CCW in (E, N)). */
function signedArea2D(ring: ReadonlyArray<readonly [number, number]>): number {
    let a = 0;
    for (let i = 0; i < ring.length; i++) {
        const [x0, y0] = ring[i]!;
        const [x1, y1] = ring[(i + 1) % ring.length]!;
        a += x0 * y1 - x1 * y0;
    }
    return a * 0.5;
}

/** Zero-dependency 2D ear-clipping triangulator for arbitrary simple convex & concave OSM building footprints. */
function triangulatePolygon2D(rawRing: ReadonlyArray<readonly [number, number]>): number[] {
    const n = rawRing.length;
    if (n < 3) return [];
    if (n === 3) return [0, 1, 2];

    const ccw = signedArea2D(rawRing) >= 0;
    const idx = Array.from({ length: n }, (_, i) => (ccw ? i : n - 1 - i));
    const tris: number[] = [];

    const cross2 = (ax: number, ay: number, bx: number, by: number, cx: number, cy: number) =>
        (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);

    const pointInTri = (px: number, py: number, ax: number, ay: number, bx: number, by: number, cx: number, cy: number) => {
        const c1 = cross2(ax, ay, bx, by, px, py);
        const c2 = cross2(bx, by, cx, cy, px, py);
        const c3 = cross2(cx, cy, ax, ay, px, py);
        return c1 >= -1e-6 && c2 >= -1e-6 && c3 >= -1e-6;
    };

    let guard = n * n;
    while (idx.length > 3 && guard-- > 0) {
        let clipped = false;
        const m = idx.length;
        for (let i = 0; i < m; i++) {
            const ia = idx[(i + m - 1) % m]!;
            const ib = idx[i]!;
            const ic = idx[(i + 1) % m]!;
            const [ax, ay] = rawRing[ia]!;
            const [bx, by] = rawRing[ib]!;
            const [cx, cy] = rawRing[ic]!;
            if (cross2(ax, ay, bx, by, cx, cy) <= 1e-6) continue; // reflex or collinear

            let hasInside = false;
            for (let j = 0; j < m; j++) {
                const ij = idx[j]!;
                if (ij === ia || ij === ib || ij === ic) continue;
                const [px, py] = rawRing[ij]!;
                if (pointInTri(px, py, ax, ay, bx, by, cx, cy)) {
                    hasInside = true;
                    break;
                }
            }
            if (!hasInside) {
                tris.push(ia, ib, ic);
                idx.splice(i, 1);
                clipped = true;
                break;
            }
        }
        if (!clipped) break;
    }
    if (idx.length === 3) tris.push(idx[0]!, idx[1]!, idx[2]!);
    return tris;
}

/** Check if a simple 2D polygon is strictly convex. */
function isConvex2D(ring: ReadonlyArray<readonly [number, number]>): boolean {
    const n = ring.length;
    if (n < 3 || n > 12) return false;
    let sign = 0;
    for (let i = 0; i < n; i++) {
        const [ax, ay] = ring[i]!;
        const [bx, by] = ring[(i + 1) % n]!;
        const [cx, cy] = ring[(i + 2) % n]!;
        const c = (bx - ax) * (cy - by) - (by - ay) * (cx - bx);
        if (Math.abs(c) < 1e-4) continue;
        const s = c > 0 ? 1 : -1;
        if (sign === 0) sign = s;
        else if (sign !== s) return false;
    }
    return sign !== 0;
}

interface Obb2D {
    ux: number; uy: number; // unit LONG ridge axis in (E, N)
    vx: number; vy: number; // unit SHORT span axis in (E, N)
    uMin: number; uMax: number;
    vMin: number; vMax: number;
    lenU: number; lenV: number;
    area: number;
}

/** Exact minimum-area oriented bounding box (OBB) for true principal-axis pitched roofs on terraces & cottages. */
function computeMinAreaObb2D(ring: ReadonlyArray<readonly [number, number]>): Obb2D {
    let bestArea = Infinity;
    let best: Obb2D = { ux: 1, uy: 0, vx: 0, vy: 1, uMin: 0, uMax: 1, vMin: 0, vMax: 1, lenU: 1, lenV: 1, area: 1 };
    const n = ring.length;
    const step = n > 20 ? Math.ceil(n / 16) : 1;
    for (let i = 0; i < n; i += step) {
        const [x0, y0] = ring[i]!;
        const [x1, y1] = ring[(i + 1) % n]!;
        const dx = x1 - x0;
        const dy = y1 - y0;
        const len = Math.hypot(dx, dy);
        if (len < 0.25) continue;
        const ax = dx / len, ay = dy / len;
        const bx = -ay, by = ax;
        let aMin = Infinity, aMax = -Infinity, bMin = Infinity, bMax = -Infinity;
        for (const [px, py] of ring) {
            const pa = px * ax + py * ay;
            const pb = px * bx + py * by;
            if (pa < aMin) aMin = pa;
            if (pa > aMax) aMax = pa;
            if (pb < bMin) bMin = pb;
            if (pb > bMax) bMax = pb;
        }
        const lenA = aMax - aMin;
        const lenB = bMax - bMin;
        const area = lenA * lenB;
        if (area < bestArea) {
            bestArea = area;
            if (lenA >= lenB) {
                best = { ux: ax, uy: ay, vx: bx, vy: by, uMin: aMin, uMax: aMax, vMin: bMin, vMax: bMax, lenU: lenA, lenV: lenB, area };
            } else {
                best = { ux: bx, uy: by, vx: -ax, vy: -ay, uMin: bMin, uMax: bMax, vMin: -aMax, vMax: -aMin, lenU: lenB, lenV: lenA, area };
            }
        }
    }
    return best;
}

// Authentic, muted North Wales architectural & landscape PBR materials (zero toy-like saturation!)
const MAT = {
    romanStone: { color: hexColor(0x9e9078), roughness: 0.90, metallic: 0.0 } as PropMaterial,
    romanDarkStone: { color: hexColor(0x696052), roughness: 0.92, metallic: 0.0 } as PropMaterial,
    romanPlaster: { color: hexColor(0xcfc2a9), roughness: 0.87, metallic: 0.0 } as PropMaterial,
    terracotta: { color: hexColor(0xa14931), roughness: 0.80, metallic: 0.02 } as PropMaterial,
    thatch: { color: hexColor(0x837049), roughness: 0.94, metallic: 0.0 } as PropMaterial,
    oakTimber: { color: hexColor(0x4b3522), roughness: 0.89, metallic: 0.0 } as PropMaterial,
    weatheredTimber: { color: hexColor(0x604c38), roughness: 0.90, metallic: 0.0 } as PropMaterial,
    mossyRuin: { color: hexColor(0x676d55), roughness: 0.94, metallic: 0.0 } as PropMaterial,
    dryStoneWall: { color: hexColor(0x706e68), roughness: 0.92, metallic: 0.0 } as PropMaterial,
    edwardLimestone: { color: hexColor(0xb6ac98), roughness: 0.88, metallic: 0.0 } as PropMaterial,
    edwardBand: { color: hexColor(0x6e6454), roughness: 0.90, metallic: 0.0 } as PropMaterial,
    castleDark: { color: hexColor(0x524c44), roughness: 0.92, metallic: 0.0 } as PropMaterial,
    darkRecess: { color: hexColor(0x1b1e23), roughness: 0.95, metallic: 0.0 } as PropMaterial,
    welshSlate: { color: hexColor(0x2a313e), roughness: 0.74, metallic: 0.06 } as PropMaterial,
    slateRoofDark: { color: hexColor(0x232934), roughness: 0.76, metallic: 0.05 } as PropMaterial,
    slateRoofMid: { color: hexColor(0x343c4a), roughness: 0.78, metallic: 0.04 } as PropMaterial,
    blueSlateStack: { color: hexColor(0x475164), roughness: 0.68, metallic: 0.08 } as PropMaterial,
    victorianBrick: { color: hexColor(0x7c4a3c), roughness: 0.87, metallic: 0.0 } as PropMaterial,
    welshRender: { color: hexColor(0xc5bfb3), roughness: 0.86, metallic: 0.0 } as PropMaterial,
    welshRenderWarm: { color: hexColor(0xbdb4a4), roughness: 0.87, metallic: 0.0 } as PropMaterial,
    welshRenderCream: { color: hexColor(0xd2cab9), roughness: 0.86, metallic: 0.0 } as PropMaterial,
    welshRenderSlate: { color: hexColor(0xaab3b8), roughness: 0.86, metallic: 0.0 } as PropMaterial,
    welshRenderOchre: { color: hexColor(0xc4ae8a), roughness: 0.86, metallic: 0.0 } as PropMaterial,
    welshStone: { color: hexColor(0x7c7870), roughness: 0.90, metallic: 0.0 } as PropMaterial,
    modernConcrete: { color: hexColor(0x9a9894), roughness: 0.86, metallic: 0.0 } as PropMaterial,
    cobbleRoad: { color: hexColor(0x756d60), roughness: 0.89, metallic: 0.0 } as PropMaterial,
    earthTrack: { color: hexColor(0x6a5a44), roughness: 0.94, metallic: 0.0 } as PropMaterial,
    roadVerge: { color: hexColor(0x585b42), roughness: 0.95, metallic: 0.0 } as PropMaterial,
    asphaltRoad: { color: hexColor(0x32363d), roughness: 0.85, metallic: 0.0 } as PropMaterial,
    ironDark: { color: hexColor(0x282e36), roughness: 0.42, metallic: 0.82 } as PropMaterial,
    brass: { color: hexColor(0xc59a3d), roughness: 0.32, metallic: 0.84 } as PropMaterial,
    steamRed: { color: hexColor(0x8e2621), roughness: 0.44, metallic: 0.32 } as PropMaterial,
    sailCloth: { color: hexColor(0xddd0b6), roughness: 0.92, metallic: 0.0 } as PropMaterial,
    bannerRed: { color: hexColor(0x96241d), roughness: 0.88, metallic: 0.0 } as PropMaterial,
    gorseYellow: { color: hexColor(0x948725), roughness: 0.90, metallic: 0.0 } as PropMaterial,
    bracken: { color: hexColor(0x3a4d23), roughness: 0.92, metallic: 0.0 } as PropMaterial,
    reedGreen: { color: hexColor(0x3c552a), roughness: 0.90, metallic: 0.0 } as PropMaterial,
    warmGlow: { color: hexColor(0xffe1a8), roughness: 0.20, metallic: 0.0, emissive: [3.0, 1.75, 0.60] as const } as PropMaterial,
    torchFire: { color: hexColor(0xffb04a), roughness: 0.15, metallic: 0.0, emissive: [6.5, 3.0, 0.70] as const } as PropMaterial,
};

// ---------------------------------------------------------------------------
// World-space BNG Geometry Builder with True-Polygon Extrusion & Smooth Ribbons
// ---------------------------------------------------------------------------
class BngWorldBuilder {
    readonly mb = new MeshBuilder();
    readonly origin: Vec3;

    constructor(originE: number, originN: number, gis: GisGpuResources) {
        const alt = gis.sampleElevation(originE, originN);
        this.origin = bngToPlanetWorld(originE, originN, alt);
    }

    relBng(e: number, n: number, alt: number): Vec3 {
        const wp = bngToPlanetWorld(e, n, alt);
        return [wp[0] - this.origin[0], wp[1] - this.origin[1], wp[2] - this.origin[2]];
    }

    addOutwardQuad(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, n: Vec3, mat: PropMaterial): void {
        const e1: Vec3 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        const e2: Vec3 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        const flip = dot(cross(e1, e2), n) < 0;
        const i0 = this.mb.pushVertex(p0, n, mat);
        const i1 = this.mb.pushVertex(flip ? p3 : p1, n, mat);
        const i2 = this.mb.pushVertex(p2, n, mat);
        const i3 = this.mb.pushVertex(flip ? p1 : p3, n, mat);
        this.mb.addQuad(i0, i1, i2, i3);
    }

    addOutwardTri(p0: Vec3, p1: Vec3, p2: Vec3, n: Vec3, mat: PropMaterial): void {
        const e1: Vec3 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        const e2: Vec3 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        const flip = dot(cross(e1, e2), n) < 0;
        const i0 = this.mb.pushVertex(p0, n, mat);
        const i1 = this.mb.pushVertex(flip ? p2 : p1, n, mat);
        const i2 = this.mb.pushVertex(flip ? p1 : p2, n, mat);
        this.mb.addTri(i0, i1, i2);
    }

    addSmoothOutwardQuad(
        p0: Vec3, n0: Vec3, p1: Vec3, n1: Vec3, p2: Vec3, n2: Vec3, p3: Vec3, n3: Vec3,
        mat: PropMaterial,
    ): void {
        this.addUvQuad(p0, n0, mat, p1, n1, mat, p2, n2, mat, p3, n3, mat);
    }

    addUvQuad(
        p0: Vec3, n0: Vec3, m0: PropMaterial,
        p1: Vec3, n1: Vec3, m1: PropMaterial,
        p2: Vec3, n2: Vec3, m2: PropMaterial,
        p3: Vec3, n3: Vec3, m3: PropMaterial,
    ): void {
        const e1: Vec3 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        const e2: Vec3 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        const avgN: Vec3 = [n0[0] + n1[0] + n2[0] + n3[0], n0[1] + n1[1] + n2[1] + n3[1], n0[2] + n1[2] + n2[2] + n3[2]];
        const flip = dot(cross(e1, e2), avgN) < 0;
        const i0 = this.mb.pushVertex(p0, n0, m0);
        const i1 = this.mb.pushVertex(flip ? p3 : p1, flip ? n3 : n1, flip ? m3 : m1);
        const i2 = this.mb.pushVertex(p2, n2, m2);
        const i3 = this.mb.pushVertex(flip ? p1 : p3, flip ? n1 : n3, flip ? m1 : m3);
        this.mb.addQuad(i0, i1, i2, i3);
    }

    addSmoothOutwardTri(
        p0: Vec3, n0: Vec3, p1: Vec3, n1: Vec3, p2: Vec3, n2: Vec3,
        mat: PropMaterial,
    ): void {
        const e1: Vec3 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        const e2: Vec3 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        const avgN: Vec3 = [n0[0] + n1[0] + n2[0], n0[1] + n1[1] + n2[1], n0[2] + n1[2] + n2[2]];
        const flip = dot(cross(e1, e2), avgN) < 0;
        const i0 = this.mb.pushVertex(p0, n0, mat);
        const i1 = this.mb.pushVertex(flip ? p2 : p1, flip ? n2 : n1, mat);
        const i2 = this.mb.pushVertex(flip ? p1 : p2, flip ? n1 : n2, mat);
        this.mb.addTri(i0, i1, i2);
    }

    /**
     * Extrude an EXACT 2D OpenStreetMap / Overture Maps building polygon (arbitrary convex or concave L/U-shape!)
     * with:
     *  - Foundation skirt sunk into steep LiDAR hillsides
     *  - Exact per-edge architectural facade PBR encoding (multi-storey recessed sash windows, frames, sills,
     *    lintels, heritage front doors, commercial shopfronts & medieval half-timbering — 0 extra triangles!)
     *  - True principal-axis pitched Welsh slate hip/gable roofs calibrated to exact 1.0 m airborne LiDAR DSM
     *    ridge heights (never pointy pyramids on long terraces!), plus raised stone parapets on complex/flat blocks!
     */
    addBngExtrudedPolygon(
        ringIn: ReadonlyArray<readonly [number, number]>,
        gis: GisGpuResources,
        heightM: number,
        wallMat: PropMaterial,
        roofMat: PropMaterial,
        opts: { pitchMaxM?: number; ridgeM?: number; flatOnly?: boolean; facadeStyle?: 1 | 2 | 3 | 4 | 5; edgeRoles?: string } = {},
    ): void {
        const n = ringIn.length;
        if (n < 3) return;
        const wasCcw = signedArea2D(ringIn) >= 0;
        const ring = wasCcw ? ringIn : [...ringIn].reverse();
        const area = Math.abs(signedArea2D(ring));
        if (area < 5) return;

        let minG = Infinity;
        let sumG = 0;
        let ce = 0, cn = 0;
        for (const [e, nn] of ring) {
            const g = gis.sampleElevation(e, nn);
            if (g < minG) minG = g;
            sumG += g;
            ce += e;
            cn += nn;
        }
        ce /= n;
        cn /= n;
        const avgG = sumG / n;
        if (avgG < 0.75) return;

        const baseAlt = minG - 2.6;
        const eaveAlt = avgG + heightM;
        const baseRelY = baseAlt - avgG;
        const [east, up, north] = bngTangentBasis(ce, cn);

        const bots: Vec3[] = new Array(n);
        const tops: Vec3[] = new Array(n);
        for (let i = 0; i < n; i++) {
            const [e, nn] = ring[i]!;
            bots[i] = this.relBng(e, nn, baseAlt);
            tops[i] = this.relBng(e, nn, eaveAlt);
        }

        const fStyle = opts.facadeStyle ?? 0;
        const edgeRoles = opts.edgeRoles;

        // Exact vertical perimeter walls tracing every real OSM/MVT edge, carrying exact facade UV + party/street role!
        for (let i = 0; i < n; i++) {
            const j = (i + 1) % n;
            const [e0, n0] = ring[i]!;
            const [e1, n1] = ring[j]!;
            const de = e1 - e0;
            const dn = n1 - n0;
            const len = Math.hypot(de, dn);
            if (len < 0.15) continue;
            // For CCW ring in (E, N), outward normal to edge (de, dn) is (+dn, -de)
            const oe = dn / len;
            const on = -de / len;
            const nOut = unit([
                east[0] * oe + north[0] * on,
                east[1] * oe + north[1] * on,
                east[2] * oe + north[2] * on,
            ]);
            if (fStyle > 0) {
                const p0 = bots[i]!, p1 = bots[j]!, p2 = tops[j]!, p3 = tops[i]!;
                const edgeLen = Math.max(0.25, len);
                // Role encoding: -style = street frontage (doors/shopfronts), -(style+0.25) = open side/rear, -(style+0.50) = party wall (solid!)
                const rChar = edgeRoles && edgeRoles.length === n ? edgeRoles[wasCcw ? i : (n - 2 - i + n) % n] : 's';
                const roleOff = rChar === 'p' ? 0.50 : rChar === 'o' ? 0.25 : 0.0;
                const tag = -(fStyle + roleOff);
                const m0: PropMaterial = { color: wallMat.color, roughness: edgeLen, metallic: tag, emissive: [0, baseRelY, heightM] };
                const m1: PropMaterial = { color: wallMat.color, roughness: edgeLen, metallic: tag, emissive: [edgeLen, baseRelY, heightM] };
                const m2: PropMaterial = { color: wallMat.color, roughness: edgeLen, metallic: tag, emissive: [edgeLen, heightM, heightM] };
                const m3: PropMaterial = { color: wallMat.color, roughness: edgeLen, metallic: tag, emissive: [0, heightM, heightM] };
                const e1v: Vec3 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                const e2v: Vec3 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                const flip = dot(cross(e1v, e2v), nOut) < 0;
                const i0 = this.mb.pushVertex(p0, nOut, m0);
                const i1 = this.mb.pushVertex(flip ? p3 : p1, nOut, flip ? m3 : m1);
                const i2 = this.mb.pushVertex(p2, nOut, m2);
                const i3 = this.mb.pushVertex(flip ? p1 : p3, nOut, flip ? m1 : m3);
                this.mb.addQuad(i0, i1, i2, i3);
            } else {
                this.addOutwardQuad(bots[i]!, bots[j]!, tops[j]!, tops[i]!, nOut, wallMat);
            }
        }

        const obb = computeMinAreaObb2D(ring);
        const rectFill = area / Math.max(obb.area, 1e-3);
        const measuredRidge = opts.ridgeM ?? 0;
        const defaultRise = Math.min(opts.pitchMaxM ?? 2.6, Math.max(1.10, obb.lenV * 0.24));
        const ridgeRise = measuredRidge > 0.65
            ? Math.min(measuredRidge, Math.max(1.15, obb.lenV * 0.42))
            : defaultRise;

        const faceUpNormal = (a: Vec3, b: Vec3, c: Vec3): Vec3 => {
            const e1: Vec3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            const e2: Vec3 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            const fn = unit(cross(e1, e2));
            return dot(fn, up) < 0 ? [-fn[0], -fn[1], -fn[2]] : fn;
        };

        // 1) Exact 4-vertex convex cottages & terrace blocks -> watertight principal-axis hipped Welsh slate roof!
        if (!opts.flatOnly && n === 4 && isConvex2D(ring) && obb.lenV >= 2.6 && obb.lenV <= 19.0 && rectFill >= 0.76) {
            const d01 = Math.hypot(ring[1]![0] - ring[0]![0], ring[1]![1] - ring[0]![1]);
            const d12 = Math.hypot(ring[2]![0] - ring[1]![0], ring[2]![1] - ring[1]![1]);
            const rot = d01 >= d12 ? 0 : 1;
            const r0 = ring[rot]!, r1 = ring[(rot + 1) % 4]!, r2 = ring[(rot + 2) % 4]!, r3 = ring[(rot + 3) % 4]!;
            const t0 = tops[rot]!, t1 = tops[(rot + 1) % 4]!, t2 = tops[(rot + 2) % 4]!, t3 = tops[(rot + 3) % 4]!;
            const mAe = 0.5 * (r3[0] + r0[0]), mAn = 0.5 * (r3[1] + r0[1]);
            const mBe = 0.5 * (r1[0] + r2[0]), mBn = 0.5 * (r1[1] + r2[1]);
            const ridgeLen = Math.hypot(mBe - mAe, mBn - mAn);
            const spanW = Math.hypot(r3[0] - r0[0], r3[1] - r0[1]);
            const hipFrac = Math.min(0.28, (spanW * 0.28) / Math.max(ridgeLen, 0.5));
            const rA = this.relBng(mAe + (mBe - mAe) * hipFrac, mAn + (mBn - mAn) * hipFrac, eaveAlt + ridgeRise);
            const rB = this.relBng(mBe - (mBe - mAe) * hipFrac, mBn - (mBn - mAn) * hipFrac, eaveAlt + ridgeRise);

            this.addOutwardQuad(t0, t1, rB, rA, faceUpNormal(t0, t1, rB), roofMat);
            this.addOutwardQuad(t2, t3, rA, rB, faceUpNormal(t2, t3, rA), roofMat);
            this.addOutwardTri(t1, t2, rB, faceUpNormal(t1, t2, rB), roofMat);
            this.addOutwardTri(t3, t0, rA, faceUpNormal(t3, t0, rA), roofMat);
        } else if (!opts.flatOnly && n >= 5 && n <= 40 && obb.lenV >= 2.8 && obb.lenV <= 16.5 && rectFill >= 0.91) {
            // 2) Strictly straight multi-vertex rectangular terrace rows (rectFill >= 0.91 so bent/L-shaped terraces NEVER overhang into neighbors!)
            const tris = triangulatePolygon2D(ring);
            for (let t = 0; t < tris.length; t += 3) {
                this.addOutwardTri(tops[tris[t]!]!, tops[tris[t + 1]!]!, tops[tris[t + 2]!]!, up, roofMat);
            }
            const toEn = (u: number, v: number): [number, number] => [
                u * obb.ux + v * obb.vx,
                u * obb.uy + v * obb.vy,
            ];
            const vMid = 0.5 * (obb.vMin + obb.vMax);
            const hipInset = Math.min(obb.lenV * 0.28, obb.lenU * 0.22);
            const [c0e, c0n] = toEn(obb.uMin, obb.vMin);
            const [c1e, c1n] = toEn(obb.uMax, obb.vMin);
            const [c2e, c2n] = toEn(obb.uMax, obb.vMax);
            const [c3e, c3n] = toEn(obb.uMin, obb.vMax);
            const [rAe, rAn] = toEn(obb.uMin + hipInset, vMid);
            const [rBe, rBn] = toEn(obb.uMax - hipInset, vMid);
            const p0 = this.relBng(c0e, c0n, eaveAlt - 0.03);
            const p1 = this.relBng(c1e, c1n, eaveAlt - 0.03);
            const p2 = this.relBng(c2e, c2n, eaveAlt - 0.03);
            const p3 = this.relBng(c3e, c3n, eaveAlt - 0.03);
            const rA = this.relBng(rAe, rAn, eaveAlt + ridgeRise);
            const rB = this.relBng(rBe, rBn, eaveAlt + ridgeRise);

            this.addOutwardQuad(p0, p1, rB, rA, faceUpNormal(p0, p1, rB), roofMat);
            this.addOutwardQuad(p2, p3, rA, rB, faceUpNormal(p2, p3, rA), roofMat);
            this.addOutwardTri(p1, p2, rB, faceUpNormal(p1, p2, rB), roofMat);
            this.addOutwardTri(p3, p0, rA, faceUpNormal(p3, p0, rA), roofMat);
        } else {
            // 3) Complex L/U-shaped, irregular, or wide commercial/civic roofs -> earcut slate roof + raised masonry parapet rim!
            const tris = triangulatePolygon2D(ring);
            for (let t = 0; t < tris.length; t += 3) {
                this.addOutwardTri(tops[tris[t]!]!, tops[tris[t + 1]!]!, tops[tris[t + 2]!]!, up, roofMat);
            }
            const parapetTops: Vec3[] = new Array(n);
            for (let i = 0; i < n; i++) {
                const [e, nn] = ring[i]!;
                parapetTops[i] = this.relBng(e, nn, eaveAlt + 0.36);
            }
            for (let i = 0; i < n; i++) {
                const j = (i + 1) % n;
                const [e0, n0] = ring[i]!;
                const [e1, n1] = ring[j]!;
                const len = Math.hypot(e1 - e0, n1 - n0);
                if (len < 0.25) continue;
                const oe = (n1 - n0) / len;
                const on = -(e1 - e0) / len;
                const nOut = unit([east[0] * oe + north[0] * on, east[1] * oe + north[1] * on, east[2] * oe + north[2] * on]);
                this.addOutwardQuad(tops[i]!, tops[j]!, parapetTops[j]!, parapetTops[i]!, nOut, MAT.slateRoofDark);
                this.addOutwardQuad(parapetTops[j]!, parapetTops[i]!, tops[i]!, tops[j]!, [-nOut[0], -nOut[1], -nOut[2]], MAT.slateRoofDark);
            }
        }
    }

    addBngBox(
        e: number, n: number, baseAlt: number,
        w: number, h: number, d: number,
        yaw: number, mat: PropMaterial, centerOffsetY = h * 0.5,
    ): void {
        const center = bngToPlanetWorld(e, n, baseAlt + centerOffsetY);
        const [east, up, north] = bngTangentBasis(e, n);
        const c = Math.cos(yaw), s = Math.sin(yaw);
        const rx: Vec3 = [east[0] * c - north[0] * s, east[1] * c - north[1] * s, east[2] * c - north[2] * s];
        const rz: Vec3 = [east[0] * s + north[0] * c, east[1] * s + north[1] * c, east[2] * s + north[2] * c];
        this.addOrientedBox(center, rx, up, rz, w, h, d, mat);
    }

    addBngFoliageCluster(
        e: number, n: number, centerAlt: number,
        rxM: number, ryM: number, rzM: number,
        mat: PropMaterial, yaw = 0,
    ): void {
        const center = bngToPlanetWorld(e, n, centerAlt);
        const [east, up, north] = bngTangentBasis(e, n);
        const c = Math.cos(yaw), s = Math.sin(yaw);
        const ax: Vec3 = [east[0] * c - north[0] * s, east[1] * c - north[1] * s, east[2] * c - north[2] * s];
        const az: Vec3 = [east[0] * s + north[0] * c, east[1] * s + north[1] * c, east[2] * s + north[2] * c];
        const cx = center[0] - this.origin[0];
        const cy = center[1] - this.origin[1];
        const cz = center[2] - this.origin[2];

        const segs = 9;
        const rings = 5;
        const ptAt = (latIdx: number, lonIdx: number): { p: Vec3; n: Vec3 } => {
            const phi = (latIdx / rings) * Math.PI;
            const theta = (lonIdx / segs) * Math.PI * 2;
            const sp = Math.sin(phi), cp = Math.cos(phi);
            const ct = Math.cos(theta), st = Math.sin(theta);
            const lump = 1.0 + 0.12 * Math.sin(theta * 3.0 + yaw) * sp + 0.08 * Math.cos(phi * 2.0 + theta * 2.0);
            const lx = sp * ct * rxM * lump;
            const ly = cp * ryM * (0.94 + 0.08 * lump);
            const lz = sp * st * rzM * lump;
            const p: Vec3 = [
                cx + ax[0] * lx + up[0] * ly + az[0] * lz,
                cy + ax[1] * lx + up[1] * ly + az[1] * lz,
                cz + ax[2] * lx + up[2] * ly + az[2] * lz,
            ];
            const nVec = unit([
                ax[0] * (sp * ct) + up[0] * cp + az[0] * (sp * st),
                ax[1] * (sp * ct) + up[1] * cp + az[1] * (sp * st),
                ax[2] * (sp * ct) + up[2] * cp + az[2] * (sp * st),
            ]);
            return { p, n: nVec };
        };

        for (let r = 0; r < rings; r++) {
            for (let k = 0; k < segs; k++) {
                const a = ptAt(r, k);
                const b = ptAt(r, k + 1);
                const d = ptAt(r + 1, k + 1);
                const ePt = ptAt(r + 1, k);
                if (r === 0) this.addSmoothOutwardTri(a.p, a.n, ePt.p, ePt.n, d.p, d.n, mat);
                else if (r === rings - 1) this.addSmoothOutwardTri(a.p, a.n, ePt.p, ePt.n, b.p, b.n, mat);
                else this.addSmoothOutwardQuad(a.p, a.n, ePt.p, ePt.n, d.p, d.n, b.p, b.n, mat);
            }
        }
    }

    addBngBeam(
        e0: number, n0: number, alt0: number,
        e1: number, n1: number, alt1: number,
        thickness: number, mat: PropMaterial,
    ): void {
        const p0 = bngToPlanetWorld(e0, n0, alt0);
        const p1 = bngToPlanetWorld(e1, n1, alt1);
        const dx = p1[0] - p0[0], dy = p1[1] - p0[1], dz = p1[2] - p0[2];
        const len = Math.hypot(dx, dy, dz);
        if (len < 0.1) return;
        const fwd = unit([dx, dy, dz]);
        const upRef = unit(p0);
        const side = Math.abs(dot(fwd, upRef)) > 0.95
            ? unit(cross(fwd, bngTangentBasis(e0, n0)[0]))
            : unit(cross(fwd, upRef));
        const perp = unit(cross(side, fwd));
        const mid: Vec3 = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2])];
        this.addOrientedBox(mid, side, perp, fwd, thickness, thickness, len, mat);
    }

    addBngGableRoof(
        e: number, n: number, eaveAlt: number,
        w: number, d: number, rise: number,
        yaw: number, mat: PropMaterial, overhang = 0.32,
    ): void {
        const [east, up, north] = bngTangentBasis(e, n);
        const c = Math.cos(yaw), s = Math.sin(yaw);
        const rx: Vec3 = [east[0] * c - north[0] * s, east[1] * c - north[1] * s, east[2] * c - north[2] * s];
        const rz: Vec3 = [east[0] * s + north[0] * c, east[1] * s + north[1] * c, east[2] * s + north[2] * c];
        const base = bngToPlanetWorld(e, n, eaveAlt);
        const hw = w * 0.5 + overhang;
        const hd = d * 0.5 + overhang;
        const pt = (lx: number, ly: number, lz: number): Vec3 => [
            base[0] + rx[0] * lx + up[0] * ly + rz[0] * lz - this.origin[0],
            base[1] + rx[1] * lx + up[1] * ly + rz[1] * lz - this.origin[1],
            base[2] + rx[2] * lx + up[2] * ly + rz[2] * lz - this.origin[2],
        ];
        const nL = unit([up[0] * hw - rx[0] * rise, up[1] * hw - rx[1] * rise, up[2] * hw - rx[2] * rise]);
        const nR = unit([up[0] * hw + rx[0] * rise, up[1] * hw + rx[1] * rise, up[2] * hw + rx[2] * rise]);
        this.addOutwardQuad(pt(-hw, 0, -hd), pt(-hw, 0, hd), pt(0, rise, hd), pt(0, rise, -hd), nL, mat);
        this.addOutwardQuad(pt(0, rise, -hd), pt(0, rise, hd), pt(hw, 0, hd), pt(hw, 0, -hd), nR, mat);
        for (const sign of [-1, 1]) {
            const nz: Vec3 = [rz[0] * sign, rz[1] * sign, rz[2] * sign];
            this.addOutwardTri(pt(-w * 0.5, 0, sign * (d * 0.5)), pt(w * 0.5, 0, sign * (d * 0.5)), pt(0, rise, sign * (d * 0.5)), nz, mat);
        }
    }

    addBngPolygonTower(
        e: number, n: number, baseAlt: number,
        rBot: number, rTop: number, height: number,
        sides: number, mat: PropMaterial, yaw = 0,
    ): void {
        const base = bngToPlanetWorld(e, n, baseAlt);
        const [east, up, north] = bngTangentBasis(e, n);
        const pt = (r: number, y: number, ang: number): Vec3 => {
            const ca = Math.cos(ang), sa = Math.sin(ang);
            return [
                base[0] + (east[0] * ca + north[0] * sa) * r + up[0] * y - this.origin[0],
                base[1] + (east[1] * ca + north[1] * sa) * r + up[1] * y - this.origin[1],
                base[2] + (east[2] * ca + north[2] * sa) * r + up[2] * y - this.origin[2],
            ];
        };
        const topC = pt(0, height, 0);
        for (let i = 0; i < sides; i++) {
            const a0 = yaw + (i / sides) * Math.PI * 2;
            const a1 = yaw + ((i + 1) / sides) * Math.PI * 2;
            const am = 0.5 * (a0 + a1);
            const nOut = unit([east[0] * Math.cos(am) + north[0] * Math.sin(am), east[1] * Math.cos(am) + north[1] * Math.sin(am), east[2] * Math.cos(am) + north[2] * Math.sin(am)]);
            this.addOutwardQuad(pt(rBot, 0, a0), pt(rBot, 0, a1), pt(rTop, height, a1), pt(rTop, height, a0), nOut, mat);
            this.addOutwardTri(topC, pt(rTop, height, a0), pt(rTop, height, a1), up, mat);
        }
    }

    addBngWallSegment(
        e0: number, n0: number, alt0: number,
        e1: number, n1: number, alt1: number,
        thickness: number, height: number, sinkDepth: number,
        mat: PropMaterial, crenelations = false,
    ): void {
        const len = Math.hypot(e1 - e0, n1 - n0);
        if (len < 0.5) return;
        const me = 0.5 * (e0 + e1);
        const mn = 0.5 * (n0 + n1);
        const minAlt = Math.min(alt0, alt1) - sinkDepth;
        const topAlt = Math.max(alt0, alt1) + height;
        const totalH = topAlt - minAlt;
        const yaw = -Math.atan2(n1 - n0, e1 - e0);
        this.addBngBox(me, mn, minAlt, len + thickness * 0.35, totalH, thickness, yaw, mat);

        // True-scale architectural merlons (1.05 m wide, 0.85 m high — never oversized Lego blocks!)
        if (crenelations && len > 3.5) {
            const count = Math.floor(len / 2.45);
            for (let i = 0; i < count; i++) {
                const t = (i + 0.5) / count;
                const ce = e0 + (e1 - e0) * t;
                const cn = n0 + (n1 - n0) * t;
                this.addBngBox(ce, cn, topAlt, 1.05, 0.85, thickness * 0.42, yaw, mat);
            }
        }
    }

    addWallSlits(
        e0: number, n0: number, e1: number, n1: number,
        alt: number, thickness: number, count: number, w: number, h: number,
    ): void {
        const len = Math.hypot(e1 - e0, n1 - n0);
        if (len < 4 || count < 1) return;
        const yaw = -Math.atan2(n1 - n0, e1 - e0);
        for (let i = 0; i < count; i++) {
            const t = (i + 0.5) / count;
            const ce = e0 + (e1 - e0) * t;
            const cn = n0 + (n1 - n0) * t;
            this.addBngBox(ce, cn, alt, w, h, thickness + 0.12, yaw, MAT.darkRecess);
        }
    }

    addOrientedBox(
        center: Vec3, rx: Vec3, ry: Vec3, rz: Vec3,
        w: number, h: number, d: number, mat: PropMaterial,
    ): void {
        const cx = center[0] - this.origin[0];
        const cy = center[1] - this.origin[1];
        const cz = center[2] - this.origin[2];
        const hx = w * 0.5, hy = h * 0.5, hz = d * 0.5;
        const pt = (x: number, y: number, z: number): Vec3 => [
            cx + rx[0] * x + ry[0] * y + rz[0] * z,
            cy + rx[1] * x + ry[1] * y + rz[1] * z,
            cz + rx[2] * x + ry[2] * y + rz[2] * z,
        ];
        const neg = (v: Vec3): Vec3 => [-v[0], -v[1], -v[2]];
        const faces: Array<{ n: Vec3; p: Vec3[] }> = [
            { n: rx, p: [pt(hx, -hy, -hz), pt(hx, hy, -hz), pt(hx, hy, hz), pt(hx, -hy, hz)] },
            { n: neg(rx), p: [pt(-hx, -hy, hz), pt(-hx, hy, hz), pt(-hx, hy, -hz), pt(-hx, -hy, -hz)] },
            { n: ry, p: [pt(-hx, hy, -hz), pt(-hx, hy, hz), pt(hx, hy, hz), pt(hx, hy, -hz)] },
            { n: neg(ry), p: [pt(-hx, -hy, hz), pt(-hx, -hy, -hz), pt(hx, -hy, -hz), pt(hx, -hy, hz)] },
            { n: rz, p: [pt(-hx, -hy, hz), pt(hx, -hy, hz), pt(hx, hy, hz), pt(-hx, hy, hz)] },
            { n: neg(rz), p: [pt(hx, -hy, -hz), pt(-hx, -hy, -hz), pt(-hx, hy, -hz), pt(hx, hy, -hz)] },
        ];
        for (const f of faces) {
            this.addOutwardQuad(f.p[0]!, f.p[1]!, f.p[2]!, f.p[3]!, f.n, mat);
        }
    }

    toProp(id: string, kind: string, meta?: Record<string, unknown>, castsShadow = true): PropInstance {
        return {
            id,
            kind,
            position: [...this.origin],
            basis: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            castsShadow,
            mesh: this.mb.build(),
            meta,
        };
    }

    addRomanCart(e: number, n: number, alt: number, yaw: number): void {
        const c = Math.cos(yaw), s = Math.sin(yaw);
        const pt = (lx: number, lz: number): [number, number] => [e + lx * c + lz * s, n - lx * s + lz * c];
        for (const side of [-1, 1]) {
            const [we, wn] = pt(0, side * 0.80);
            this.addBngBox(we, wn, alt, 1.05, 1.05, 0.14, yaw, MAT.oakTimber);
        }
        this.addBngBox(e, n, alt + 0.48, 0.22, 0.22, 1.72, yaw, MAT.oakTimber);
        this.addBngBox(e, n, alt + 0.60, 2.5, 0.20, 1.38, yaw, MAT.weatheredTimber);
        for (const side of [-1, 1]) {
            const [se, sn] = pt(0, side * 0.65);
            this.addBngBox(se, sn, alt + 0.78, 2.45, 0.50, 0.10, yaw, MAT.weatheredTimber);
        }
        for (const side of [-0.40, 0.40]) {
            const [s0e, s0n] = pt(1.2, side);
            const [s1e, s1n] = pt(2.8, side * 0.85);
            this.addBngBeam(s0e, s0n, alt + 0.68, s1e, s1n, alt + 0.22, 0.10, MAT.oakTimber);
        }
        const [ke1, kn1] = pt(-0.35, 0);
        this.addBngBox(ke1, kn1, alt + 0.80, 0.95, 0.58, 1.0, yaw + 0.1, MAT.sailCloth);
    }
}

// ---------------------------------------------------------------------------
// 1. Animated Beer-Lambert SSR Estuary Water (dissolves cleanly into shade.wgsl Planetary Ocean!)
// ---------------------------------------------------------------------------
function buildCaernarfonWater(gis: GisGpuResources): PropInstance {
    const origin = bngToPlanetWorld(247600, 362600, 0.0);
    const mb = new MeshBuilder();
    const deepWater = hexColor(0x0b3544);
    const smooth01 = (x: number): number => {
        const t = Math.max(0, Math.min(1, x));
        return t * t * (3 - 2 * t);
    };

    const addWaterGrid = (e0: number, e1: number, n0: number, n1: number, stepM: number, flowE: number, flowN: number) => {
        const cols = Math.ceil((e1 - e0) / stepM);
        const rows = Math.ceil((n1 - n0) / stepM);
        const idxGrid = new Int32Array((cols + 1) * (rows + 1)).fill(-1);

        const getVert = (gx: number, gy: number): number => {
            const k = gy * (cols + 1) + gx;
            if (idxGrid[k]! >= 0) return idxGrid[k]!;
            const e = e0 + (gx / cols) * (e1 - e0);
            const n = n0 + (gy / rows) * (n1 - n0);
            const wp = bngToPlanetWorld(e, n, 0.18);
            const up = unit(wp);
            const [east, , north] = bngTangentBasis(e, n);
            const flow: Vec3 = [
                east[0] * flowE + north[0] * flowN,
                east[1] * flowE + north[1] * flowN,
                east[2] * flowE + north[2] * flowN,
            ];
            // Smoothly fade the inner estuary mesh to 0.0 along its open-water Menai Strait borders
            // so it blends seamlessly into shade.wgsl's Whole-Planet Ocean Water (zero square lake, zero foam seam!)
            const fadeW = smooth01((e - (e0 + 15)) / 225);
            const fadeN = smooth01(((n1 - 15) - n) / 225);
            const fadeS = smooth01((n - (n0 + 15)) / 205);
            const meshAlpha = Math.max(0.002, fadeW * fadeN * fadeS);
            const vi = mb.pushVertex(
                [wp[0] - origin[0], wp[1] - origin[1], wp[2] - origin[2]],
                up,
                { color: deepWater, roughness: -meshAlpha, emissive: flow, metallic: 1.50 },
            );
            idxGrid[k] = vi;
            return vi;
        };

        for (let gy = 0; gy < rows; gy++) {
            for (let gx = 0; gx < cols; gx++) {
                const ce = e0 + ((gx + 0.5) / cols) * (e1 - e0);
                const cn = n0 + ((gy + 0.5) / rows) * (n1 - n0);
                if (gis.sampleElevation(ce, cn) > 1.85) continue;
                const v00 = getVert(gx, gy);
                const v10 = getVert(gx + 1, gy);
                const v11 = getVert(gx + 1, gy + 1);
                const v01 = getVert(gx, gy + 1);
                mb.addQuad(v00, v10, v11, v01);
            }
        }
    };

    // High-resolution 14 m Beer-Lambert SSR estuary grid covering Seiont, Castle, Slate Quay & Victoria Dock;
    // Menai Strait, Caernarfon Bay, Irish Sea & Global Oceans are rendered seamlessly by shade.wgsl!
    addWaterGrid(247100, 248650, 361620, 363630, 14, -0.78, 0.34);

    return {
        id: 'caernarfon-menai-seiont-water',
        kind: 'water',
        position: origin,
        basis: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        water: true,
        castsShadow: false,
        mesh: mb.build(),
        meta: { label: 'River Seiont & Menai Strait Estuary (Beer-Lambert SSR + Planetary Ocean)' },
    };
}

// ---------------------------------------------------------------------------
// 2. High-Fidelity Continuous 9-Vertex Streets (Asphalt, Raised Granite Curbs,
//    Flagstone Sidewalks, Smooth Curved Bridge Parapets & Narrow-Gauge Rail!)
// ---------------------------------------------------------------------------
function smoothChaikin(pts: ReadonlyArray<readonly [number, number]>, passes = 2): Array<[number, number]> {
    let cur: Array<[number, number]> = pts.map(([e, n]) => [e, n]);
    for (let p = 0; p < passes; p++) {
        if (cur.length < 3) break;
        const next: Array<[number, number]> = [cur[0]!];
        for (let i = 0; i < cur.length - 1; i++) {
            const [e0, n0] = cur[i]!;
            const [e1, n1] = cur[i + 1]!;
            if (i > 0) next.push([0.75 * e0 + 0.25 * e1, 0.75 * n0 + 0.25 * n1]);
            if (i < cur.length - 2) next.push([0.25 * e0 + 0.75 * e1, 0.25 * n0 + 0.75 * n1]);
        }
        next.push(cur[cur.length - 1]!);
        cur = next;
    }
    return cur;
}

/** Clip a polyline cleanly to the 2 km LiDAR urban core bounding box (returning sub-polylines inside bounds). */
function clipPolylineToBounds(
    pts: ReadonlyArray<readonly [number, number]>,
    minE: number, maxE: number, minN: number, maxN: number,
): Array<Array<[number, number]>> {
    const inside = (e: number, n: number) => e >= minE && e <= maxE && n >= minN && n <= maxN;
    const chunks: Array<Array<[number, number]>> = [];
    let cur: Array<[number, number]> = [];
    for (let i = 0; i < pts.length; i++) {
        const [e, n] = pts[i]!;
        if (inside(e, n)) {
            cur.push([e, n]);
        } else {
            if (cur.length >= 2) chunks.push(cur);
            cur = [];
        }
    }
    if (cur.length >= 2) chunks.push(cur);
    return chunks;
}

function addBngRoadRibbon(
    wb: BngWorldBuilder,
    gis: GisGpuResources,
    rawPoints: ReadonlyArray<readonly [number, number]>,
    widthM: number,
    mat: PropMaterial,
    vergeMat: PropMaterial,
    opts: {
        bridgeMinAlt?: number;
        deckLift?: number;
        railStyle?: 'none' | 'timber' | 'stone' | 'steel';
        forceBridge?: boolean;
        smoothCorners?: boolean;
        stepM?: number;
        /** 10=UK Asphalt+Sidewalks, 11=Historic Cobble+Sidewalks, 12=Roman Via, 13=Narrow-Gauge Rail */
        roadCode?: 10 | 11 | 12 | 13;
        sidewalkW?: number;
        urbanMarkings?: boolean;
        layerBiasM?: number;
    } = {},
): void {
    if (rawPoints.length < 2) return;
    const pts = opts.smoothCorners === false ? rawPoints : smoothChaikin(rawPoints, 2);
    const stepM = opts.stepM ?? 2.6;
    const roadCode = opts.roadCode ?? 10;
    const hw = widthM * 0.5;
    const swW = opts.sidewalkW ?? (roadCode === 10 ? (widthM >= 5.5 ? 1.55 : 1.10) : roadCode === 11 ? 0.95 : 0.0);
    const kerbW = swW > 0.1 ? 0.16 : 0.0;
    const kerbH = swW > 0.1 ? 0.14 : 0.0;
    const vergeW = Math.max(0.65, Math.min(1.25, widthM * 0.22));
    const deckLift = (opts.deckLift ?? 0.25) + (opts.layerBiasM ?? 0.0);
    const bridgeAlt = opts.bridgeMinAlt ?? 4.2;
    const surfFlags = opts.urbanMarkings ? 1.0 : 0.0;

    interface DensePt { e: number; n: number; uM: number; gMax: number; gMin: number; alt: number; isBridge: boolean }
    const dense: DensePt[] = [];
    let accU = 0;
    const outerReach = hw + kerbW + swW;
    for (let i = 0; i < pts.length - 1; i++) {
        const [e0, n0] = pts[i]!;
        const [e1, n1] = pts[i + 1]!;
        const dist = Math.hypot(e1 - e0, n1 - n0);
        if (dist < 0.2) continue;
        const steps = Math.max(1, Math.ceil(dist / stepM));
        const pe = -(n1 - n0) / dist;
        const pn = (e1 - e0) / dist;
        for (let s = 0; s < (i === pts.length - 2 ? steps + 1 : steps); s++) {
            const t = s / steps;
            const e = e0 + (e1 - e0) * t;
            const n = n0 + (n1 - n0) * t;
            // Sample max terrain elevation across the FULL carriageway + sidewalk width so LiDAR splats NEVER poke through road or pavement!
            const gC = gis.sampleElevation(e, n);
            const gL = gis.sampleElevation(e + pe * hw, n + pn * hw);
            const gR = gis.sampleElevation(e - pe * hw, n - pn * hw);
            const gML = gis.sampleElevation(e + pe * hw * 0.5, n + pn * hw * 0.5);
            const gMR = gis.sampleElevation(e - pe * hw * 0.5, n - pn * hw * 0.5);
            const gSL = swW > 0.1 ? gis.sampleElevation(e + pe * outerReach, n + pn * outerReach) : gL;
            const gSR = swW > 0.1 ? gis.sampleElevation(e - pe * outerReach, n - pn * outerReach) : gR;
            const gMax = Math.max(gC, gL, gR, gML, gMR, gSL, gSR);
            const gMin = Math.min(gC, gL, gR);
            const isBridge = Boolean(opts.forceBridge) || gC < 1.15;
            const minDeck = isBridge ? Math.max(gMax + 0.55, bridgeAlt) : gMax + deckLift;
            dense.push({ e, n, uM: accU + t * dist, gMax, gMin, alt: minDeck, isBridge });
        }
        accU += dist;
    }
    if (dense.length < 2) return;
    const totalLen = Math.max(accU, 0.1);

    // Grade-separated road flyover arch lift (e.g. A487 viaduct over roundabout at 13 m ODN!):
    // rises cleanly +1.35 m at mid-span so underlying roundabout asphalt/sidewalks NEVER clip the bridge deck!
    if (opts.forceBridge) {
        for (const d of dense) {
            if (d.gMax > 3.5) {
                const frac = d.uM / totalLen;
                const arch = Math.sin(Math.PI * Math.max(0, Math.min(1, frac)));
                d.alt = Math.max(d.alt, d.gMax + 0.45 + 1.45 * arch);
            }
        }
    }

    // Gentle longitudinal vertical smoothing while strictly preserving per-road layerBiasM clearance (never clamping two roads to the same floor!)
    const minSmoothLift = Math.max(0.18, deckLift - 0.025);
    for (let pass = 0; pass < 6; pass++) {
        for (let i = 1; i < dense.length - 1; i++) {
            const d = dense[i]!;
            const sm = 0.25 * dense[i - 1]!.alt + 0.5 * d.alt + 0.25 * dense[i + 1]!.alt;
            const flyArch = opts.forceBridge && d.gMax > 3.5 ? 1.35 * Math.sin(Math.PI * (d.uM / totalLen)) : 0;
            const floorAlt = d.isBridge ? Math.max(d.gMax + 0.48 + flyArch, bridgeAlt) : d.gMax + minSmoothLift;
            d.alt = Math.max(sm, floorAlt);
        }
    }

    // Gentle end-taper on non-bridge urban street endpoints (keeps terrain clearance while avoiding hard junction lips)
    if (!opts.forceBridge && dense.length >= 4) {
        if (!dense[0]!.isBridge) dense[0]!.alt -= 0.014;
        if (!dense[dense.length - 1]!.isBridge) dense[dense.length - 1]!.alt -= 0.014;
    }

    interface Station {
        e: number; n: number; uM: number; gMin: number; alt: number; isBridge: boolean;
        pe: number; pn: number;
        up: Vec3; perpVec: Vec3;
        pts: Vec3[]; norms: Vec3[]; vs: number[];
        // Continuous curved bridge parapet & fascia anchor points (left & right!)
        pLInBot: Vec3; pLInTop: Vec3; pLOutTop: Vec3; pLOutBot: Vec3;
        pRInBot: Vec3; pRInTop: Vec3; pROutTop: Vec3; pROutBot: Vec3;
    }

    const pH = opts.railStyle === 'stone' ? 1.05 : opts.railStyle === 'steel' ? 1.05 : 0.90;
    const pThick = opts.railStyle === 'stone' ? 0.36 : 0.22;

    const stations: Station[] = dense.map((d, i) => {
        const prev = dense[Math.max(0, i - 1)]!;
        const next = dense[Math.min(dense.length - 1, i + 1)]!;
        const de = next.e - prev.e;
        const dn = next.n - prev.n;
        const dl = Math.hypot(de, dn) || 1;
        const pe = -dn / dl;
        const pn = de / dl;

        const [east, up, north] = bngTangentBasis(d.e, d.n);
        const perpVec: Vec3 = [east[0] * pe + north[0] * pn, east[1] * pe + north[1] * pn, east[2] * pe + north[2] * pn];
        const negPerp: Vec3 = [-perpVec[0], -perpVec[1], -perpVec[2]];

        const ptOff = (distLeft: number, altM: number): Vec3 => wb.relBng(d.e + pe * distLeft, d.n + pn * distLeft, altM);
        const gAt = (distLeft: number) => gis.sampleElevation(d.e + pe * distLeft, d.n + pn * distLeft);

        const deckA = d.alt;
        const crownA = deckA + (d.isBridge ? 0.03 : 0.055);
        const outerSw = hw + kerbW + swW;
        const outerSkirt = outerSw + vergeW;

        const altSkirtL = d.isBridge ? deckA - 1.35 : Math.min(gAt(outerSkirt) - 0.55, deckA - 0.65);
        const altSkirtR = d.isBridge ? deckA - 1.35 : Math.min(gAt(-outerSkirt) - 0.55, deckA - 0.65);

        const nSkirtL = unit([up[0] * 0.65 + perpVec[0] * 0.76, up[1] * 0.65 + perpVec[1] * 0.76, up[2] * 0.65 + perpVec[2] * 0.76]);
        const nSkirtR = unit([up[0] * 0.65 + negPerp[0] * 0.76, up[1] * 0.65 + negPerp[1] * 0.76, up[2] * 0.65 + negPerp[2] * 0.76]);
        const nKerbL = unit([up[0] * 0.55 - perpVec[0] * 0.84, up[1] * 0.55 - perpVec[1] * 0.84, up[2] * 0.55 - perpVec[2] * 0.84]);
        const nKerbR = unit([up[0] * 0.55 + perpVec[0] * 0.84, up[1] * 0.55 + perpVec[1] * 0.84, up[2] * 0.55 + perpVec[2] * 0.84]);

        let profPts: Vec3[];
        let profNorms: Vec3[];
        let profVs: number[];

        if (swW > 0.1) {
            // Taper raised curb & sidewalk smoothly to flush at street endpoints (first/last 5m) so T-junctions & roundabouts NEVER have curbs slicing across intersecting asphalt!
            const juncFade = d.isBridge ? 1.0 : Math.max(0, Math.min(1, d.uM / 5.5, (totalLen - d.uM) / 5.5));
            const localSwW = swW * (0.15 + 0.85 * juncFade);
            const localKerbH = kerbH * juncFade;
            const localOuterSw = hw + kerbW + localSwW;
            // On elevated bridges/viaducts, tuck the outer deck edge cleanly inside the continuous stone parapet (zero protruding embankment skirt!)
            const localOuterSkirt = d.isBridge ? localOuterSw + 0.03 : localOuterSw + vergeW;
            const swAlt = deckA + localKerbH;
            profPts = [
                ptOff(localOuterSkirt, d.isBridge ? deckA - 1.35 : Math.min(gAt(localOuterSkirt) - 0.55, deckA - 0.55)),
                ptOff(localOuterSw, swAlt + 0.01 * juncFade),
                ptOff(hw + kerbW, swAlt),
                ptOff(hw, deckA),
                ptOff(0, crownA),
                ptOff(-hw, deckA),
                ptOff(-(hw + kerbW), swAlt),
                ptOff(-localOuterSw, swAlt + 0.01 * juncFade),
                ptOff(-localOuterSkirt, d.isBridge ? deckA - 1.35 : Math.min(gAt(-localOuterSkirt) - 0.55, deckA - 0.55)),
            ];
            profNorms = [nSkirtL, up, nKerbL, up, up, up, nKerbR, up, nSkirtR];
            profVs = [-2.50, -2.00, -1.14, -1.00, 0.0, 1.00, 1.14, 2.00, 2.50];
        } else {
            // 5-vertex rural / Roman / railway profile: buried skirt -> shoulder -> crown -> shoulder -> buried skirt
            const ruralSkirtOff = d.isBridge ? hw + 0.04 : hw + vergeW;
            profPts = [
                ptOff(ruralSkirtOff, altSkirtL),
                ptOff(hw, deckA),
                ptOff(0, crownA),
                ptOff(-hw, deckA),
                ptOff(-ruralSkirtOff, altSkirtR),
            ];
            profNorms = [nSkirtL, up, up, up, nSkirtR];
            profVs = [-2.40, -1.00, 0.0, 1.00, 2.40];
        }

        // Continuous welded curved bridge parapet vertices (sits flush outside sidewalk/carriageway!)
        const pInOff = swW > 0.1 ? outerSw - 0.04 : hw + 0.02;
        const pOutOff = pInOff + pThick;
        const pBaseA = deckA + kerbH;
        const pTopA = pBaseA + pH;
        const pFasciaBotA = deckA - 1.45;

        return {
            e: d.e, n: d.n, uM: d.uM, gMin: d.gMin, alt: d.alt, isBridge: d.isBridge,
            pe, pn, up, perpVec,
            pts: profPts, norms: profNorms, vs: profVs,
            pLInBot: ptOff(pInOff, pBaseA),
            pLInTop: ptOff(pInOff, pTopA),
            pLOutTop: ptOff(pOutOff, pTopA),
            pLOutBot: ptOff(pOutOff, pFasciaBotA),
            pRInBot: ptOff(-pInOff, pBaseA),
            pRInTop: ptOff(-pInOff, pTopA),
            pROutTop: ptOff(-pOutOff, pTopA),
            pROutBot: ptOff(-pOutOff, pFasciaBotA),
        };
    });

    const mkRoadMat = (uM: number, vNorm: number, isBridgeSeg: boolean): PropMaterial => ({
        color: mat.color,
        roughness: Math.max(1.0, widthM),
        metallic: -roadCode,
        emissive: [uM, vNorm, isBridgeSeg ? 2.0 : surfFlags],
    });

    const useStoneParapet = opts.railStyle === 'stone';
    const rawParapetMat = opts.railStyle === 'steel' ? MAT.ironDark : opts.railStyle === 'timber' ? MAT.oakTimber : vergeMat;
    const mkParapetMat = (uM: number, vH: number): PropMaterial => (
        useStoneParapet
            ? { color: vergeMat.color, roughness: Math.max(1.0, widthM), metallic: -14, emissive: [uM, vH, 2.0] }
            : rawParapetMat
    );

    let lastPier = -100;
    let cum = 0;

    for (let i = 0; i < stations.length - 1; i++) {
        const a = stations[i]!;
        const b = stations[i + 1]!;
        const segLen = Math.hypot(b.e - a.e, b.n - a.n);
        if (segLen < 0.12) continue;
        cum += segLen;
        const isBridgeSeg = a.isBridge || b.isBridge;

        // Sweep all continuous welded cross-section strips (9-vertex sidewalks/curbs/carriageway OR 5-vertex rural/rail)!
        for (let k = 0; k < a.pts.length - 1; k++) {
            wb.addUvQuad(
                a.pts[k]!, a.norms[k]!, mkRoadMat(a.uM, a.vs[k]!, isBridgeSeg),
                b.pts[k]!, b.norms[k]!, mkRoadMat(b.uM, b.vs[k]!, isBridgeSeg),
                b.pts[k + 1]!, b.norms[k + 1]!, mkRoadMat(b.uM, b.vs[k + 1]!, isBridgeSeg),
                a.pts[k + 1]!, a.norms[k + 1]!, mkRoadMat(a.uM, a.vs[k + 1]!, isBridgeSeg),
            );
        }

        // Continuous welded curved bridge parapets & viaduct masonry fascia (ZERO choppy discrete Lego boxes!)
        if (isBridgeSeg && opts.railStyle !== 'none') {
            const nLOut = a.perpVec;
            const nLIn: Vec3 = [-nLOut[0], -nLOut[1], -nLOut[2]];
            const nROut = nLIn;
            const nRIn = nLOut;

            // Left parapet: inner face, top coping cap, outer viaduct fascia wall
            wb.addUvQuad(a.pLInBot, nLIn, mkParapetMat(a.uM, 0), b.pLInBot, nLIn, mkParapetMat(b.uM, 0), b.pLInTop, nLIn, mkParapetMat(b.uM, pH), a.pLInTop, nLIn, mkParapetMat(a.uM, pH));
            wb.addUvQuad(a.pLInTop, a.up, mkParapetMat(a.uM, pH), b.pLInTop, b.up, mkParapetMat(b.uM, pH), b.pLOutTop, b.up, mkParapetMat(b.uM, pH + pThick), a.pLOutTop, a.up, mkParapetMat(a.uM, pH + pThick));
            wb.addUvQuad(a.pLOutBot, nLOut, mkParapetMat(a.uM, -1.45), b.pLOutBot, nLOut, mkParapetMat(b.uM, -1.45), b.pLOutTop, nLOut, mkParapetMat(b.uM, pH), a.pLOutTop, nLOut, mkParapetMat(a.uM, pH));

            // Right parapet: inner face, top coping cap, outer viaduct fascia wall
            wb.addUvQuad(a.pRInBot, nRIn, mkParapetMat(a.uM, 0), b.pRInBot, nRIn, mkParapetMat(b.uM, 0), b.pRInTop, nRIn, mkParapetMat(b.uM, pH), a.pRInTop, nRIn, mkParapetMat(a.uM, pH));
            wb.addUvQuad(a.pRInTop, a.up, mkParapetMat(a.uM, pH), b.pRInTop, b.up, mkParapetMat(b.uM, pH), b.pROutTop, b.up, mkParapetMat(b.uM, pH + pThick), a.pROutTop, a.up, mkParapetMat(a.uM, pH + pThick));
            wb.addUvQuad(a.pROutBot, nROut, mkParapetMat(a.uM, -1.45), b.pROutBot, nROut, mkParapetMat(b.uM, -1.45), b.pROutTop, nROut, mkParapetMat(b.uM, pH), a.pROutTop, nROut, mkParapetMat(a.uM, pH));

            // Bridge piers only where deck spans significantly above river/valley floor
            if (cum - lastPier >= 13 && (a.alt - a.gMin) > 1.8) {
                lastPier = cum;
                const me = 0.5 * (a.e + b.e);
                const mn = 0.5 * (a.n + b.n);
                const ma = 0.5 * (a.alt + b.alt);
                const yaw = -Math.atan2(b.n - a.n, b.e - a.e);
                const pe = 0.5 * (a.pe + b.pe);
                const pn = 0.5 * (a.pn + b.pn);
                const pierH = Math.max(4.6, ma - a.gMin + 2.8);
                if (opts.railStyle === 'stone') {
                    wb.addBngBox(me, mn, ma - 0.85 - pierH, 1.9, pierH, widthM * 0.96, yaw, vergeMat);
                    wb.addBngPolygonTower(me + pe * (hw + swW + 0.25), mn + pn * (hw + swW + 0.25), ma - 0.85 - pierH, 1.10, 0.95, pierH + 0.2, 3, vergeMat, -yaw);
                    wb.addBngPolygonTower(me - pe * (hw + swW + 0.25), mn - pn * (hw + swW + 0.25), ma - 0.85 - pierH, 1.10, 0.95, pierH + 0.2, 3, vergeMat, -yaw + Math.PI);
                } else if (opts.railStyle === 'timber') {
                    for (const side of [-0.72, 0, 0.72]) {
                        wb.addBngPolygonTower(me + pe * side * hw, mn + pn * side * hw, ma - 0.65 - pierH, 0.24, 0.20, pierH + 0.65, 6, MAT.oakTimber);
                    }
                    wb.addBngBeam(me - pe * hw * 0.72, mn - pn * hw * 0.72, ma - 2.8, me + pe * hw * 0.72, mn + pn * hw * 0.72, ma - 0.6, 0.20, MAT.oakTimber);
                    wb.addBngBeam(me + pe * hw * 0.72, mn + pn * hw * 0.72, ma - 2.8, me - pe * hw * 0.72, mn - pn * hw * 0.72, ma - 0.6, 0.20, MAT.oakTimber);
                } else {
                    wb.addBngBox(me, mn, ma - 0.75 - pierH, 1.4, pierH, widthM * 0.88, yaw, MAT.welshStone);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. North Wales Dry-Stone Field Walls (1315 AD & 1890 hillsides)
// ---------------------------------------------------------------------------
function addWelshDryStoneWalls(wb: BngWorldBuilder, gis: GisGpuResources): void {
    const walls: Array<Array<[number, number]>> = [
        [[248080, 362520], [248260, 362460], [248380, 362360], [248260, 362260]],
        [[248120, 362700], [248310, 362660], [248440, 362560]],
        [[247680, 362360], [247820, 362310], [247920, 362220]],
        [[248610, 362320], [248760, 362280], [248820, 362440]],
    ];
    for (const poly of walls) {
        for (let i = 0; i < poly.length - 1; i++) {
            const [e0, n0] = poly[i]!;
            const [e1, n1] = poly[i + 1]!;
            const steps = Math.max(2, Math.ceil(Math.hypot(e1 - e0, n1 - n0) / 14));
            for (let s = 0; s < steps; s++) {
                const aE = e0 + (e1 - e0) * (s / steps);
                const aN = n0 + (n1 - n0) * (s / steps);
                const bE = e0 + (e1 - e0) * ((s + 1) / steps);
                const bN = n0 + (n1 - n0) * ((s + 1) / steps);
                wb.addBngWallSegment(aE, aN, gis.sampleElevation(aE, aN), bE, bN, gis.sampleElevation(bE, bN), 0.62, 1.15, 1.2, MAT.dryStoneWall, false);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. ROMAN ERA (200 AD): Surveyed Segontium Fort (164×138 m, aligned to real OSM axis!)
// ---------------------------------------------------------------------------
const SEGONTIUM_CENTER = { e: 248521, n: 362398, ang: -0.78, hw: 82, hd: 69 } as const;

function segontiumLocalToBng(lx: number, lz: number): [number, number] {
    const ca = Math.cos(SEGONTIUM_CENTER.ang);
    const sa = Math.sin(SEGONTIUM_CENTER.ang);
    return [
        SEGONTIUM_CENTER.e + lx * ca - lz * sa,
        SEGONTIUM_CENTER.n + lx * sa + lz * ca,
    ];
}

function buildSegontiumFortFull(gis: GisGpuResources): PropInstance {
    const { e: ce, n: cn, ang, hw, hd } = SEGONTIUM_CENTER;
    const wb = new BngWorldBuilder(ce, cn, gis);

    // Playing-card stone rampart perimeter (true 1:1 height: 4.4 m wall, subtle merlons)
    const wallLoop: Array<[number, number]> = [
        segontiumLocalToBng(-hw, -hd), segontiumLocalToBng(-7.5, -hd),
        segontiumLocalToBng(7.5, -hd), segontiumLocalToBng(hw, -hd),
        segontiumLocalToBng(hw, -hd), segontiumLocalToBng(hw, -7.5),
        segontiumLocalToBng(hw, 7.5), segontiumLocalToBng(hw, hd),
        segontiumLocalToBng(hw, hd), segontiumLocalToBng(7.5, hd),
        segontiumLocalToBng(-7.5, hd), segontiumLocalToBng(-hw, hd),
        segontiumLocalToBng(-hw, hd), segontiumLocalToBng(-hw, 7.5),
        segontiumLocalToBng(-hw, -7.5), segontiumLocalToBng(-hw, -hd),
    ];
    for (let i = 0; i < wallLoop.length; i += 2) {
        const [e0, n0] = wallLoop[i]!;
        const [e1, n1] = wallLoop[i + 1]!;
        // Subdivide long 70m ramparts into 18m terrain-hugging segments so walls conform cleanly to the LiDAR hilltop!
        const steps = Math.max(1, Math.ceil(Math.hypot(e1 - e0, n1 - n0) / 18));
        for (let s = 0; s < steps; s++) {
            const se0 = e0 + (e1 - e0) * (s / steps);
            const sn0 = n0 + (n1 - n0) * (s / steps);
            const se1 = e0 + (e1 - e0) * ((s + 1) / steps);
            const sn1 = n0 + (n1 - n0) * ((s + 1) / steps);
            const a0 = gis.sampleElevation(se0, sn0);
            const a1 = gis.sampleElevation(se1, sn1);
            wb.addBngWallSegment(se0, sn0, a0, se1, sn1, a1, 1.9, 4.4, 3.2, MAT.romanStone, true);
        }
    }

    // 4 Corner watchtowers (true scale: 5.8 m square, 7.8 m to eaves + terracotta hip roof)
    for (const [lx, lz] of [[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]]) {
        const [te, tn] = segontiumLocalToBng(lx, lz);
        const alt = gis.sampleElevation(te, tn);
        wb.addBngBox(te, tn, alt - 3.0, 5.8, 10.6, 5.8, -ang, MAT.romanStone);
        wb.addBngBox(te, tn, alt + 5.8, 5.95, 0.95, 0.75, -ang, MAT.darkRecess);
        wb.addBngBox(te, tn, alt + 5.8, 0.75, 0.95, 5.95, -ang, MAT.darkRecess);
        wb.addBngPolygonTower(te, tn, alt + 7.6, 4.2, 0.2, 2.4, 4, MAT.terracotta, ang + Math.PI * 0.25);
    }

    // 4 Twin-towered gateways aligned to real Roman road & Constantine Road axes!
    const gates: Array<[number, number, number, number]> = [
        [-5.8, -hd, 5.8, -hd],
        [-5.8, hd, 5.8, hd],
        [-hw, -5.8, -hw, 5.8],
        [hw, -5.8, hw, 5.8],
    ];
    for (const [x0, z0, x1, z1] of gates) {
        for (const [gx, gz] of [[x0, z0], [x1, z1]]) {
            const [te, tn] = segontiumLocalToBng(gx!, gz!);
            const alt = gis.sampleElevation(te, tn);
            wb.addBngBox(te, tn, alt - 3.0, 4.8, 11.2, 4.8, -ang, MAT.romanStone);
            wb.addBngBox(te, tn, alt + 6.2, 4.95, 1.0, 0.72, -ang, MAT.darkRecess);
            wb.addBngPolygonTower(te, tn, alt + 8.2, 3.6, 0.18, 2.2, 4, MAT.terracotta, ang + Math.PI * 0.25);
        }
        const [me, mn] = segontiumLocalToBng(0.5 * (x0 + x1), 0.5 * (z0 + z1));
        const mAlt = gis.sampleElevation(me, mn);
        const spanW = Math.hypot(x1 - x0, z1 - z0);
        const isEW = Math.abs(x1 - x0) < 1;
        wb.addBngBox(me, mn, mAlt - 1.5, 0.95, 5.4, 2.2, -ang, MAT.romanStone);
        wb.addBngBox(me, mn, mAlt + 4.1, isEW ? 4.0 : spanW, 2.6, isEW ? spanW : 4.0, -ang, MAT.romanStone);
        wb.addBngBox(me, mn, mAlt + 7.0, 0.85, 0.85, 0.85, -ang, MAT.torchFire);
        wb.addBngPolygonTower(me, mn, mAlt + 6.6, 0.10, 0.06, 3.6, 6, MAT.oakTimber);
        wb.addBngBox(me, mn, mAlt + 9.0, 1.3, 1.35, 0.10, -ang, MAT.bannerRed);
    }

    const addRomanBuilding = (lx: number, lz: number, w: number, d: number, h: number, wallMat = MAT.romanPlaster, roofMat = MAT.terracotta) => {
        const [be, bn] = segontiumLocalToBng(lx, lz);
        const alt = gis.sampleElevation(be, bn);
        wb.addBngBox(be, bn, alt - 3.0, w, h + 3.0, d, -ang, wallMat);
        wb.addBngBox(be, bn, alt - 0.4, w + 0.28, 1.1, d + 0.28, -ang, MAT.romanDarkStone);
        wb.addBngGableRoof(be, bn, alt + h, w, d, Math.min(2.8, Math.min(w, d) * 0.22), -ang, roofMat, 0.45);
    };

    // Principia HQ + colonnaded courtyard + Praetorium + twin Horrea granaries + 8 Cohort barrack blocks
    addRomanBuilding(0, 6, 28, 12, 6.2, MAT.romanStone, MAT.terracotta);
    addRomanBuilding(0, 17, 24, 6, 4.4, MAT.romanStone, MAT.terracotta);
    addRomanBuilding(-12, -5, 5.2, 16, 3.8, MAT.romanPlaster, MAT.terracotta);
    addRomanBuilding(12, -5, 5.2, 16, 3.8, MAT.romanPlaster, MAT.terracotta);
    for (let c = -3; c <= 3; c++) {
        const [pe, pn] = segontiumLocalToBng(c * 3.5, -0.8);
        wb.addBngPolygonTower(pe, pn, gis.sampleElevation(pe, pn) - 0.6, 0.36, 0.30, 4.2, 8, MAT.romanStone);
    }
    addRomanBuilding(34, 6, 24, 22, 4.4, MAT.romanPlaster, MAT.terracotta);
    addRomanBuilding(-34, 14, 11, 28, 5.2, MAT.romanStone, MAT.terracotta);
    addRomanBuilding(-49, 14, 11, 28, 5.2, MAT.romanStone, MAT.terracotta);
    for (const bx of [-50, -34, -18, 18, 34, 50]) {
        addRomanBuilding(bx, -36, 9.0, 38, 3.4, MAT.romanPlaster, MAT.terracotta);
    }
    for (const bx of [-34, 34]) {
        addRomanBuilding(bx, 44, 32, 9.0, 3.4, MAT.romanPlaster, MAT.terracotta);
    }
    addRomanBuilding(52, -32, 12, 18, 4.2, MAT.romanStone, MAT.terracotta);

    // Supply carts near SW & NW approaches
    for (const [lx, lz] of [[-14, -hd - 10], [14, -hd - 11], [-hw - 10, 12]]) {
        const [pe, pn] = segontiumLocalToBng(lx, lz);
        wb.addRomanCart(pe, pn, gis.sampleElevation(pe, pn), -ang + 0.3);
    }

    // Ordered Roman Vicus strip-houses lined neatly along the NW road outside Porta Principalis Sinistra!
    const rng = seeded(2002);
    for (let s = 0; s < 10; s++) {
        const t = s * 16;
        const side = s % 2 === 0 ? 1 : -1;
        const [ve, vn] = segontiumLocalToBng(-hw - 18 - t * 0.72, side * (11 + (s % 3) * 1.5) + t * 0.12);
        const alt = gis.sampleElevation(ve, vn);
        if (alt < 12) continue;
        const w = 5.4 + rng() * 2.2;
        const d = 9.5 + rng() * 3.5;
        const h = 2.9 + rng() * 0.9;
        wb.addBngBox(ve, vn, alt - 2.6, w, h + 2.6, d, -ang, MAT.romanPlaster);
        wb.addBngGableRoof(ve, vn, alt + h, w, d, w * 0.28, -ang, MAT.thatch, 0.4);
    }

    // Roman timber supply wharf below Hen Waliau on River Seiont
    const we = 247920, wn = 362478;
    const wAlt = Math.max(1.2, gis.sampleElevation(we, wn));
    wb.addBngBox(we, wn, wAlt - 3.6, 20, 4.1, 6.8, 0.4, MAT.oakTimber);

    return wb.toProp('roman-segontium-fort', 'structure', {
        label: 'Segontium Roman Auxiliary Fort (200 AD, 164×138 m Surveyed Footprint) & Vicus',
        bng: 'SH 4852 6240',
        era: 'roman_200ad',
    });
}

function buildSegontiumRuins(gis: GisGpuResources, modernPark: boolean): PropInstance {
    const { e: ce, n: cn, ang, hw, hd } = SEGONTIUM_CENTER;
    const wb = new BngWorldBuilder(ce, cn, gis);
    const mat = modernPark ? MAT.romanDarkStone : MAT.mossyRuin;

    // Low excavated stone footings (note: A4085 Constantine Road cuts across the southern quadrant in modern era!)
    const segs: Array<[number, number, number, number, number]> = [
        [-hw, -hd, -14, -hd, 1.1], [14, -hd, hw, -hd, 1.4],
        [hw, -hd, hw, -10, 1.0], [hw, 12, hw, hd, 1.5],
        [hw, hd, 12, hd, 1.2], [-16, hd, -hw, hd, 1.1],
        [-hw, hd, -hw, 12, 1.3], [-hw, -12, -hw, -hd, 1.2],
        [-14, 0, 14, 0, 0.95], [-14, 14, 14, 14, 1.0], [-14, 0, -14, 14, 0.85], [14, 0, 14, 14, 0.85],
        [-40, 0, -28, 0, 0.8], [-40, 26, -28, 26, 0.8], [-40, 0, -40, 26, 0.8], [-28, 0, -28, 26, 0.8],
        [22, -4, 42, -4, 0.8], [22, 16, 42, 16, 0.8],
    ];
    for (const [x0, z0, x1, z1, h] of segs) {
        const [e0, n0] = segontiumLocalToBng(x0, z0);
        const [e1, n1] = segontiumLocalToBng(x1, z1);
        const steps = Math.max(1, Math.ceil(Math.hypot(e1 - e0, n1 - n0) / 16));
        for (let s = 0; s < steps; s++) {
            const se0 = e0 + (e1 - e0) * (s / steps);
            const sn0 = n0 + (n1 - n0) * (s / steps);
            const se1 = e0 + (e1 - e0) * ((s + 1) / steps);
            const sn1 = n0 + (n1 - n0) * ((s + 1) / steps);
            wb.addBngWallSegment(se0, sn0, gis.sampleElevation(se0, sn0), se1, sn1, gis.sampleElevation(se1, sn1), 1.35, h, 2.0, mat, false);
        }
    }

    if (modernPark) {
        // Real Segontium Visitor Centre (OSM centroid [248574, 362378])
        const me = 248574, mn = 362378;
        const mAlt = gis.sampleElevation(me, mn);
        wb.addBngBox(me, mn, mAlt - 2.2, 15, 5.4, 9.5, -ang, MAT.welshStone);
        wb.addBngGableRoof(me, mn, mAlt + 3.2, 15, 9.5, 2.0, -ang, MAT.welshSlate, 0.35);
    }

    return wb.toProp(modernPark ? 'segontium-archaeological-park' : 'segontium-medieval-ruins', 'structure', {
        label: modernPark ? 'Segontium Excavated Archaeological Park' : 'Segontium Robbed Roman Ruins (1315 AD)',
        bng: 'SH 4852 6240',
    });
}

// ---------------------------------------------------------------------------
// 5. SURVEYED CAERNARFON CASTLE & TOWN WALLS (Exact OSM Coordinates, True 1:1 Cadw Scale!)
// ---------------------------------------------------------------------------
function buildCaernarfonCastleAndWalls(
    gis: GisGpuResources,
    era: HistoricalEra,
    includeMedievalQuay: boolean,
): PropInstance {
    const ce = CAERNARFON_LANDMARKS.caernarfonCastle.easting;
    const cn = CAERNARFON_LANDMARKS.caernarfonCastle.northing;
    const wb = new BngWorldBuilder(ce, cn, gis);

    // ALL 9 TOWERS SNAPPED DIRECTLY TO SURVEYED OSM CENTROIDS (`osm-historic.json`) AT TRUE 1:1 CADW HEIGHTS!
    // Real Eagle Tower: ~30.5 m from rock base to turret tips (~21.5 m parapet + 7.5 m turrets).
    // Real Curtain Walls: ~11.8 m high above castle ward.
    const towers: Array<{ name: string; e: number; n: number; r: number; h: number; sides: number; turrets?: number }> = [
        { name: 'Eagle Tower',       e: 247710.0, n: 362654.9, r: 9.2, h: 21.5, sides: 10, turrets: 3 },
        { name: 'Queen’s Tower',     e: 247743.6, n: 362635.5, r: 7.6, h: 17.5, sides: 8,  turrets: 1 },
        { name: 'Chamberlain Tower', e: 247790.1, n: 362650.4, r: 7.2, h: 18.0, sides: 8,  turrets: 1 },
        { name: 'Black Tower',       e: 247832.6, n: 362646.9, r: 6.4, h: 16.5, sides: 8 },
        { name: 'Queen’s Gate',      e: 247864.7, n: 362660.0, r: 7.2, h: 18.0, sides: 8,  turrets: 2 },
        { name: 'North-East Tower',  e: 247854.8, n: 362687.5, r: 6.2, h: 16.8, sides: 8 },
        { name: 'Granary Tower',     e: 247826.1, n: 362694.6, r: 6.0, h: 17.0, sides: 8 },
        { name: 'King’s Gate',       e: 247792.8, n: 362680.8, r: 8.2, h: 19.2, sides: 8,  turrets: 2 },
        { name: 'Well Tower',        e: 247753.4, n: 362683.4, r: 6.4, h: 17.2, sides: 8,  turrets: 1 },
    ];

    const castleWardAlt = 8.4; // Real bedrock ward elevation (~8–9 m ODN overlooking 3.2 m Slate Quay!)

    for (const tw of towers) {
        const localG = gis.sampleElevation(tw.e, tw.n);
        const tBase = Math.max(castleWardAlt - 1.2, Math.min(castleWardAlt + 1.5, localG));
        // Battered bedrock-hugging stone plinth descending cleanly to 3 m quay / shoreline
        wb.addBngPolygonTower(tw.e, tw.n, tBase - 8.5, tw.r * 1.12, tw.r * 1.02, 9.6, tw.sides, MAT.castleDark);
        // Signature Caernarfon polychrome Anglesey limestone + brown sandstone masonry bands
        const bands = 5;
        const bandH = tw.h / bands;
        for (let b = 0; b < bands; b++) {
            const mat = b % 2 === 0 ? MAT.edwardLimestone : MAT.edwardBand;
            wb.addBngPolygonTower(tw.e, tw.n, tBase + 1.0 + b * bandH, tw.r, tw.r * 0.988, bandH + 0.12, tw.sides, mat);
        }
        // Refined corbelled cornice & parapet wall
        wb.addBngPolygonTower(tw.e, tw.n, tBase + 0.9 + tw.h, tw.r * 1.00, tw.r * 1.05, 0.65, tw.sides, MAT.edwardBand);
        wb.addBngPolygonTower(tw.e, tw.n, tBase + 1.55 + tw.h, tw.r * 1.04, tw.r * 1.04, 1.15, tw.sides, MAT.edwardLimestone);
        // True-scale slim arrow slits / gothic lancets (0.42 m x 1.85 m)
        for (let f = 0; f < 4; f++) {
            const a = (f / 4) * Math.PI * 2 + 0.35;
            const wx = tw.e + Math.cos(a) * (tw.r * 0.98);
            const wn = tw.n + Math.sin(a) * (tw.r * 0.98);
            wb.addBngBox(wx, wn, tBase + tw.h * 0.44, 0.45, 1.85, 0.45, -a, MAT.darkRecess);
            wb.addBngBox(wx, wn, tBase + tw.h * 0.74, 0.48, 2.05, 0.45, -a, MAT.darkRecess);
        }
        if (tw.turrets) {
            for (let k = 0; k < tw.turrets; k++) {
                const a = (k / tw.turrets) * Math.PI * 2 + 0.4;
                const dist = tw.turrets === 1 ? tw.r * 0.44 : tw.r * 0.56;
                const te = tw.e + Math.cos(a) * dist;
                const tn = tw.n + Math.sin(a) * dist;
                const turretH = tw.turrets === 3 ? 6.4 : 4.8;
                wb.addBngPolygonTower(te, tn, tBase + 1.5 + tw.h, 1.65, 1.50, turretH, 6, MAT.edwardLimestone);
                wb.addBngPolygonTower(te, tn, tBase + 1.5 + tw.h + turretH, 1.80, 0.12, 1.75, 6, MAT.welshSlate);
                if (era === 'medieval_1315ad' && tw.turrets === 3 && k === 0) {
                    wb.addBngPolygonTower(te, tn, tBase + 3.0 + tw.h + turretH, 0.09, 0.05, 3.6, 5, MAT.oakTimber);
                    wb.addBngBox(te + 1.1, tn, tBase + 5.6 + tw.h + turretH, 2.1, 0.95, 0.08, 0.2, MAT.bannerRed);
                }
            }
        }
    }

    // Authentic 11.8 m Castle curtain walls with polychrome sandstone band & refined arrow loops
    for (let i = 0; i < towers.length; i++) {
        const a = towers[i]!;
        const b = towers[(i + 1) % towers.length]!;
        wb.addBngWallSegment(a.e, a.n, castleWardAlt, b.e, b.n, castleWardAlt, 3.1, 11.8, 8.5, MAT.edwardLimestone, true);
        wb.addBngWallSegment(a.e, a.n, castleWardAlt + 5.2, b.e, b.n, castleWardAlt + 5.2, 3.35, 1.75, 0.0, MAT.edwardBand, false);
        wb.addWallSlits(a.e, a.n, b.e, b.n, castleWardAlt + 8.4, 3.2, 5, 0.30, 1.35);
        wb.addWallSlits(a.e, a.n, b.e, b.n, castleWardAlt + 3.8, 3.2, 4, 0.30, 1.25);
    }

    // Recessed King's Gate (North) & Eagle Tower Watergate (South-West)
    wb.addBngBox(247792.8, 362688.5, castleWardAlt + 1.6, 3.6, 4.8, 1.8, 0, MAT.darkRecess);
    wb.addBngBox(247704.5, 362646.5, 3.4, 3.0, 4.2, 1.8, 0.5, MAT.darkRecess);
    if (era === 'medieval_1315ad') {
        wb.addBngBox(247702.5, 362645.2, 6.2, 0.40, 0.55, 0.40, 0, MAT.torchFire);
    }

    // SURVEYED MEDIEVAL TOWN WALLS (`Muriau Tref Caernarfon` — snapped to exact OSM circuit, true 6.6 m height!)
    const townWallCircuit: Array<{ e: number; n: number; tower?: boolean; gate?: boolean }> = [
        { e: 247710, n: 362667 },
        { e: 247694, n: 362737, tower: true },
        { e: 247704, n: 362811 },
        { e: 247708.2, n: 362820.0, gate: true }, // Porth-yr-Aur (West Gate facing Menai Strait)
        { e: 247712, n: 362830 },
        { e: 247722, n: 362890, tower: true },
        { e: 247739, n: 362957, tower: true },    // NW Corner (St Mary's Garrison Chapel!)
        { e: 247773.6, n: 362953.9 },
        { e: 247813.8, n: 362936.0, gate: true }, // North City Gate
        { e: 247868.4, n: 362903.3, gate: true }, // NE City Gate
        { e: 247893, n: 362882, tower: true },
        { e: 247904.0, n: 362825.8, gate: true }, // Porth Mawr (East Gate facing Y Maes)
        { e: 247914, n: 362766, tower: true },
        { e: 247867, n: 362708, tower: true },
        { e: 247865, n: 362660 },
    ];
    for (let i = 0; i < townWallCircuit.length - 1; i++) {
        const a = townWallCircuit[i]!;
        const b = townWallCircuit[i + 1]!;
        const alt0 = gis.sampleElevation(a.e, a.n);
        const alt1 = gis.sampleElevation(b.e, b.n);
        wb.addBngWallSegment(a.e, a.n, alt0, b.e, b.n, alt1, 1.85, 6.6, 3.8, MAT.edwardLimestone, true);
        if (a.tower) {
            wb.addBngPolygonTower(a.e, a.n, alt0 - 3.2, 3.4, 3.2, 13.0, 8, MAT.edwardBand);
        } else if (a.gate) {
            wb.addBngPolygonTower(a.e, a.n, alt0 - 3.2, 4.1, 3.9, 13.8, 8, MAT.edwardLimestone);
        }
    }

    // St Mary's Garrison Church — authentic location built into the NW corner of the town walls!
    const chE = 247748, chN = 362940;
    const chAlt = gis.sampleElevation(chE, chN);
    wb.addBngBox(chE, chN, chAlt - 2.5, 13, 9.2, 20, 0.35, MAT.edwardLimestone);
    wb.addBngGableRoof(chE, chN, chAlt + 6.7, 13, 20, 3.2, 0.35, MAT.welshSlate, 0.35);

    if (era === 'medieval_1315ad') {
        addWelshDryStoneWalls(wb, gis);

        // ORDERED 1315 AD MEDIEVAL BURGAGE TOWN — built directly from Caernarfon's REAL intra-mural OSM footprints!
        // (Zero random jittered dice! Traces Edward I's authentic 1283 Stryd Fawr / Stryd y Castell / Stryd y Plas blocks!)
        const medWallMats = [MAT.welshRenderWarm, MAT.romanPlaster, MAT.welshStone, MAT.weatheredTimber];
        const medRoofMats = [MAT.welshSlate, MAT.thatch, MAT.slateRoofDark];
        const intraBuildings = gis.osmPolyBuildings.filter((b) => pointInPolygon2D(b.e, b.n, WALLED_TOWN_INTERIOR));
        for (const b of intraBuildings) {
            // Keep ~78% of plots filled with 1–2 storey medieval burgage tenements + open rear gardens
            if (b.id % 5 === 0) continue;
            const h = Math.min(5.4, Math.max(3.6, b.h * 0.72));
            wb.addBngExtrudedPolygon(
                b.pts,
                gis,
                h,
                medWallMats[b.id % medWallMats.length]!,
                medRoofMats[b.id % medRoofMats.length]!,
                { pitchMaxM: 1.85, ridgeM: b.ridge ? b.ridge * 0.75 : undefined, facadeStyle: 5, edgeRoles: b.edges },
            );
        }

        // Authentic Medieval timber merchant quay jutting cleanly into the Seiont waterline directly below Eagle Tower!
        if (includeMedievalQuay) {
            wb.addBngBox(247716, 362606, -2.5, 40, 4.8, 9.2, 0.34, MAT.oakTimber);
            for (let b = 0; b < 5; b++) {
                const be = 247700 + b * 7.6;
                const bn = 362610 - b * 2.6;
                wb.addBngPolygonTower(be, bn, 2.25, 0.24, 0.20, 0.95, 6, MAT.oakTimber);
            }
            wb.addBngPolygonTower(247709, 362611, 2.25, 0.24, 0.18, 6.2, 6, MAT.oakTimber);
            wb.addBngBeam(247709, 362611, 7.8, 247703, 362604, 8.9, 0.22, MAT.oakTimber);
        }
    }

    return wb.toProp('caernarfon-castle-and-walls', 'structure', {
        label: era === 'medieval_1315ad'
            ? 'Caernarfon Castle (Surveyed OSM Towers, 1:1 Scale) & Ordered Burgage Borough'
            : 'Caernarfon Castle (UNESCO) & Surveyed Town Walls (Muriau Tref)',
        bng: 'SH 4779 6267',
    });
}

// ---------------------------------------------------------------------------
// 6. REAL TRUE-POLYGON OSM + OVERTURE MAPS TOWN EXTRUSION (1890 Victorian Core vs 2026 Full 2,789-Building Town)
// ---------------------------------------------------------------------------
function buildExtrudedOsmTown(
    gis: GisGpuResources,
    mode: 'victorian_1890' | 'modern_2026',
): PropInstance {
    const tb = new BngWorldBuilder(CAERNARFON_LANDMARKS.walledTownCentre.easting, CAERNARFON_LANDMARKS.walledTownCentre.northing, gis);
    const victorianPalette: Array<{ mat: PropMaterial; style: 1 | 2 | 3 }> = [
        { mat: MAT.welshStone, style: 2 },
        { mat: MAT.welshRenderWarm, style: 1 },
        { mat: MAT.welshRenderCream, style: 1 },
        { mat: MAT.welshStone, style: 2 },
        { mat: MAT.welshRenderOchre, style: 1 },
        { mat: MAT.victorianBrick, style: 3 },
    ];
    const modernPalette: Array<{ mat: PropMaterial; style: 1 | 2 | 3 }> = [
        { mat: MAT.welshRenderCream, style: 1 },
        { mat: MAT.welshStone, style: 2 },
        { mat: MAT.welshRenderWarm, style: 1 },
        { mat: MAT.welshRender, style: 1 },
        { mat: MAT.welshRenderSlate, style: 1 },
        { mat: MAT.welshRenderOchre, style: 1 },
        { mat: MAT.victorianBrick, style: 3 },
        { mat: MAT.welshStone, style: 2 },
    ];
    const palette = mode === 'victorian_1890' ? victorianPalette : modernPalette;
    const roofPalette = [MAT.welshSlate, MAT.slateRoofDark, MAT.slateRoofMid];

    let bldCount = 0;
    const polyList: readonly OsmPolyBuilding[] = gis.osmPolyBuildings;

    for (const b of polyList) {
        // In 1890 Victorian era, include only the authentic 19th-century historic town envelope
        // (Walled Town, Y Maes, Pool Street, Eastgate, Segontium Terrace & Twthill — excluding modern post-1960s estates & Victoria Dock flats!)
        if (mode === 'victorian_1890') {
            const inWalls = pointInPolygon2D(b.e, b.n, WALLED_TOWN_INTERIOR);
            const dCastle = Math.hypot(b.e - 247880, b.n - 362750);
            if (!inWalls && (dCastle > 460 || b.n > 362985 || b.n < 362520)) continue;
            // Keep North-bank Slate Quay apron clear for our Victorian warehouses & steam train
            if (b.e >= 247710 && b.e <= 247940 && b.n >= 362555 && b.n <= 362635) continue;
        } else {
            // In 2026 Modern era, exclude buildings overlapping Segontium Visitor Centre (built explicitly)
            if (Math.hypot(b.e - 248574, b.n - 362378) < 12) continue;
        }

        const kind = b.kind.toLowerCase();
        const isMvtSupplement = b.id >= 900_000_000;
        const inWalledCore = pointInPolygon2D(b.e, b.n, WALLED_TOWN_INTERIOR) || (b.e >= 247880 && b.e <= 248080 && b.n >= 362660 && b.n <= 362900);
        // Overture Maps supplemented suburban terraces are residential houses (only genuine OSM retail/commercial or walled High Street blocks get shopfronts!)
        const isCommercial = (!isMvtSupplement && (kind === 'retail' || kind === 'commercial' || kind === 'industrial' || kind === 'warehouse' || kind === 'supermarket' || kind === 'office'))
            || (inWalledCore && b.h >= 7.0 && b.id % 3 === 0);
        const isLargeFlat = !isMvtSupplement && (kind === 'supermarket' || kind === 'warehouse' || kind === 'industrial');
        const pick = palette[b.id % palette.length]!;
        let wallMat = pick.mat;
        let facadeStyle: 1 | 2 | 3 | 4 = pick.style;
        if (isCommercial) {
            facadeStyle = 4;
            wallMat = isLargeFlat && mode === 'modern_2026' ? MAT.modernConcrete : pick.mat;
        }
        const roofMat = roofPalette[b.id % roofPalette.length]!;

        tb.addBngExtrudedPolygon(b.pts, gis, b.h, wallMat, roofMat, {
            pitchMaxM: isCommercial ? 1.85 : 2.55,
            ridgeM: b.ridge,
            flatOnly: isLargeFlat && mode === 'modern_2026',
            facadeStyle,
            edgeRoles: b.edges,
        });
        bldCount++;
    }

    return tb.toProp(`caernarfon-osm-town-${mode}`, 'structure', {
        label: mode === 'modern_2026'
            ? `2026 Modern Caernarfon (${bldCount} Surveyed OSM + Overture Maps Buildings)`
            : `1890 Victorian Caernarfon Core (${bldCount} Surveyed Buildings)`,
        source: 'OpenStreetMap + Overture Maps + Wales 1 m LiDAR DSM (EPSG:27700)',
    });
}

// ---------------------------------------------------------------------------
// 7. 1890 VICTORIAN ERA: Authentic NORTH-BANK Slate Quay (`Cei Llechi`) & NORTH Victoria Dock!
// ---------------------------------------------------------------------------
function buildVictorianSlateQuayAndDock(gis: GisGpuResources, includeProceduralLamps = true): PropInstance {
    const qb = new BngWorldBuilder(247800, 362605, gis);
    addWelshDryStoneWalls(qb, gis);

    // AUTHENTIC NORTH-BANK SLATE QUAY (`Cei Llechi`) directly beneath Caernarfon Castle (E 247710..247945, N 362565..362628)!
    // Follows the real 3.2 m ODN stone embankment visible on our LiDAR & Sentinel-2 imagery!
    qb.addBngBox(247822, 362598, -2.8, 178, 5.9, 26, 0.34, MAT.welshStone);

    // AUTHENTIC NORTH VICTORIA DOCK (1870) stone quays framing the real marina basin NORTH of Walled Town!
    qb.addBngBox(247735, 363042, -2.8, 18, 5.8, 92, -0.58, MAT.welshStone);
    qb.addBngBox(247815, 363095, -2.8, 96, 5.8, 16, -0.58, MAT.welshStone);

    // Warm lantern bulbs aligned with Victorian harbour gas lamps along the North-Bank Slate Quay edge
    for (let l = 0; l < 7; l++) {
        const le = 247738 + l * 24;
        const ln = 362614 - l * 8.6;
        if (includeProceduralLamps) {
            qb.addBngPolygonTower(le, ln, 3.05, 0.14, 0.09, 4.2, 6, MAT.ironDark);
        }
        qb.addBngBox(le, ln, 7.25, 0.28, 0.38, 0.28, 0, MAT.warmGlow);
    }

    // 4 Victorian iron harbor jib cranes along the waterside edge of Slate Quay (North bank!)
    const cranes: Array<[number, number, number]> = [
        [247755, 362606, 1.1], [247796, 362592, 0.85], [247838, 362578, 1.25], [247878, 362563, 0.7],
    ];
    for (const [ce, cn, cyaw] of cranes) {
        qb.addBngBox(ce, cn, 3.05, 2.8, 3.1, 2.8, cyaw, MAT.ironDark);
        qb.addBngPolygonTower(ce, cn, 5.9, 0.46, 0.30, 9.2, 6, MAT.ironDark);
        qb.addBngBox(ce + Math.cos(cyaw) * 3.8, cn + Math.sin(cyaw) * 3.8, 12.6, 9.8, 0.62, 0.62, -cyaw, MAT.ironDark);
        qb.addBngBox(ce + Math.cos(cyaw) * 7.0, cn + Math.sin(cyaw) * 7.0, 6.8, 2.2, 1.4, 1.8, -cyaw, MAT.blueSlateStack);
    }

    // 3 Victorian brick-and-slate harbor sheds + blue Dinorwig slate export stacks along North-Bank Slate Quay!
    const sheds: Array<[number, number, number, number, number]> = [
        [247790, 362612, 22, 9.5, 0.34],
        [247838, 362596, 26, 10.5, 0.34],
        [247885, 362578, 22, 9.5, 0.34],
    ];
    for (const [se, sn, sw, sd, syaw] of sheds) {
        qb.addBngBox(se, sn, 3.0, sw, 5.4, sd, syaw, MAT.victorianBrick);
        qb.addBngBox(se, sn, 3.1, 3.6, 3.0, sd + 0.14, syaw, MAT.darkRecess);
        qb.addBngGableRoof(se, sn, 8.4, sw, sd, 2.4, syaw, MAT.welshSlate, 0.4);
        for (let s = 0; s < 3; s++) {
            qb.addBngBox(se - 6 + s * 5.2, sn - 7.0, 3.05, 3.4, 1.7, 2.2, syaw, MAT.blueSlateStack);
        }
    }

    // Parked narrow-gauge steam quarry locomotive + 5 blue slate wagons on North-Bank Slate Quay siding
    const locoE = 247765, locoN = 362604;
    qb.addBngBox(locoE, locoN, 3.15, 5.8, 2.2, 1.9, 0.34, MAT.steamRed);
    qb.addBngPolygonTower(locoE - 1.8, locoN + 0.65, 5.2, 0.36, 0.42, 2.0, 8, MAT.ironDark);
    qb.addBngBox(locoE + 1.5, locoN - 0.55, 5.25, 2.0, 1.65, 1.8, 0.34, MAT.brass);
    for (let w = 1; w <= 5; w++) {
        const we = locoE + w * 4.0 * Math.cos(-0.34);
        const wn = locoN + w * 4.0 * Math.sin(-0.34);
        qb.addBngBox(we, wn, 3.10, 3.1, 1.15, 1.65, 0.34, MAT.ironDark);
        qb.addBngBox(we, wn, 4.05, 2.7, 0.90, 1.4, 0.34, MAT.blueSlateStack);
    }

    return qb.toProp('victorian-slate-quay', 'structure', {
        label: '1890 North-Bank Slate Quay (Cei Llechi), Victoria Dock, Jib Cranes & Steam Train',
        bng: 'SH 4780 6261',
    });
}

// ---------------------------------------------------------------------------
// 8. Smooth Era Roads, Surveyed Bridges & Real OSM Welsh Highland Railway
// ---------------------------------------------------------------------------
function buildEraRoads(gis: GisGpuResources, era: HistoricalEra): PropInstance {
    const wb = new BngWorldBuilder(248050, 362480, gis);

    // Exact surveyed OSM bridge span for Pont yr Aber (Aber Swing Bridge, SH 4766 6263)!
    const pontYrAber: Array<[number, number]> = [
        [247616, 362613], [247656, 362631], [247696, 362647],
    ];

    if (era === 'roman_200ad') {
        // Sarn Helen SW approach from Segontium SW gate down to Seiont timber trestle crossing
        const sarnHelenSW: Array<[number, number]> = [
            [248473, 362349], [248395, 362362], [248265, 362388], [248115, 362418],
            [247990, 362442], [247942, 362468], [247888, 362488], [247740, 362458], [247550, 362385],
        ];
        addBngRoadRibbon(wb, gis, sarnHelenSW, 4.8, MAT.cobbleRoad, MAT.romanStone, { bridgeMinAlt: 3.6, railStyle: 'timber', roadCode: 12, sidewalkW: 0 });

        // Authentic surveyed OSM Roman road running NE out of Segontium NE gate (`osm-historic.json`: [248589, 362473] -> [249260, 362808])!
        const romanRoadNE: Array<[number, number]> = [
            [248569, 362447], [248589, 362473], [248820, 362588], [249060, 362708], [249260, 362808],
        ];
        addBngRoadRibbon(wb, gis, romanRoadNE, 4.4, MAT.earthTrack, MAT.romanDarkStone, { railStyle: 'none', roadCode: 12, sidewalkW: 0 });

        // Vicus approach lane out of Segontium NW gate
        addBngRoadRibbon(wb, gis, [
            [248463, 362456], [248400, 362510], [248340, 362558],
        ], 3.8, MAT.earthTrack, MAT.romanDarkStone, { railStyle: 'none', roadCode: 12, sidewalkW: 0 });
    } else if (era === 'medieval_1315ad') {
        // Royal King's Road descending from Porth Mawr / Y Maes across Medieval Stone Arch Bridge over Seiont
        const kingRoad: Array<[number, number]> = [
            [247908, 362825], [247945, 362745], [247952, 362645], [247958, 362535],
            [247964, 362468], [247968, 362395], [247962, 362295], [247925, 362160],
        ];
        addBngRoadRibbon(wb, gis, kingRoad, 5.2, MAT.cobbleRoad, MAT.edwardLimestone, { bridgeMinAlt: 4.8, railStyle: 'stone', roadCode: 11, sidewalkW: 0.75 });

        // Quarry supply track from Castle East Gate up to robbed Segontium ruins
        addBngRoadRibbon(wb, gis, [
            [247945, 362685], [248120, 362595], [248320, 362495], [248465, 362428],
        ], 3.8, MAT.earthTrack, MAT.dryStoneWall, { railStyle: 'none', roadCode: 12, sidewalkW: 0 });

        // Real intra-mural medieval cobble lanes (`Stryd Fawr` & `Stryd y Castell`) — distinct layerBiasM prevents crossing Z-fighting
        addBngRoadRibbon(wb, gis, [[247708, 362820], [247808, 362819], [247904, 362826]], 4.0, MAT.cobbleRoad, MAT.edwardLimestone, { railStyle: 'none', smoothCorners: false, roadCode: 11, sidewalkW: 0.80, layerBiasM: 0.025 });
        addBngRoadRibbon(wb, gis, [[247805, 362707], [247808, 362819], [247820, 362936]], 3.8, MAT.cobbleRoad, MAT.edwardLimestone, { railStyle: 'none', smoothCorners: false, roadCode: 11, sidewalkW: 0.80, layerBiasM: 0.0 });
    } else if (era === 'victorian_1890') {
        // Real Pont yr Aber Swing Bridge connecting North-bank Slate Quay to Coed Helen!
        addBngRoadRibbon(wb, gis, pontYrAber, 3.8, MAT.welshStone, MAT.ironDark, { bridgeMinAlt: 4.2, railStyle: 'steel', forceBridge: true, smoothCorners: false, roadCode: 11, sidewalkW: 0.65, layerBiasM: 0.06 });

        // Real Welsh Highland / Nantlle Narrow-Gauge Slate Railway traced directly from OSM railway polylines!
        const whrWays = gis.osmRoads.filter((r) => r.railway);
        for (let wi = 0; wi < whrWays.length; wi++) {
            const rw = whrWays[wi]!;
            const micro = ((rw.id * 2654435761) >>> 0) % 7 * 0.004;
            for (const seg of clipPolylineToBounds(rw.pts, 247150, 249100, 361650, 363600)) {
                addBngRoadRibbon(wb, gis, seg, 2.6, MAT.blueSlateStack, MAT.ironDark, { bridgeMinAlt: 4.0, railStyle: 'steel', deckLift: 0.30, smoothCorners: false, stepM: 3.0, roadCode: 13, sidewalkW: 0, layerBiasM: 0.08 + micro });
            }
        }
        // Quay spur connecting Welsh Highland terminal (`[248010, 362556]`) right onto North-bank Slate Quay!
        addBngRoadRibbon(wb, gis, [[248010, 362556], [247925, 362575], [247835, 362598], [247735, 362614]], 2.5, MAT.blueSlateStack, MAT.ironDark, { railStyle: 'steel', deckLift: 0.30, smoothCorners: false, roadCode: 13, sidewalkW: 0, layerBiasM: 0.115 });

        // Real OSM Victorian town streets with authentic granite cobbles, curbs & flagstone sidewalks (per-road micro-offset prevents junction Z-fighting)!
        const keepNames = /Pool Street|Constantine Road|Ffordd Santes Helen|Stryd Fawr|Stryd yr Eglwys|Stryd y Castell|Y Maes|Pen Deitsh|Bangor Street|Crown Street|Bridge Street|Castle Ditch|Northgate/i;
        for (let ri = 0; ri < gis.osmRoads.length; ri++) {
            const r = gis.osmRoads[ri]!;
            if (r.railway) continue;
            if (!r.name || !keepNames.test(r.name)) continue;
            const micro = (((r.id ^ (ri * 17)) * 2654435761) >>> 0) % 11 * 0.0045;
            for (const seg of clipPolylineToBounds(r.pts, 247250, 249000, 361900, 363350)) {
                addBngRoadRibbon(wb, gis, seg, Math.min(6.4, Math.max(3.8, r.width)), MAT.cobbleRoad, MAT.welshStone, { bridgeMinAlt: 4.6, railStyle: 'stone', smoothCorners: false, stepM: 3.0, roadCode: 11, sidewalkW: 1.15, layerBiasM: micro });
            }
        }
    } else {
        // 2026 MODERN: Complete High-Fidelity Procedural UK Street Network (Asphalt, Tire Wear, Dashed Centerlines,
        // Double-Yellows, Raised Granite Curbs, Flagstone Sidewalks, Curved Stone Viaducts & Narrow-Gauge Rail!)
        // Every road receives a strict class tier + deterministic per-road millimeter offset so intersecting roads are NEVER coplanar!
        addBngRoadRibbon(wb, gis, pontYrAber, 3.8, MAT.asphaltRoad, MAT.ironDark, { bridgeMinAlt: 4.2, railStyle: 'steel', forceBridge: true, smoothCorners: false, roadCode: 10, sidewalkW: 0.75, layerBiasM: 0.12 });

        for (let ri = 0; ri < gis.osmRoads.length; ri++) {
            const r = gis.osmRoads[ri]!;
            if (r.name === 'Pont yr Aber') continue;
            const hw = r.highway;
            // Render all true drivable streets, historic pedestrian streets, bridges & narrow-gauge railways inside the 2 km core
            const isRail = Boolean(r.railway);
            const isMain = hw === 'primary' || hw === 'secondary' || hw === 'tertiary';
            const isLocal = hw === 'unclassified' || hw === 'residential' || hw === 'living_street';
            const isPed = hw === 'pedestrian';
            if (!isRail && !isMain && !isLocal && !isPed && !r.bridge) continue;
            if (!isRail && r.width < 2.2) continue;

            // Deterministic per-road micro-offset (0..36 mm in 4 mm steps) within its highway tier eliminates same-class junction Z-fighting
            const micro = ((((r.id ^ (ri * 31)) * 2654435761) >>> 0) % 10) * 0.004;
            const clipped = clipPolylineToBounds(r.pts, 247150, 249100, 361650, 363600);
            for (let si = 0; si < clipped.length; si++) {
                const seg = clipped[si]!;
                const segMicro = micro + si * 0.002;
                if (isRail) {
                    addBngRoadRibbon(wb, gis, seg, 2.6, MAT.blueSlateStack, MAT.ironDark, {
                        bridgeMinAlt: 4.4, railStyle: 'steel', forceBridge: r.bridge, deckLift: 0.30,
                        smoothCorners: false, stepM: 3.2, roadCode: 13, sidewalkW: 0, layerBiasM: 0.15 + segMicro,
                    });
                } else if (isPed) {
                    addBngRoadRibbon(wb, gis, seg, Math.min(5.2, Math.max(3.2, r.width)), MAT.cobbleRoad, MAT.welshStone, {
                        bridgeMinAlt: 4.4, railStyle: 'stone', forceBridge: r.bridge,
                        smoothCorners: false, stepM: 3.2, roadCode: 11, sidewalkW: 0.85, layerBiasM: -0.045 + segMicro,
                    });
                } else if (isMain) {
                    const tierBase = hw === 'primary' ? 0.105 : hw === 'secondary' ? 0.065 : 0.025;
                    addBngRoadRibbon(wb, gis, seg, Math.min(8.6, Math.max(5.8, r.width)), MAT.asphaltRoad, MAT.welshStone, {
                        bridgeMinAlt: 4.8, railStyle: 'stone', forceBridge: r.bridge,
                        smoothCorners: false, stepM: r.bridge ? 2.2 : 3.2, roadCode: 10,
                        sidewalkW: r.bridge ? 1.25 : 1.55, urbanMarkings: true, layerBiasM: tierBase + segMicro,
                    });
                } else {
                    addBngRoadRibbon(wb, gis, seg, Math.min(6.0, Math.max(3.8, r.width)), MAT.asphaltRoad, MAT.welshStone, {
                        bridgeMinAlt: 4.5, railStyle: 'stone', forceBridge: r.bridge,
                        smoothCorners: false, stepM: r.bridge ? 2.2 : 3.6, roadCode: 10,
                        sidewalkW: r.bridge ? 0.95 : 1.15, urbanMarkings: false, layerBiasM: -0.015 + segMicro,
                    });
                }
            }
        }
    }

    return wb.toProp(`caernarfon-roads-${era}`, 'road', {
        label: era === 'roman_200ad'
            ? 'Smooth Terrain-Draped Sarn Helen Roman Highway & Timber Trestle Bridge'
            : era === 'medieval_1315ad'
                ? 'Smooth Medieval Cobble Lanes, Intra-Mural Streets & Stone Arch Bridge'
                : era === 'victorian_1890'
                    ? 'Pont yr Aber Swing Bridge, Real OSM Welsh Highland Railway & Victorian Cobble Streets'
                    : '2026 Full UK Asphalt Street Network, Raised Granite Curbs, Flagstone Sidewalks & Smooth Bridges',
    });
}

// ---------------------------------------------------------------------------
// 9. Provenance Labels (Snapped to Exact Surveyed BNG Landmarks!)
// ---------------------------------------------------------------------------
export function getCaernarfonLabels(gis: GisGpuResources, era: HistoricalEra): ProvenanceLabel[] {
    const at = (e: number, n: number, liftM: number): Vec3 => bngToPlanetWorld(e, n, gis.sampleElevation(e, n) + liftM);

    if (era === 'roman_200ad') {
        return [
            { id: 'lbl-segontium', title: 'Segontium Auxiliary Fort', bng: 'SH 4852 6240', detail: '200 AD · Cohors I Sunicorum · 164×138 m surveyed fort', position: at(248521, 362398, 20), accent: '#f6ad55' },
            { id: 'lbl-vicus', title: 'Roman Vicus & Bath Terrace', bng: 'SH 4844 6260', detail: 'Civilian strip-houses lining NW gate road', position: at(248410, 362520, 13), accent: '#f6ad55' },
            { id: 'lbl-seiont-bridge', title: 'Sarn Helen Timber Crossing', bng: 'SH 4796 6245', detail: 'Roman timber trestle bridge over River Seiont', position: at(247952, 362465, 13), accent: '#63b3ed' },
            { id: 'lbl-headland', title: 'Undeveloped Seiont Headland', bng: 'SH 4779 6267', detail: 'Wooded bedrock promontory (1,083 yrs before Castle)', position: at(247789, 362666, 16), accent: '#68d391' },
        ];
    }

    if (era === 'medieval_1315ad') {
        return [
            { id: 'lbl-castle', title: 'Caernarfon Castle', bng: 'SH 4779 6267', detail: '1315 AD · Surveyed 9-tower Edwardian fortress (1:1 scale)', position: at(247789, 362666, 30), accent: '#90cdf4' },
            { id: 'lbl-walled-town', title: 'Edwardian Walled Borough', bng: 'SH 4780 6282', detail: 'Surveyed Muriau Tref walls & planned burgage grid', position: at(247805, 362855, 22), accent: '#90cdf4' },
            { id: 'lbl-segontium-robbed', title: 'Segontium (Robbed Ruins)', bng: 'SH 4852 6240', detail: 'Dressed Roman stone quarried for Castle 1283–1330', position: at(248521, 362398, 15), accent: '#fbd38d' },
            { id: 'lbl-medieval-bridge', title: 'Medieval Stone Arch Bridge', bng: 'SH 4796 6245', detail: 'Multi-arch royal masonry crossing over Seiont', position: at(247965, 362445, 15), accent: '#63b3ed' },
        ];
    }

    if (era === 'victorian_1890') {
        return [
            { id: 'lbl-castle-vic', title: 'Caernarfon Castle', bng: 'SH 4779 6267', detail: 'Overlooking bustling Victorian slate harbour', position: at(247789, 362666, 30), accent: '#f6ad55' },
            { id: 'lbl-slate-quay', title: 'Slate Quay (Cei Llechi)', bng: 'SH 4780 6261', detail: 'North-bank Dinorwig slate docks, cranes & steam rail', position: at(247835, 362598, 17), accent: '#fc8181' },
            { id: 'lbl-aber-bridge', title: 'Pont yr Aber Swing Bridge', bng: 'SH 4766 6263', detail: 'Seiont mouth crossing linking Quay to Coed Helen', position: at(247658, 362632, 13), accent: '#63b3ed' },
            { id: 'lbl-victoria-dock', title: 'Victoria Dock (1870)', bng: 'SH 4778 6305', detail: 'North slate export basin on Menai Strait', position: at(247780, 363050, 18), accent: '#90cdf4' },
        ];
    }

    return [
        { id: 'lbl-castle-modern', title: 'Caernarfon Castle (UNESCO)', bng: 'SH 4779 6267', detail: 'Surveyed fortress + 2,789 OSM & Overture Maps buildings', position: at(247789, 362666, 30), accent: '#a3bffa' },
        { id: 'lbl-victoria-modern', title: 'Victoria Dock Marina', bng: 'SH 4778 6305', detail: 'Whole-Planet Earth + 64 km Wales + 1 m LiDAR DSM', position: at(247785, 363055, 18), accent: '#63b3ed' },
        { id: 'lbl-segontium-park', title: 'Segontium Archaeological Park', bng: 'SH 4852 6240', detail: 'Excavated Roman fort ringed by complete terraced streets', position: at(248521, 362398, 16), accent: '#fbd38d' },
        { id: 'lbl-snowdon', title: 'Yr Wyddfa / Dinorwig Corridor →', bng: 'SH 6098 5437', detail: '64 km North Wales DEM & satellite to 1,085 m ODN', position: at(249150, 361860, 36), accent: '#68d391' },
    ];
}

// ---------------------------------------------------------------------------
// Master Scene Assembler
// ---------------------------------------------------------------------------
interface EraCache {
    water: PropInstance | null;
    eras: Partial<Record<string, {
        structures: PropInstance[];
        roads: PropInstance;
    }>>;
}
const eraCache: EraCache = { water: null, eras: {} };

export function clearCaernarfonCache(): void {
    eraCache.water = null;
    eraCache.eras = {};
}

export function buildCaernarfonEraProps(
    gis: GisGpuResources,
    era: HistoricalEra,
    layers: GisLayerVisibility = DEFAULT_LAYER_VISIBILITY,
    aaaInstancedActive = false,
): PropInstance[] {
    if (!eraCache.water) {
        eraCache.water = buildCaernarfonWater(gis);
    }

    const cacheKey = `${era}:${aaaInstancedActive ? 'aaa' : 'base'}`;
    let bucket = eraCache.eras[cacheKey];
    if (!bucket) {
        const useFallbackLamps = !aaaInstancedActive;
        let structures: PropInstance[];
        if (era === 'roman_200ad') {
            structures = [buildSegontiumFortFull(gis)];
        } else if (era === 'medieval_1315ad') {
            structures = [
                buildCaernarfonCastleAndWalls(gis, era, true),
                buildSegontiumRuins(gis, false),
            ];
        } else if (era === 'victorian_1890') {
            structures = [
                buildCaernarfonCastleAndWalls(gis, era, false),
                buildSegontiumRuins(gis, false),
                buildVictorianSlateQuayAndDock(gis, useFallbackLamps),
                buildExtrudedOsmTown(gis, 'victorian_1890'),
            ];
        } else {
            structures = [
                buildCaernarfonCastleAndWalls(gis, era, false),
                buildSegontiumRuins(gis, true),
                buildExtrudedOsmTown(gis, 'modern_2026'),
            ];
        }

        bucket = {
            structures,
            roads: buildEraRoads(gis, era),
        };
        eraCache.eras[cacheKey] = bucket;
    }

    const out: PropInstance[] = [];
    if (layers.structures) out.push(...bucket.structures);
    if (layers.roads) out.push(bucket.roads);
    if (layers.water && eraCache.water) out.push(eraCache.water);
    return out;
}

export function placePropAtBng(
    gis: GisGpuResources,
    id: string,
    easting: number,
    northing: number,
    mesh: PropMeshData,
    opts: { altOffsetM?: number; yaw?: number; scale?: number | Vec3; kind?: string; meta?: Record<string, unknown> } = {},
): PropInstance {
    const elev = gis.sampleElevation(easting, northing);
    return {
        id,
        kind: opts.kind ?? 'structure',
        position: bngToPlanetWorld(easting, northing, elev + (opts.altOffsetM ?? 0)),
        basis: bngTangentBasis(easting, northing),
        yaw: opts.yaw ?? 0,
        scale: opts.scale ?? 1,
        mesh,
        meta: { bngEasting: easting, bngNorthing: northing, elevationODN: Number(elev.toFixed(2)), ...(opts.meta ?? {}) },
    };
}
