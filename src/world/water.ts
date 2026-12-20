/**
 * WHY: topology-driven animated alpine rivers, streams, and lakes for mote.gs.
 * Uses the animated water mode in `props.wgsl` (`roughness < 0`): Beer-Lambert optical absorption
 * over mote's real submerged Gaussian-splat pebbles/boulders, animated capillary ripples locked to
 * world coordinates, white shoreline/boulder-wrap foam, and Fresnel sky + sun glint reflections.
 */
import type { Vec3 } from '../camera.ts';
import type { PropInstance } from '../gpu/props.ts';
import { MeshBuilder, hexColor } from './meshKit.ts';
import type { GridSample, TopologyGrid } from './topology.ts';
import { RADIUS } from './ground.ts';

export interface RiverSample {
    readonly position: Vec3;
    readonly tangent: Vec3;
    readonly up: Vec3;
    readonly right: Vec3;
    readonly altitude: number;
    readonly widthM: number;
    readonly flowSpeed: number;
}

export interface BuiltRiver {
    readonly prop: PropInstance;
    readonly samples: RiverSample[];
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

function catmullRom(p0: number, p1: number, p2: number, p3: number, t: number): number {
    const t2 = t * t, t3 = t2 * t;
    return 0.5 * (
        (2 * p1)
        + (-p0 + p2) * t
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
        + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
    );
}

/**
 * Build a meandering, terrain-hugging animated river ribbon along a GPU-surveyed drainage channel.
 * The ribbon floats `depthLiftM` above the valley floor so mote's real Gaussian-splat banks clip
 * the water organically and real submerged boulders poke through wrapped in white foam!
 */
export function buildRiverFromChannel(
    grid: TopologyGrid,
    channel: readonly GridSample[],
    opts: {
        id?: string;
        widthM?: number;
        depthLiftM?: number;
        clarity?: number;
        deepColorHex?: number;
        subdivisionsPerSeg?: number;
    } = {},
): BuiltRiver | null {
    if (channel.length < 3) return null;
    const widthM = opts.widthM ?? 14;
    const depthLiftM = opts.depthLiftM ?? 1.45;
    const clarity = opts.clarity ?? 1.35;
    const deepColor = hexColor(opts.deepColorHex ?? 0x0b4b5c);
    const sub = opts.subdivisionsPerSeg ?? 4;

    // 1. Smooth control points in local (fwdM, rightM) coordinates
    const pts: Array<{ fwdM: number; rightM: number; alt: number }> = [];
    for (let i = 0; i < channel.length - 1; i++) {
        const p0 = channel[Math.max(0, i - 1)]!;
        const p1 = channel[i]!;
        const p2 = channel[i + 1]!;
        const p3 = channel[Math.min(channel.length - 1, i + 2)]!;
        const steps = i === channel.length - 2 ? sub + 1 : sub;
        for (let s = 0; s < steps; s++) {
            const t = s / sub;
            const fm = catmullRom(p0.fwdM, p1.fwdM, p2.fwdM, p3.fwdM, t);
            const rm = catmullRom(p0.rightM, p1.rightM, p2.rightM, p3.rightM, t);
            const sampled = grid.sampleLocal(fm, rm);
            pts.push({ fwdM: fm, rightM: rm, alt: sampled.altitude });
        }
    }
    if (pts.length < 2) return null;

    // 2. Enforce gentle monotonic downhill surface profile so water never climbs uphill
    const surfaceAlts = pts.map((p) => p.alt + depthLiftM);
    for (let i = 1; i < surfaceAlts.length; i++) {
        surfaceAlts[i] = Math.min(surfaceAlts[i]!, surfaceAlts[i - 1]! - 0.015);
    }
    // Smooth the vertical water profile gently
    for (let pass = 0; pass < 2; pass++) {
        for (let i = 1; i < surfaceAlts.length - 1; i++) {
            surfaceAlts[i] = 0.25 * surfaceAlts[i - 1]! + 0.5 * surfaceAlts[i]! + 0.25 * surfaceAlts[i + 1]!;
        }
    }

    // 3. Build planetary surface samples + water mesh centred on the first point's tangent frame
    const anchor = grid.anchor;
    const r0 = Math.hypot(...anchor);
    const [originX, originY, originZ] = anchor;
    // Use world-aligned identity basis centred at anchor so vertices sit directly at (worldPos - anchor)!
    const samples: RiverSample[] = [];
    const mb = new MeshBuilder();
    const acrossSegs = 4; // cross-stream tessellation for smooth spherical curvature

    const toWorldAtAlt = (fm: number, rm: number, alt: number): Vec3 => {
        const px = anchor[0] + grid.fwd[0] * fm + grid.right[0] * rm;
        const py = anchor[1] + grid.fwd[1] * fm + grid.right[1] * rm;
        const pz = anchor[2] + grid.fwd[2] * fm + grid.right[2] * rm;
        const pr = Math.hypot(px, py, pz) || r0;
        const targetR = RADIUS + alt;
        return [(px / pr) * targetR, (py / pr) * targetR, (pz / pr) * targetR];
    };

    const rowVerts: number[][] = [];
    for (let i = 0; i < pts.length; i++) {
        const cur = pts[i]!;
        const prev = pts[Math.max(0, i - 1)]!;
        const next = pts[Math.min(pts.length - 1, i + 1)]!;
        const alt = surfaceAlts[i]!;
        const pos = toWorldAtAlt(cur.fwdM, cur.rightM, alt);
        const pPrev = toWorldAtAlt(prev.fwdM, prev.rightM, surfaceAlts[Math.max(0, i - 1)]!);
        const pNext = toWorldAtAlt(next.fwdM, next.rightM, surfaceAlts[Math.min(pts.length - 1, i + 1)]!);

        const up = unit(pos);
        const tangent = unit([pNext[0] - pPrev[0], pNext[1] - pPrev[1], pNext[2] - pPrev[2]]);
        const right = unit(cross(tangent, up));
        const segLen = Math.max(0.5, Math.hypot(pNext[0] - pPrev[0], pNext[1] - pPrev[1], pNext[2] - pPrev[2]));
        const drop = Math.max(0, surfaceAlts[Math.max(0, i - 1)]! - surfaceAlts[Math.min(pts.length - 1, i + 1)]!);
        const slope = drop / segLen;
        const flowSpeed = Math.min(3.5, 0.75 + slope * 14.0);
        // Widen subtly downstream
        const tFrac = i / Math.max(1, pts.length - 1);
        const localW = widthM * (0.78 + 0.48 * tFrac);
        samples.push({ position: pos, tangent, up, right, altitude: alt, widthM: localW, flowSpeed });

        const flowVec: Vec3 = [tangent[0] * flowSpeed, tangent[1] * flowSpeed, tangent[2] * flowSpeed];
        const row: number[] = [];
        for (let k = 0; k <= acrossSegs; k++) {
            const u = k / acrossSegs - 0.5;
            const wx = pos[0] + right[0] * (u * localW);
            const wy = pos[1] + right[1] * (u * localW);
            const wz = pos[2] + right[2] * (u * localW);
            // Snap cross-section vertex onto constant planetary elevation `alt`
            const wr = Math.hypot(wx, wy, wz) || 1;
            const tr = RADIUS + alt;
            const sx = (wx / wr) * tr;
            const sy = (wy / wr) * tr;
            const sz = (wz / wr) * tr;
            row.push(mb.pushVertex(
                [sx - originX, sy - originY, sz - originZ],
                up,
                { color: deepColor, roughness: -1.0, emissive: flowVec, metallic: clarity },
            ));
        }
        rowVerts.push(row);
    }

    for (let i = 0; i < rowVerts.length - 1; i++) {
        const rA = rowVerts[i]!;
        const rB = rowVerts[i + 1]!;
        for (let k = 0; k < acrossSegs; k++) {
            mb.addQuad(rA[k]!, rA[k + 1]!, rB[k + 1]!, rB[k]!);
        }
    }

    return {
        prop: {
            id: opts.id ?? 'alpine-river',
            kind: 'water',
            position: [...anchor],
            basis: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            water: true,
            castsShadow: false,
            mesh: mb.build(),
            meta: { label: 'Alpine River', lengthSamples: samples.length, widthM },
        },
        samples,
    };
}

/**
 * Build a spherical-curved crystal-clear alpine lake / mountain tarn flooding a natural valley basin.
 */
export function buildAlpineLake(
    centerPos: Vec3,
    opts: {
        id?: string;
        radiusM?: number;
        waterLevelOffsetM?: number;
        clarity?: number;
        deepColorHex?: number;
        rings?: number;
        segments?: number;
    } = {},
): PropInstance {
    const radiusM = opts.radiusM ?? 85;
    const levelOffset = opts.waterLevelOffsetM ?? 3.8;
    const clarity = opts.clarity ?? 1.65;
    const deepColor = hexColor(opts.deepColorHex ?? 0x073b52);
    const rings = opts.rings ?? 12;
    const segs = opts.segments ?? 40;

    const rBase = Math.hypot(...centerPos);
    const surfaceR = rBase + levelOffset;
    const up = unit(centerPos);
    const pole: Vec3 = Math.abs(up[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
    const east = unit(cross(pole, up));
    const north = unit(cross(up, east));
    const origin: Vec3 = [up[0] * surfaceR, up[1] * surfaceR, up[2] * surfaceR];
    const gentleBreeze: Vec3 = [east[0] * 0.35 + north[0] * 0.2, east[1] * 0.35 + north[1] * 0.2, east[2] * 0.35 + north[2] * 0.2];

    const mb = new MeshBuilder();
    const mat = { color: deepColor, roughness: -1.0, emissive: gentleBreeze, metallic: clarity };
    const centerIdx = mb.pushVertex([0, 0, 0], up, mat);

    const ringIdxs: number[][] = [];
    for (let ri = 1; ri <= rings; ri++) {
        const dist = (ri / rings) * radiusM;
        const row: number[] = [];
        for (let si = 0; si < segs; si++) {
            const a = (si / segs) * Math.PI * 2;
            const ca = Math.cos(a), sa = Math.sin(a);
            const wx = origin[0] + (east[0] * ca + north[0] * sa) * dist;
            const wy = origin[1] + (east[1] * ca + north[1] * sa) * dist;
            const wz = origin[2] + (east[2] * ca + north[2] * sa) * dist;
            const wr = Math.hypot(wx, wy, wz) || 1;
            const sx = (wx / wr) * surfaceR;
            const sy = (wy / wr) * surfaceR;
            const sz = (wz / wr) * surfaceR;
            row.push(mb.pushVertex([sx - origin[0], sy - origin[1], sz - origin[2]], [sx / surfaceR, sy / surfaceR, sz / surfaceR], mat));
        }
        ringIdxs.push(row);
    }

    const firstRing = ringIdxs[0]!;
    for (let si = 0; si < segs; si++) {
        mb.addTri(centerIdx, firstRing[si]!, firstRing[(si + 1) % segs]!);
    }
    for (let ri = 0; ri < rings - 1; ri++) {
        const a = ringIdxs[ri]!;
        const b = ringIdxs[ri + 1]!;
        for (let si = 0; si < segs; si++) {
            const sn = (si + 1) % segs;
            mb.addQuad(a[si]!, b[si]!, b[sn]!, a[sn]!);
        }
    }

    return {
        id: opts.id ?? 'alpine-lake',
        kind: 'water',
        position: origin,
        basis: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        water: true,
        castsShadow: false,
        mesh: mb.build(),
        meta: { label: 'Alpine Tarn Lake', radiusM, surfaceAltitudeM: Number((surfaceR - RADIUS).toFixed(1)) },
    };
}
