/**
 * WHY: topology-hugging A* roadways, mountain switchbacks, stone retaining embankments, guardrails,
 * streetlamps, and automatic arched viaduct bridges spanning gullies and rivers on mote's planet.
 */
import type { Vec3 } from '../camera.ts';
import type { PropInstance } from '../gpu/props.ts';
import { MeshBuilder, hexColor } from './meshKit.ts';
import type { GridSample, TopologyGrid } from './topology.ts';
import { RADIUS } from './ground.ts';

export interface RoadNode {
    readonly position: Vec3;
    readonly tangent: Vec3;
    readonly up: Vec3;
    readonly right: Vec3;
    readonly altitude: number;
    readonly groundAlt: number;
    readonly distanceM: number;
    readonly isBridge: boolean;
}

export interface BuiltRoad {
    readonly prop: PropInstance;
    readonly nodes: RoadNode[];
    readonly totalLengthM: number;
    /** Evaluate smoothly interpolated world position, forward tangent, and up normal at arc distance `s` (metres). */
    sampleAtDistance(s: number): { position: Vec3; tangent: Vec3; up: Vec3; right: Vec3 };
}

export type RoadStyle = 'asphalt' | 'cobble' | 'dirt';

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
 * Build a smooth, ground-hugging roadway with deep sloped stone retaining walls (so it never floats
 * on steep alpine slopes!), curbs, center markings, guardrails, lamps, and viaduct piers over dips.
 */
export function buildTerrainRoad(
    grid: TopologyGrid,
    pathSamples: readonly GridSample[],
    opts: {
        id?: string;
        widthM?: number;
        style?: RoadStyle;
        guardrails?: boolean;
        lamps?: boolean;
        lampSpacingM?: number;
        deckLiftM?: number;
        subdivisionsPerSeg?: number;
        minClearanceAlt?: (fwdM: number, rightM: number) => number | null;
    } = {},
): BuiltRoad | null {
    if (pathSamples.length < 2) return null;
    const widthM = opts.widthM ?? 5.6;
    const style: RoadStyle = opts.style ?? 'asphalt';
    const deckLift = opts.deckLiftM ?? 0.42;
    const sub = opts.subdivisionsPerSeg ?? 4;

    // 1. Subdivide path via Catmull-Rom in local (fwdM, rightM) coordinates
    const rawPts: Array<{ fwdM: number; rightM: number; groundAlt: number; deckAlt: number }> = [];
    for (let i = 0; i < pathSamples.length - 1; i++) {
        const p0 = pathSamples[Math.max(0, i - 1)]!;
        const p1 = pathSamples[i]!;
        const p2 = pathSamples[i + 1]!;
        const p3 = pathSamples[Math.min(pathSamples.length - 1, i + 2)]!;
        const steps = i === pathSamples.length - 2 ? sub + 1 : sub;
        for (let s = 0; s < steps; s++) {
            const t = s / sub;
            const fm = catmullRom(p0.fwdM, p1.fwdM, p2.fwdM, p3.fwdM, t);
            const rm = catmullRom(p0.rightM, p1.rightM, p2.rightM, p3.rightM, t);
            const gSample = grid.sampleLocal(fm, rm);
            // Check higher of left/right shoulders so road cuts cleanly rather than getting buried on side-slopes
            let deck = gSample.altitude + deckLift;
            const clearance = opts.minClearanceAlt?.(fm, rm);
            if (clearance !== null && clearance !== undefined) {
                deck = Math.max(deck, clearance);
            }
            rawPts.push({ fwdM: fm, rightM: rm, groundAlt: gSample.altitude, deckAlt: deck });
        }
    }

    // 2. Smooth vertical profile (12 passes) so road glides over bumps & forms graceful viaduct arcs over streams!
    for (let pass = 0; pass < 12; pass++) {
        for (let i = 1; i < rawPts.length - 1; i++) {
            const smooth = 0.25 * rawPts[i - 1]!.deckAlt + 0.5 * rawPts[i]!.deckAlt + 0.25 * rawPts[i + 1]!.deckAlt;
            const floorAlt = Math.max(
                rawPts[i]!.groundAlt + deckLift * 0.72,
                opts.minClearanceAlt?.(rawPts[i]!.fwdM, rawPts[i]!.rightM) ?? -1e9,
            );
            rawPts[i]!.deckAlt = Math.max(smooth, floorAlt);
        }
    }

    const anchor = grid.anchor;
    const r0 = Math.hypot(...anchor);
    const toWorldAtAlt = (fm: number, rm: number, alt: number): Vec3 => {
        const px = anchor[0] + grid.fwd[0] * fm + grid.right[0] * rm;
        const py = anchor[1] + grid.fwd[1] * fm + grid.right[1] * rm;
        const pz = anchor[2] + grid.fwd[2] * fm + grid.right[2] * rm;
        const pr = Math.hypot(px, py, pz) || r0;
        const targetR = RADIUS + alt;
        return [(px / pr) * targetR, (py / pr) * targetR, (pz / pr) * targetR];
    };

    const nodes: RoadNode[] = [];
    let cumDist = 0;
    for (let i = 0; i < rawPts.length; i++) {
        const cur = rawPts[i]!;
        const prev = rawPts[Math.max(0, i - 1)]!;
        const next = rawPts[Math.min(rawPts.length - 1, i + 1)]!;
        const pos = toWorldAtAlt(cur.fwdM, cur.rightM, cur.deckAlt);
        const pPrev = toWorldAtAlt(prev.fwdM, prev.rightM, prev.deckAlt);
        const pNext = toWorldAtAlt(next.fwdM, next.rightM, next.deckAlt);
        if (i > 0) {
            const pLast = nodes[i - 1]!.position;
            cumDist += Math.hypot(pos[0] - pLast[0], pos[1] - pLast[1], pos[2] - pLast[2]);
        }
        const up = unit(pos);
        const tangent = unit([pNext[0] - pPrev[0], pNext[1] - pPrev[1], pNext[2] - pPrev[2]]);
        const right = unit(cross(tangent, up));
        nodes.push({
            position: pos,
            tangent,
            up,
            right,
            altitude: cur.deckAlt,
            groundAlt: cur.groundAlt,
            distanceM: cumDist,
            isBridge: cur.deckAlt - cur.groundAlt > 1.85,
        });
    }

    // 3. Materials
    const deckMat = style === 'asphalt'
        ? { color: hexColor(0x2a2d33), roughness: 0.82, metallic: 0.0 }
        : style === 'cobble'
            ? { color: hexColor(0x6d6962), roughness: 0.88, metallic: 0.0 }
            : { color: hexColor(0x7c6850), roughness: 0.94, metallic: 0.0 };
    const stripeMat = style === 'asphalt'
        ? { color: hexColor(0xe6be5c), roughness: 0.65, metallic: 0.0 }
        : { color: hexColor(0x88837a), roughness: 0.85, metallic: 0.0 };
    const curbMat = { color: hexColor(0x8a867e), roughness: 0.86, metallic: 0.0 };
    const wallMat = { color: hexColor(0x5e5c57), roughness: 0.92, metallic: 0.0 };
    const railMat = { color: hexColor(0x9ca4ad), roughness: 0.38, metallic: 0.78 };
    const postMat = { color: hexColor(0x3a3f46), roughness: 0.45, metallic: 0.72 };
    const lampGlow = { color: hexColor(0xffe1a8), roughness: 0.2, metallic: 0.0, emissive: [5.5, 3.3, 1.1] as const };

    const mb = new MeshBuilder();
    const ox = anchor[0], oy = anchor[1], oz = anchor[2];
    const hw = widthM * 0.5;
    const curbW = 0.42;
    const curbH = 0.24;
    const skirtDrop = 4.6;
    const skirtFlare = 1.65;

    const localPt = (node: RoadNode, rightOff: number, upOff: number): Vec3 => [
        node.position[0] + node.right[0] * rightOff + node.up[0] * upOff - ox,
        node.position[1] + node.right[1] * rightOff + node.up[1] * upOff - oy,
        node.position[2] + node.right[2] * rightOff + node.up[2] * upOff - oz,
    ];

    // Helper: add quad segment between two road slices
    const addRibbonQuad = (
        a: RoadNode, b: RoadNode,
        r0a: number, u0a: number, r1a: number, u1a: number,
        nHint: Vec3,
        mat: { color: readonly [number, number, number]; roughness?: number; metallic?: number; emissive?: readonly [number, number, number] },
    ) => {
        const i0 = mb.pushVertex(localPt(a, r0a, u0a), nHint, mat);
        const i1 = mb.pushVertex(localPt(a, r1a, u1a), nHint, mat);
        const i2 = mb.pushVertex(localPt(b, r1a, u1a), nHint, mat);
        const i3 = mb.pushVertex(localPt(b, r0a, u0a), nHint, mat);
        mb.addQuad(i0, i1, i2, i3);
    };

    let lastPierDist = -100;
    let lastPostDist = -100;
    let lastLampDist = -100;
    const lampSpacing = opts.lampSpacingM ?? 28;

    for (let i = 0; i < nodes.length - 1; i++) {
        const a = nodes[i]!;
        const b = nodes[i + 1]!;
        const upMid = unit([a.up[0] + b.up[0], a.up[1] + b.up[1], a.up[2] + b.up[2]]);
        const rightMid = unit([a.right[0] + b.right[0], a.right[1] + b.right[1], a.right[2] + b.right[2]]);
        const leftMid: Vec3 = [-rightMid[0], -rightMid[1], -rightMid[2]];

        // Main road deck
        addRibbonQuad(a, b, -hw, 0, hw, 0, upMid, deckMat);

        // Dashed center stripe for asphalt highways
        if (style === 'asphalt' && Math.floor(a.distanceM / 4.5) % 2 === 0) {
            addRibbonQuad(a, b, -0.09, 0.025, 0.09, 0.025, upMid, stripeMat);
        }

        // Raised curbs on both sides
        addRibbonQuad(a, b, -hw - curbW, curbH, -hw, curbH, upMid, curbMat);
        addRibbonQuad(a, b, hw, curbH, hw + curbW, curbH, upMid, curbMat);
        addRibbonQuad(a, b, -hw, 0, -hw, curbH, rightMid, curbMat);
        addRibbonQuad(a, b, hw, curbH, hw, 0, leftMid, curbMat);

        // Sloped stone retaining embankments (on ground sections) or thin bridge deck slab + piers (on bridge sections)
        if (a.isBridge || b.isBridge) {
            // Bridge side girders + underside
            const girderDepth = 1.15;
            addRibbonQuad(a, b, -hw - curbW, curbH, -hw - curbW, -girderDepth, leftMid, wallMat);
            addRibbonQuad(a, b, hw + curbW, -girderDepth, hw + curbW, curbH, rightMid, wallMat);
            addRibbonQuad(a, b, hw + curbW, -girderDepth, -hw - curbW, -girderDepth, [-upMid[0], -upMid[1], -upMid[2]], wallMat);
            // Tall parapet rails on bridges
            addRibbonQuad(a, b, -hw - curbW, curbH + 0.85, -hw - curbW, curbH, leftMid, curbMat);
            addRibbonQuad(a, b, hw + curbW, curbH, hw + curbW, curbH + 0.85, rightMid, curbMat);

            if (a.distanceM - lastPierDist >= 13) {
                lastPierDist = a.distanceM;
                const dropH = Math.max(4.5, a.altitude - a.groundAlt + 3.5);
                addWorldBox(mb, anchor, a.position, a.right, a.up, a.tangent, 0, -girderDepth - dropH * 0.5, 0, widthM * 0.78, dropH, 1.45, wallMat);
            }
        } else {
            // Grounded stone embankment walls anchored 4.6m deep into hillside
            const slopeNLeft = unit([leftMid[0] * 0.85 + upMid[0] * 0.52, leftMid[1] * 0.85 + upMid[1] * 0.52, leftMid[2] * 0.85 + upMid[2] * 0.52]);
            const slopeNRight = unit([rightMid[0] * 0.85 + upMid[0] * 0.52, rightMid[1] * 0.85 + upMid[1] * 0.52, rightMid[2] * 0.85 + upMid[2] * 0.52]);
            addRibbonQuad(a, b, -hw - curbW - skirtFlare, -skirtDrop, -hw - curbW, curbH, slopeNLeft, wallMat);
            addRibbonQuad(a, b, hw + curbW, curbH, hw + curbW + skirtFlare, -skirtDrop, slopeNRight, wallMat);
        }

        // Guardrails along both edges if requested
        if (opts.guardrails) {
            for (const side of [-1, 1]) {
                const rRail = side * (hw + curbW * 0.55);
                const rOut = side > 0 ? rightMid : leftMid;
                addRibbonQuad(a, b, rRail, 0.72, rRail, 0.96, rOut, railMat);
            }
            if (a.distanceM - lastPostDist >= 5.5) {
                lastPostDist = a.distanceM;
                for (const side of [-1, 1]) {
                    addWorldBox(mb, anchor, a.position, a.right, a.up, a.tangent, side * (hw + curbW * 0.55), 0.55, 0, 0.14, 0.95, 0.14, postMat);
                }
            }
        }

        // Warm roadside lamps
        if (opts.lamps && a.distanceM - lastLampDist >= lampSpacing) {
            lastLampDist = a.distanceM;
            const side = Math.round(a.distanceM / lampSpacing) % 2 === 0 ? 1 : -1;
            const rPole = side * (hw + curbW * 0.65);
            addWorldBox(mb, anchor, a.position, a.right, a.up, a.tangent, rPole, 2.6, 0, 0.16, 5.2, 0.16, postMat);
            addWorldBox(mb, anchor, a.position, a.right, a.up, a.tangent, rPole - side * 0.55, 5.15, 0, 1.2, 0.12, 0.14, postMat);
            addWorldBox(mb, anchor, a.position, a.right, a.up, a.tangent, rPole - side * 1.05, 5.02, 0, 0.42, 0.18, 0.24, lampGlow);
        }
    }

    const totalLengthM = nodes[nodes.length - 1]?.distanceM ?? 0;
    const sampleAtDistance = (rawS: number) => {
        const s = Math.max(0, Math.min(totalLengthM, rawS));
        let lo = 0, hi = nodes.length - 1;
        while (lo + 1 < hi) {
            const mid = (lo + hi) >> 1;
            if (nodes[mid]!.distanceM <= s) lo = mid;
            else hi = mid;
        }
        const a = nodes[lo]!, b = nodes[hi]!;
        const span = Math.max(1e-4, b.distanceM - a.distanceM);
        const t = Math.max(0, Math.min(1, (s - a.distanceM) / span));
        const pos: Vec3 = [
            a.position[0] + (b.position[0] - a.position[0]) * t,
            a.position[1] + (b.position[1] - a.position[1]) * t,
            a.position[2] + (b.position[2] - a.position[2]) * t,
        ];
        const tangent = unit([
            a.tangent[0] + (b.tangent[0] - a.tangent[0]) * t,
            a.tangent[1] + (b.tangent[1] - a.tangent[1]) * t,
            a.tangent[2] + (b.tangent[2] - a.tangent[2]) * t,
        ]);
        const up = unit(pos);
        const right = unit(cross(tangent, up));
        return { position: pos, tangent, up, right };
    };

    return {
        prop: {
            id: opts.id ?? 'terrain-road',
            kind: 'road',
            position: [...anchor],
            basis: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            castsShadow: true,
            mesh: mb.build(),
            meta: { label: `Terrain Road (${style})`, lengthM: Math.round(totalLengthM), widthM },
        },
        nodes,
        totalLengthM,
        sampleAtDistance,
    };
}

/** Add an oriented box directly in world-offset space relative to `anchor`. */
function addWorldBox(
    mb: MeshBuilder,
    anchor: Vec3,
    center: Vec3,
    rx: Vec3,
    ry: Vec3,
    rz: Vec3,
    offX: number,
    offY: number,
    offZ: number,
    w: number,
    h: number,
    d: number,
    mat: { color: readonly [number, number, number]; roughness?: number; metallic?: number; emissive?: readonly [number, number, number] },
): void {
    const cx = center[0] + rx[0] * offX + ry[0] * offY + rz[0] * offZ - anchor[0];
    const cy = center[1] + rx[1] * offX + ry[1] * offY + rz[1] * offZ - anchor[1];
    const cz = center[2] + rx[2] * offX + ry[2] * offY + rz[2] * offZ - anchor[2];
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
        const i0 = mb.pushVertex(f.p[0]!, f.n, mat);
        const i1 = mb.pushVertex(f.p[1]!, f.n, mat);
        const i2 = mb.pushVertex(f.p[2]!, f.n, mat);
        const i3 = mb.pushVertex(f.p[3]!, f.n, mat);
        mb.addQuad(i0, i1, i2, i3);
    }
}
