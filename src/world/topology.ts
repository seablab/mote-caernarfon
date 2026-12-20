/**
 * WHY: high-level planetary topology analyzer built on top of GPU TerrainSurvey (`src/gpu/survey.ts`).
 * Surveys a local region of mote's planet in ~1-2ms and provides:
 *  - Exact surface height/normal lookup anywhere inside the surveyed patch
 *  - Flat buildable terrace/plateau discovery (for villages, landing pads, outposts)
 *  - Ridge peak / vantage crest discovery (for watchtowers, radar masts, beacons)
 *  - A* minimum-grade terrain pathfinding (carves natural mountain switchbacks & contour roads)
 *  - Steepest-descent valley / drainage river routing & alpine basin discovery
 *  - Compact JSON topology summary fed directly to Tornus / SubQ Savant
 */
import type { Vec3 } from '../camera.ts';
import type { SurveyHit, TerrainSurvey } from '../gpu/survey.ts';

export interface SurveyPatchOptions {
    /** Forward distance from anchor to the centre of the surveyed patch (metres). Default 140. */
    forwardCenterM?: number;
    /** Right offset from anchor to centre of patch (metres). Default 0. */
    rightCenterM?: number;
    /** Half-width (left/right) of surveyed patch in metres. Default 160. */
    halfWidthM?: number;
    /** Half-length (front/back) of surveyed patch in metres. Default 160. */
    halfLengthM?: number;
    /** Grid columns along right axis. Default 33. */
    cols?: number;
    /** Grid rows along forward axis. Default 33. */
    rows?: number;
}

export interface GridSample extends SurveyHit {
    readonly row: number;
    readonly col: number;
    /** Local forward coordinate relative to anchor (metres). */
    readonly fwdM: number;
    /** Local right coordinate relative to anchor (metres). */
    readonly rightM: number;
    /** Local elevation delta relative to anchor altitude (metres). */
    readonly relAlt: number;
}

export interface TopologySummary {
    surveyedPoints: number;
    validPoints: number;
    boundsMeters: { fwdMin: number; fwdMax: number; rightMin: number; rightMax: number };
    elevationMeters: { min: number; max: number; median: number; anchor: number };
    slopeStats: { gentleUnder15Pct: number; moderate15to30Pct: number; steepOver30Pct: number };
    buildablePlateaus: Array<{ fwdM: number; rightM: number; altM: number; slopeDeg: number; pos: Vec3 }>;
    ridgePeaks: Array<{ fwdM: number; rightM: number; altM: number; slopeDeg: number; pos: Vec3 }>;
    valleyFloor: { fwdM: number; rightM: number; altM: number; pos: Vec3 } | null;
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

export class TopologyGrid {
    readonly anchor: Vec3;
    readonly up: Vec3;
    readonly fwd: Vec3;
    readonly right: Vec3;
    readonly anchorAlt: number;
    readonly cols: number;
    readonly rows: number;
    readonly fwdMin: number;
    readonly fwdMax: number;
    readonly rightMin: number;
    readonly rightMax: number;
    readonly cellFwdM: number;
    readonly cellRightM: number;
    readonly samples: GridSample[];

    constructor(
        anchor: Vec3,
        up: Vec3,
        fwd: Vec3,
        right: Vec3,
        cols: number,
        rows: number,
        fwdMin: number,
        fwdMax: number,
        rightMin: number,
        rightMax: number,
        hits: SurveyHit[],
    ) {
        this.anchor = [...anchor];
        this.up = up;
        this.fwd = fwd;
        this.right = right;
        this.anchorAlt = Math.hypot(...anchor) - 6371000;
        this.cols = cols;
        this.rows = rows;
        this.fwdMin = fwdMin;
        this.fwdMax = fwdMax;
        this.rightMin = rightMin;
        this.rightMax = rightMax;
        this.cellFwdM = (fwdMax - fwdMin) / Math.max(1, rows - 1);
        this.cellRightM = (rightMax - rightMin) / Math.max(1, cols - 1);

        this.samples = new Array(rows * cols);
        for (let r = 0; r < rows; r++) {
            const fwdM = fwdMin + r * this.cellFwdM;
            for (let c = 0; c < cols; c++) {
                const rightM = rightMin + c * this.cellRightM;
                const idx = r * cols + c;
                const h = hits[idx]!;
                this.samples[idx] = {
                    ...h,
                    row: r,
                    col: c,
                    fwdM,
                    rightM,
                    relAlt: h.altitude - this.anchorAlt,
                };
            }
        }
    }

    at(row: number, col: number): GridSample {
        const r = Math.max(0, Math.min(this.rows - 1, row));
        const c = Math.max(0, Math.min(this.cols - 1, col));
        return this.samples[r * this.cols + c]!;
    }

    /** Project local `(fwdM, rightM)` to approximate planetary coordinates on the surveyed surface via bilinear interpolation. */
    sampleLocal(fwdM: number, rightM: number): { position: Vec3; normal: Vec3; altitude: number; slopeDeg: number; valid: boolean } {
        const rf = Math.max(0, Math.min(this.rows - 1.0001, (fwdM - this.fwdMin) / this.cellFwdM));
        const cf = Math.max(0, Math.min(this.cols - 1.0001, (rightM - this.rightMin) / this.cellRightM));
        const r0 = Math.floor(rf), c0 = Math.floor(cf);
        const r1 = Math.min(this.rows - 1, r0 + 1), c1 = Math.min(this.cols - 1, c0 + 1);
        const tr = rf - r0, tc = cf - c0;

        const s00 = this.at(r0, c0), s01 = this.at(r0, c1), s10 = this.at(r1, c0), s11 = this.at(r1, c1);
        const valid = s00.valid && s01.valid && s10.valid && s11.valid;
        const w00 = (1 - tr) * (1 - tc), w01 = (1 - tr) * tc, w10 = tr * (1 - tc), w11 = tr * tc;

        const pos: Vec3 = [
            s00.position[0] * w00 + s01.position[0] * w01 + s10.position[0] * w10 + s11.position[0] * w11,
            s00.position[1] * w00 + s01.position[1] * w01 + s10.position[1] * w10 + s11.position[1] * w11,
            s00.position[2] * w00 + s01.position[2] * w01 + s10.position[2] * w10 + s11.position[2] * w11,
        ];
        const normal = unit([
            s00.normal[0] * w00 + s01.normal[0] * w01 + s10.normal[0] * w10 + s11.normal[0] * w11,
            s00.normal[1] * w00 + s01.normal[1] * w01 + s10.normal[1] * w10 + s11.normal[1] * w11,
            s00.normal[2] * w00 + s01.normal[2] * w01 + s10.normal[2] * w10 + s11.normal[2] * w11,
        ]);
        const altitude = s00.altitude * w00 + s01.altitude * w01 + s10.altitude * w10 + s11.altitude * w11;
        const slopeDeg = s00.slopeDeg * w00 + s01.slopeDeg * w01 + s10.slopeDeg * w10 + s11.slopeDeg * w11;
        return { position: pos, normal, altitude, slopeDeg, valid };
    }

    /** Compute local roughness/relief within a 1-cell neighbourhood (metres). */
    localRelief(row: number, col: number): number {
        const center = this.at(row, col);
        let lo = center.altitude, hi = center.altitude;
        for (let dr = -1; dr <= 1; dr++) {
            for (let dc = -1; dc <= 1; dc++) {
                const n = this.at(row + dr, col + dc);
                if (!n.valid) continue;
                lo = Math.min(lo, n.altitude);
                hi = Math.max(hi, n.altitude);
            }
        }
        return hi - lo;
    }

    /** Find the flattest, well-spaced buildable sites (villages, outposts, landing pads). */
    findFlatSites(opts: {
        count?: number;
        maxSlopeDeg?: number;
        minSpacingM?: number;
        minFwdM?: number;
        maxFwdM?: number;
        minRightM?: number;
        maxRightM?: number;
        preferNear?: { fwdM: number; rightM: number };
    } = {}): GridSample[] {
        const count = opts.count ?? 8;
        const maxSlope = opts.maxSlopeDeg ?? 20;
        const minSpacing = opts.minSpacingM ?? 24;
        const minFwd = opts.minFwdM ?? this.fwdMin + this.cellFwdM;
        const maxFwd = opts.maxFwdM ?? this.fwdMax - this.cellFwdM;
        const minRight = opts.minRightM ?? this.rightMin + this.cellRightM;
        const maxRight = opts.maxRightM ?? this.rightMax - this.cellRightM;

        const candidates: Array<{ s: GridSample; score: number }> = [];
        for (let r = 1; r < this.rows - 1; r++) {
            for (let c = 1; c < this.cols - 1; c++) {
                const s = this.at(r, c);
                if (!s.valid || s.slopeDeg > maxSlope) continue;
                if (s.fwdM < minFwd || s.fwdM > maxFwd || s.rightM < minRight || s.rightM > maxRight) continue;
                const relief = this.localRelief(r, c);
                let score = s.slopeDeg * 1.6 + relief * 2.4;
                if (opts.preferNear) {
                    const d = Math.hypot(s.fwdM - opts.preferNear.fwdM, s.rightM - opts.preferNear.rightM);
                    score += d * 0.08;
                }
                candidates.push({ s, score });
            }
        }
        candidates.sort((a, b) => a.score - b.score);

        const picked: GridSample[] = [];
        for (const cand of candidates) {
            if (picked.length >= count) break;
            const ok = picked.every((p) => Math.hypot(p.fwdM - cand.s.fwdM, p.rightM - cand.s.rightM) >= minSpacing);
            if (ok) picked.push(cand.s);
        }
        return picked;
    }

    /** Find high-prominence ridge crests suitable for watchtowers, radar masts, or landmarks. */
    findRidgePeaks(opts: { count?: number; minSpacingM?: number; minFwdM?: number; maxFwdM?: number } = {}): GridSample[] {
        const count = opts.count ?? 4;
        const minSpacing = opts.minSpacingM ?? 45;
        const minFwd = opts.minFwdM ?? this.fwdMin + this.cellFwdM * 2;
        const maxFwd = opts.maxFwdM ?? this.fwdMax - this.cellFwdM * 2;

        const candidates: Array<{ s: GridSample; score: number }> = [];
        for (let r = 2; r < this.rows - 2; r++) {
            for (let c = 2; c < this.cols - 2; c++) {
                const s = this.at(r, c);
                if (!s.valid || s.slopeDeg > 34 || s.fwdM < minFwd || s.fwdM > maxFwd) continue;
                // Prominence over surrounding 2-cell ring
                let avg = 0, n = 0;
                for (let dr = -2; dr <= 2; dr += 2) {
                    for (let dc = -2; dc <= 2; dc += 2) {
                        if (dr === 0 && dc === 0) continue;
                        avg += this.at(r + dr, c + dc).altitude;
                        n++;
                    }
                }
                const prominence = s.altitude - avg / Math.max(1, n);
                candidates.push({ s, score: s.altitude + prominence * 2.5 - s.slopeDeg * 0.35 });
            }
        }
        candidates.sort((a, b) => b.score - a.score);

        const picked: GridSample[] = [];
        for (const cand of candidates) {
            if (picked.length >= count) break;
            if (picked.every((p) => Math.hypot(p.fwdM - cand.s.fwdM, p.rightM - cand.s.rightM) >= minSpacing)) {
                picked.push(cand.s);
            }
        }
        return picked;
    }

    /**
     * A* minimum-grade terrain pathfinder between two grid cells.
     * Heavily penalizes steep travel grades and steep side-slopes so roads naturally carve switchbacks
     * and follow contour curves across hillsides.
     */
    findRoadPath(
        start: { row: number; col: number },
        goal: { row: number; col: number },
        opts: { maxGrade?: number; slopeWeight?: number; gradeWeight?: number } = {},
    ): GridSample[] {
        const maxGrade = opts.maxGrade ?? 0.24;
        const slopeWeight = opts.slopeWeight ?? 2.8;
        const gradeWeight = opts.gradeWeight ?? 18.0;
        const total = this.rows * this.cols;
        const idxOf = (r: number, c: number) => r * this.cols + c;
        const sIdx = idxOf(start.row, start.col);
        const gIdx = idxOf(goal.row, goal.col);
        const goalSample = this.at(goal.row, goal.col);

        const gScore = new Float64Array(total).fill(Infinity);
        const fScore = new Float64Array(total).fill(Infinity);
        const cameFrom = new Int32Array(total).fill(-1);
        const closed = new Uint8Array(total);
        const open: number[] = [sIdx];
        gScore[sIdx] = 0;
        const s0 = this.samples[sIdx]!;
        fScore[sIdx] = Math.hypot(s0.fwdM - goalSample.fwdM, s0.rightM - goalSample.rightM);

        const dirs: ReadonlyArray<[number, number]> = [
            [-1, 0], [1, 0], [0, -1], [0, 1],
            [-1, -1], [-1, 1], [1, -1], [1, 1],
        ];

        while (open.length > 0) {
            let bestPos = 0;
            let bestF = fScore[open[0]!]!;
            for (let i = 1; i < open.length; i++) {
                const f = fScore[open[i]!]!;
                if (f < bestF) { bestF = f; bestPos = i; }
            }
            const cur = open[bestPos]!;
            open[bestPos] = open[open.length - 1]!;
            open.pop();

            if (cur === gIdx) break;
            if (closed[cur]) continue;
            closed[cur] = 1;

            const cr = Math.floor(cur / this.cols);
            const cc = cur % this.cols;
            const curS = this.samples[cur]!;

            for (const [dr, dc] of dirs) {
                const nr = cr + dr, nc = cc + dc;
                if (nr < 0 || nr >= this.rows || nc < 0 || nc >= this.cols) continue;
                const nxt = idxOf(nr, nc);
                if (closed[nxt]) continue;
                const nxtS = this.samples[nxt]!;
                if (!nxtS.valid) continue;

                const dist = Math.hypot((nr - cr) * this.cellFwdM, (nc - cc) * this.cellRightM);
                const dAlt = Math.abs(nxtS.altitude - curS.altitude);
                const grade = dAlt / Math.max(dist, 0.5);
                const gradeExcess = Math.max(0, grade - maxGrade);
                const sideSlope = nxtS.slopeDeg / 45;
                // Cost rewards smooth contour traversal and switchbacks over straight-up-cliff climbs
                const stepCost = dist * (1.0 + gradeWeight * grade * grade + 90.0 * gradeExcess * gradeExcess + slopeWeight * sideSlope * sideSlope);
                const tentative = gScore[cur]! + stepCost;
                if (tentative < gScore[nxt]!) {
                    cameFrom[nxt] = cur;
                    gScore[nxt] = tentative;
                    fScore[nxt] = tentative + Math.hypot(nxtS.fwdM - goalSample.fwdM, nxtS.rightM - goalSample.rightM);
                    open.push(nxt);
                }
            }
        }

        const path: GridSample[] = [];
        let cur = gIdx;
        if (cameFrom[cur] === -1 && cur !== sIdx) return [];
        while (cur !== -1) {
            path.push(this.samples[cur]!);
            if (cur === sIdx) break;
            cur = cameFrom[cur]!;
        }
        path.reverse();
        return path;
    }

    /**
     * Find the natural steepest-descent drainage channel (valley river/stream) across the grid.
     * Computes D8 flow accumulation across every grid cell so the river traces the true terrain valley!
     */
    traceDrainageChannel(minLengthCells = 8): { channel: GridSample[]; basin: GridSample } {
        const total = this.rows * this.cols;
        const down = new Int32Array(total).fill(-1);
        const accum = new Float32Array(total).fill(1);
        const order = Array.from({ length: total }, (_, i) => i)
            .filter((i) => this.samples[i]!.valid)
            .sort((a, b) => this.samples[b]!.altitude - this.samples[a]!.altitude);

        // Compute steepest downhill neighbour for every cell (D8)
        for (const idx of order) {
            const r = Math.floor(idx / this.cols), c = idx % this.cols;
            const cur = this.samples[idx]!;
            let bestDrop = 0;
            let bestN = -1;
            for (let dr = -1; dr <= 1; dr++) {
                for (let dc = -1; dc <= 1; dc++) {
                    if (dr === 0 && dc === 0) continue;
                    const nr = r + dr, nc = c + dc;
                    if (nr < 0 || nr >= this.rows || nc < 0 || nc >= this.cols) continue;
                    const nIdx = nr * this.cols + nc;
                    const ns = this.samples[nIdx]!;
                    if (!ns.valid) continue;
                    const dist = Math.hypot(dr * this.cellFwdM, dc * this.cellRightM);
                    const slope = (cur.altitude - ns.altitude) / Math.max(dist, 0.5);
                    if (slope > bestDrop) {
                        bestDrop = slope;
                        bestN = nIdx;
                    }
                }
            }
            down[idx] = bestN;
            if (bestN >= 0) accum[bestN] = accum[bestN]! + accum[idx]!;
        }

        // Start from the highest-accumulation outlet cell inside the inner grid and trace UPSTREAM along highest inflow!
        let outlet = order[order.length - 1] ?? 0;
        let bestAccum = -1;
        for (let r = 1; r < this.rows - 1; r++) {
            for (let c = 1; c < this.cols - 1; c++) {
                const idx = r * this.cols + c;
                if (accum[idx]! > bestAccum) {
                    bestAccum = accum[idx]!;
                    outlet = idx;
                }
            }
        }

        // Trace upstream from outlet to headwaters by picking highest-accum feeder at each step
        const revPath: GridSample[] = [this.samples[outlet]!];
        const visited = new Uint8Array(total);
        visited[outlet] = 1;
        let cur = outlet;
        for (let step = 0; step < Math.max(this.rows, this.cols) * 2; step++) {
            const cr = Math.floor(cur / this.cols), cc = cur % this.cols;
            let bestFeeder = -1;
            let bestFeederAccum = -1;
            for (let dr = -1; dr <= 1; dr++) {
                for (let dc = -1; dc <= 1; dc++) {
                    if (dr === 0 && dc === 0) continue;
                    const nr = cr + dr, nc = cc + dc;
                    if (nr < 0 || nr >= this.rows || nc < 0 || nc >= this.cols) continue;
                    const nIdx = nr * this.cols + nc;
                    if (visited[nIdx]) continue;
                    if (down[nIdx] === cur && accum[nIdx]! > bestFeederAccum) {
                        bestFeederAccum = accum[nIdx]!;
                        bestFeeder = nIdx;
                    }
                }
            }
            if (bestFeeder < 0) break;
            visited[bestFeeder] = 1;
            revPath.push(this.samples[bestFeeder]!);
            cur = bestFeeder;
        }
        revPath.reverse();

        // Fallback if the terrain patch is a pure convex slope with a short drainage line: trace downhill from a mid-upper ridge
        if (revPath.length < minLengthCells) {
            let start = order[Math.floor(order.length * 0.25)] ?? 0;
            const trace: GridSample[] = [];
            const seen = new Uint8Array(total);
            while (start >= 0 && !seen[start]) {
                seen[start] = 1;
                trace.push(this.samples[start]!);
                start = down[start]!;
            }
            return { channel: trace.length >= revPath.length ? trace : revPath, basin: (trace[trace.length - 1] ?? this.samples[outlet]!) };
        }

        return { channel: revPath, basin: this.samples[outlet]! };
    }

    /** Compact topology report for Tornus's `window.__TORNUS_APP_STATE__()` context snapshot. */
    summarizeForTornus(): TopologySummary {
        const valid = this.samples.filter((s) => s.valid);
        const alts = valid.map((s) => s.altitude).sort((a, b) => a - b);
        const gentle = valid.filter((s) => s.slopeDeg < 15).length;
        const mod = valid.filter((s) => s.slopeDeg >= 15 && s.slopeDeg < 30).length;
        const steep = valid.length - gentle - mod;
        const pct = (n: number) => Math.round((n / Math.max(1, valid.length)) * 100);
        const roundPos = (p: Vec3): Vec3 => [Number(p[0].toFixed(2)), Number(p[1].toFixed(2)), Number(p[2].toFixed(2))];

        const plateaus = this.findFlatSites({ count: 4, maxSlopeDeg: 22, minSpacingM: 32 }).map((s) => ({
            fwdM: Math.round(s.fwdM),
            rightM: Math.round(s.rightM),
            altM: Number(s.altitude.toFixed(1)),
            slopeDeg: Number(s.slopeDeg.toFixed(1)),
            pos: roundPos(s.position),
        }));
        const peaks = this.findRidgePeaks({ count: 3, minSpacingM: 50 }).map((s) => ({
            fwdM: Math.round(s.fwdM),
            rightM: Math.round(s.rightM),
            altM: Number(s.altitude.toFixed(1)),
            slopeDeg: Number(s.slopeDeg.toFixed(1)),
            pos: roundPos(s.position),
        }));
        const lowest = valid.reduce<GridSample | null>((best, s) => (!best || s.altitude < best.altitude ? s : best), null);

        return {
            surveyedPoints: this.samples.length,
            validPoints: valid.length,
            boundsMeters: {
                fwdMin: Math.round(this.fwdMin),
                fwdMax: Math.round(this.fwdMax),
                rightMin: Math.round(this.rightMin),
                rightMax: Math.round(this.rightMax),
            },
            elevationMeters: {
                min: Number((alts[0] ?? this.anchorAlt).toFixed(1)),
                max: Number((alts[alts.length - 1] ?? this.anchorAlt).toFixed(1)),
                median: Number((alts[Math.floor(alts.length / 2)] ?? this.anchorAlt).toFixed(1)),
                anchor: Number(this.anchorAlt.toFixed(1)),
            },
            slopeStats: {
                gentleUnder15Pct: pct(gentle),
                moderate15to30Pct: pct(mod),
                steepOver30Pct: pct(steep),
            },
            buildablePlateaus: plateaus,
            ridgePeaks: peaks,
            valleyFloor: lowest
                ? { fwdM: Math.round(lowest.fwdM), rightM: Math.round(lowest.rightM), altM: Number(lowest.altitude.toFixed(1)), pos: roundPos(lowest.position) }
                : null,
        };
    }
}

/**
 * Survey a rectangular patch of mote's planet in front of `(anchor, ahead)` using the GPU octree.
 */
export async function surveyLocalPatch(
    survey: TerrainSurvey,
    anchor: Vec3,
    ahead: Vec3,
    opts: SurveyPatchOptions = {},
): Promise<TopologyGrid> {
    const fwdCenter = opts.forwardCenterM ?? 145;
    const rightCenter = opts.rightCenterM ?? 0;
    const halfW = opts.halfWidthM ?? 165;
    const halfL = opts.halfLengthM ?? 165;
    const cols = opts.cols ?? 33;
    const rows = opts.rows ?? 33;

    const r0 = Math.hypot(anchor[0], anchor[1], anchor[2]) || 6371000;
    const up: Vec3 = [anchor[0] / r0, anchor[1] / r0, anchor[2] / r0];
    const d = ahead[0] * up[0] + ahead[1] * up[1] + ahead[2] * up[2];
    const fwd = unit([ahead[0] - up[0] * d, ahead[1] - up[1] * d, ahead[2] - up[2] * d]);
    const right = unit(cross(fwd, up));

    const fwdMin = fwdCenter - halfL;
    const fwdMax = fwdCenter + halfL;
    const rightMin = rightCenter - halfW;
    const rightMax = rightCenter + halfW;

    const points: Vec3[] = new Array(rows * cols);
    for (let r = 0; r < rows; r++) {
        const fm = fwdMin + (r / Math.max(1, rows - 1)) * (fwdMax - fwdMin);
        for (let c = 0; c < cols; c++) {
            const rm = rightMin + (c / Math.max(1, cols - 1)) * (rightMax - rightMin);
            const px = anchor[0] + fwd[0] * fm + right[0] * rm;
            const py = anchor[1] + fwd[1] * fm + right[1] * rm;
            const pz = anchor[2] + fwd[2] * fm + right[2] * rm;
            const pr = Math.hypot(px, py, pz) || 1;
            points[r * cols + c] = [(px / pr) * r0, (py / pr) * r0, (pz / pr) * r0];
        }
    }

    const hits = await survey.probePoints(points, 420, 1500);
    return new TopologyGrid(anchor, up, fwd, right, cols, rows, fwdMin, fwdMax, rightMin, rightMax, hits);
}
