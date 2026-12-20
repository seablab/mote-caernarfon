/**
 * WHY: topology-driven world-building scenarios demonstrating how mote's GPU octree terrain +
 * Tornus's live context unlock realistic settlements, switchback roadways, alpine rivers/lakes,
 * conifer forests, starship landing zones, and living vehicles — all seated flush on real terrain
 * anywhere on the 6,371 km planet.
 */
import type { Vec3 } from '../camera.ts';
import type { PropInstance } from '../gpu/props.ts';
import { planetTangentBasis } from '../gpu/props.ts';
import type { TerrainSurvey } from '../gpu/survey.ts';
import {
    buildAlpineChaletMesh,
    buildLandingPadMesh,
    buildPineTreeMesh,
    buildRadarTowerMesh,
    buildResearchDomeMesh,
    buildRoverMesh,
    buildStarshipMesh,
    buildTimberDockMesh,
    buildVtolShuttleMesh,
    buildWatchtowerMesh,
} from './architecture.ts';
import { buildTerrainRoad, type BuiltRoad } from './roads.ts';
import { surveyLocalPatch, type GridSample, type TopologyGrid } from './topology.ts';
import { buildAlpineLake, buildRiverFromChannel } from './water.ts';

export type ScenarioId = 'pristine' | 'alpine-village' | 'frontier-outpost' | 'canyon-highway' | 'alpine-lake';

export interface ScenarioResult {
    readonly id: ScenarioId;
    readonly props: PropInstance[];
    readonly grid: TopologyGrid | null;
    readonly summary: string;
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

/** Create an animated rover patrolling back and forth smoothly along a surveyed BuiltRoad. */
function makeRoadRover(id: string, road: BuiltRoad, speedMps: number, phaseOffsetM: number, laneRightM = 1.2): PropInstance {
    const mesh = buildRoverMesh();
    const start = road.sampleAtDistance(Math.min(road.totalLengthM, phaseOffsetM));
    const prop: PropInstance = {
        id,
        kind: 'vehicle',
        position: [...start.position],
        basis: [start.right, start.up, start.tangent],
        mesh,
        update(self, time) {
            const len = Math.max(8, road.totalLengthM - 10);
            const raw = (phaseOffsetM + time * speedMps) % (len * 2);
            const forwardDir = raw <= len;
            const dist = 5 + (forwardDir ? raw : len * 2 - raw);
            const s = road.sampleAtDistance(dist);
            const dir: Vec3 = forwardDir ? s.tangent : [-s.tangent[0], -s.tangent[1], -s.tangent[2]];
            const right = unit(cross(dir, s.up));
            const offset = forwardDir ? laneRightM : -laneRightM;
            self.position = [
                s.position[0] + right[0] * offset + s.up[0] * 0.05,
                s.position[1] + right[1] * offset + s.up[1] * 0.05,
                s.position[2] + right[2] * offset + s.up[2] * 0.05,
            ];
            self.basis = [right, s.up, dir];
        },
        meta: { label: 'Expedition Rover', roadId: road.prop.id },
    };
    return prop;
}

/** Create a VTOL recon shuttle flying a smooth banked figure-8 contour patrol over a TopologyGrid. */
function makeVtolPatrol(id: string, grid: TopologyGrid, centerFwdM: number, centerRightM: number, radiusFwdM: number, radiusRightM: number, cruiseAboveM: number, angularSpeed: number, phase: number): PropInstance {
    const mesh = buildVtolShuttleMesh();
    const evalPos = (t: number): Vec3 => {
        const fm = centerFwdM + Math.sin(t) * radiusFwdM;
        const rm = centerRightM + Math.sin(t * 2) * 0.5 * radiusRightM;
        const g = grid.sampleLocal(fm, rm);
        const up = unit(g.position);
        return [
            g.position[0] + up[0] * cruiseAboveM,
            g.position[1] + up[1] * cruiseAboveM,
            g.position[2] + up[2] * cruiseAboveM,
        ];
    };
    const p0 = evalPos(phase);
    return {
        id,
        kind: 'aircraft',
        position: p0,
        mesh,
        update(self, time) {
            const t = phase + time * angularSpeed;
            const cur = evalPos(t);
            const nxt = evalPos(t + 0.08);
            const up = unit(cur);
            const fwd = unit([nxt[0] - cur[0], nxt[1] - cur[1], nxt[2] - cur[2]]);
            const right = unit(cross(fwd, up));
            const trueUp = unit(cross(right, fwd));
            self.position = cur;
            self.basis = [right, trueUp, fwd];
            self.roll = Math.cos(t * 2) * 0.24;
        },
        meta: { label: 'VTOL Recon Shuttle' },
    };
}

/** Scatter altitude- & slope-aware Alpine Pine trees avoiding footprints of buildings, roads, and water. */
function scatterAlpinePines(
    grid: TopologyGrid,
    occupied: Array<{ pos: Vec3; radiusM: number }>,
    opts: { maxCount?: number; seed?: number; minFwdM?: number; maxFwdM?: number; snowlineAltM?: number } = {},
): PropInstance[] {
    const maxCount = opts.maxCount ?? 46;
    const minFwd = opts.minFwdM ?? 22;
    const maxFwd = opts.maxFwdM ?? (grid.fwdMax - 12);
    const snowAlt = opts.snowlineAltM ?? (grid.anchorAlt + 125);
    let s = (opts.seed ?? 1337) >>> 0;
    const rand = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };

    // Pre-build 6 reusable varied pine meshes so GPU work stays light and trees look organic
    const templates = Array.from({ length: 6 }, (_, i) => buildPineTreeMesh({
        height: 8.5 + i * 1.45,
        snowDusted: false,
        seed: 200 + i * 31,
    }));
    const snowTemplates = Array.from({ length: 3 }, (_, i) => buildPineTreeMesh({
        height: 7.5 + i * 1.3,
        snowDusted: true,
        seed: 500 + i * 47,
    }));

    const trees: PropInstance[] = [];
    const distSq = (a: Vec3, b: Vec3) => {
        const dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
        return dx * dx + dy * dy + dz * dz;
    };

    for (let attempt = 0; attempt < maxCount * 14 && trees.length < maxCount; attempt++) {
        const fm = minFwd + rand() * (maxFwd - minFwd);
        const rm = (grid.rightMin + 14) + rand() * (grid.rightMax - grid.rightMin - 28);
        const sample = grid.sampleLocal(fm, rm);
        if (!sample.valid || sample.slopeDeg > 27) continue;
        // Check clearance against buildings, roads, rivers, and other trees
        let clear = true;
        for (const occ of occupied) {
            if (distSq(sample.position, occ.pos) < occ.radiusM * occ.radiusM) {
                clear = false;
                break;
            }
        }
        if (!clear) continue;

        const snowy = sample.altitude > snowAlt;
        const pool = snowy ? snowTemplates : templates;
        const mesh = pool[Math.floor(rand() * pool.length)]!;
        const scale = 0.78 + rand() * 0.48;
        trees.push({
            id: `pine-${trees.length + 1}`,
            kind: 'flora',
            position: sample.position,
            yaw: rand() * Math.PI * 2,
            scale,
            mesh,
            castsShadow: true,
        });
        occupied.push({ pos: sample.position, radiusM: 6.5 });
    }
    return trees;
}

/** Find the grid cell nearest to a target local (fwdM, rightM). */
function nearestCell(grid: TopologyGrid, targetFwd: number, targetRight: number): GridSample {
    const r = Math.max(1, Math.min(grid.rows - 2, Math.round((targetFwd - grid.fwdMin) / grid.cellFwdM)));
    const c = Math.max(1, Math.min(grid.cols - 2, Math.round((targetRight - grid.rightMin) / grid.cellRightM)));
    return grid.at(r, c);
}

/** Orient a yaw angle in `planetTangentBasis(pos)` so local +Z faces toward `targetPos`. */
function yawToward(pos: Vec3, targetPos: Vec3): number {
    const [east, , north] = planetTangentBasis(pos);
    const dx = targetPos[0] - pos[0], dy = targetPos[1] - pos[1], dz = targetPos[2] - pos[2];
    const e = dx * east[0] + dy * east[1] + dz * east[2];
    const n = dx * north[0] + dy * north[1] + dz * north[2];
    return Math.atan2(e, n);
}

/**
 * SCENARIO 1: Alpine Valley Village — GPU-surveyed hillside settlement, stone watchtower on ridge,
 * crystal-clear valley stream & tarn, A* cobblestone switchback road bridging the stream, lamps & pine forest.
 */
export async function buildAlpineVillageScenario(survey: TerrainSurvey, anchor: Vec3, ahead: Vec3): Promise<ScenarioResult> {
    const grid = await surveyLocalPatch(survey, anchor, ahead, {
        forwardCenterM: 125,
        rightCenterM: 0,
        halfWidthM: 145,
        halfLengthM: 125,
        cols: 33,
        rows: 33,
    });

    const props: PropInstance[] = [];
    const occupied: Array<{ pos: Vec3; radiusM: number }> = [];

    // 1. Natural valley drainage river + small basin tarn
    const { channel, basin } = grid.traceDrainageChannel(7);
    const river = buildRiverFromChannel(grid, channel, {
        id: 'village-stream',
        widthM: 13.5,
        depthLiftM: 1.45,
        clarity: 1.5,
        deepColorHex: 0x0b4c5e,
    });
    if (river) {
        props.push(river.prop);
        for (let i = 0; i < river.samples.length; i += 2) {
            occupied.push({ pos: river.samples[i]!.position, radiusM: river.samples[i]!.widthM * 0.68 });
        }
    }
    const tarn = buildAlpineLake(basin.position, {
        id: 'village-tarn',
        radiusM: 42,
        waterLevelOffsetM: 2.8,
        clarity: 1.6,
        deepColorHex: 0x09445a,
    });
    props.push(tarn);
    occupied.push({ pos: basin.position, radiusM: 28 });

    // 2. Crown highest visible ridge crest with Stone Watchtower + blazing beacon
    const peaks = grid.findRidgePeaks({ count: 2, minSpacingM: 55, minFwdM: 65, maxFwdM: 215 });
    const towerSite = peaks[0] ?? nearestCell(grid, 145, -35);
    props.push({
        id: 'village-watchtower',
        kind: 'landmark',
        position: towerSite.position,
        yaw: yawToward(towerSite.position, anchor),
        mesh: buildWatchtowerMesh(),
        meta: { label: 'Ridge Watchtower', altM: Number(towerSite.altitude.toFixed(1)) },
    });
    occupied.push({ pos: towerSite.position, radiusM: 14 });

    // 3. Route A* cobblestone switchback road from foreground -> across village -> up to Watchtower ridge!
    const roadStart = nearestCell(grid, 22, -24);
    const midHub = grid.findFlatSites({ count: 1, maxSlopeDeg: 22, minFwdM: 55, maxFwdM: 125, preferNear: { fwdM: 82, rightM: 12 } })[0]
        ?? nearestCell(grid, 82, 12);
    const leg1 = grid.findRoadPath(roadStart, midHub, { maxGrade: 0.22, gradeWeight: 22 });
    const leg2 = grid.findRoadPath(midHub, towerSite, { maxGrade: 0.24, gradeWeight: 20 });
    const fullPath = [...leg1, ...leg2.slice(1)];

    // Ensure road deck stays at least 2.4m above river water wherever it crosses the stream!
    const riverMinClearance = (fm: number, rm: number): number | null => {
        if (!river) return null;
        const p = grid.sampleLocal(fm, rm).position;
        let maxAlt: number | null = null;
        for (const rs of river.samples) {
            const d = Math.hypot(p[0] - rs.position[0], p[1] - rs.position[1], p[2] - rs.position[2]);
            if (d < rs.widthM * 0.72) {
                const need = rs.altitude + 2.6;
                maxAlt = maxAlt === null ? need : Math.max(maxAlt, need);
            }
        }
        return maxAlt;
    };

    const road = buildTerrainRoad(grid, fullPath, {
        id: 'village-road',
        widthM: 4.8,
        style: 'cobble',
        guardrails: false,
        lamps: true,
        lampSpacingM: 26,
        minClearanceAlt: riverMinClearance,
    });
    if (road) {
        props.push(road.prop);
        for (let i = 0; i < road.nodes.length; i += 2) {
            occupied.push({ pos: road.nodes[i]!.position, radiusM: 6.5 });
        }
        if (road.totalLengthM > 35) {
            props.push(makeRoadRover('village-cart-rover', road, 5.5, 12, 0.8));
        }
    }

    // 4. Populate flat hillside terraces near the village hub with 9 varied Alpine Chalets
    const chaletCandidates = grid.findFlatSites({
        count: 18,
        maxSlopeDeg: 23,
        minSpacingM: 18,
        minFwdM: 34,
        maxFwdM: 185,
        preferNear: { fwdM: midHub.fwdM, rightM: midHub.rightM },
    });
    const roofPalettes = [0x333a44, 0x523228, 0x384237, 0x45362f];
    const wallPalettes = [0xbbaea0, 0xb2a493, 0xc2b6a6, 0xa89986];
    let chaletsBuilt = 0;
    for (const site of chaletCandidates) {
        if (chaletsBuilt >= 9) break;
        const tooClose = occupied.some((o) => {
            const d = Math.hypot(site.position[0] - o.pos[0], site.position[1] - o.pos[1], site.position[2] - o.pos[2]);
            return d < o.radiusM + 5.5;
        });
        if (tooClose) continue;
        const idx = chaletsBuilt++;
        props.push({
            id: `chalet-${idx + 1}`,
            kind: 'building',
            position: site.position,
            yaw: yawToward(site.position, midHub.position) + (idx % 2 === 0 ? 0.18 : -0.18),
            mesh: buildAlpineChaletMesh({
                seed: 100 + idx * 53,
                roofHex: roofPalettes[idx % roofPalettes.length]!,
                wallHex: wallPalettes[idx % wallPalettes.length]!,
            }),
            meta: { label: `Alpine Chalet #${idx + 1}`, slopeDeg: Number(site.slopeDeg.toFixed(1)) },
        });
        occupied.push({ pos: site.position, radiusM: 11.5 });
    }

    // 5. Scatter slope- & altitude-aware Alpine Pine Forest
    const pines = scatterAlpinePines(grid, occupied, { maxCount: 48, seed: 2026 });
    props.push(...pines);

    return {
        id: 'alpine-village',
        props,
        grid,
        summary: `Alpine Village: ${chaletsBuilt} hillside chalets, ridge watchtower, ${road ? Math.round(road.totalLengthM) + 'm' : '0m'} A* cobble road, alpine stream & tarn, ${pines.length} pines.`,
    };
}

/**
 * SCENARIO 2: Frontier Expedition Outpost — Surveyed plateau Starship Landing Pad + 30m Orbital Starship,
 * twin Geodesic Research Domes, ridge Deep-Space Radar Tower, A* asphalt access highway, patrolling Rover & 2 VTOL Shuttles.
 */
export async function buildFrontierOutpostScenario(survey: TerrainSurvey, anchor: Vec3, ahead: Vec3): Promise<ScenarioResult> {
    const grid = await surveyLocalPatch(survey, anchor, ahead, {
        forwardCenterM: 140,
        rightCenterM: 0,
        halfWidthM: 165,
        halfLengthM: 140,
        cols: 33,
        rows: 33,
    });

    const props: PropInstance[] = [];
    const occupied: Array<{ pos: Vec3; radiusM: number }> = [];

    // 1. Flattest mid-foreground plateau -> Starship Landing Pad + Landed 30m Expedition Starship
    const flatSites = grid.findFlatSites({
        count: 8,
        maxSlopeDeg: 22,
        minSpacingM: 34,
        minFwdM: 42,
        maxFwdM: 210,
        preferNear: { fwdM: 88, rightM: -18 },
    });
    const padSite = flatSites[0] ?? nearestCell(grid, 85, -18);
    const padUp = unit(padSite.position);
    props.push({
        id: 'frontier-landing-pad',
        kind: 'infrastructure',
        position: padSite.position,
        mesh: buildLandingPadMesh(14),
        meta: { label: 'Starship Landing Pad', slopeDeg: Number(padSite.slopeDeg.toFixed(1)) },
    });
    props.push({
        id: 'frontier-starship',
        kind: 'starship',
        position: [
            padSite.position[0] + padUp[0] * 1.4,
            padSite.position[1] + padUp[1] * 1.4,
            padSite.position[2] + padUp[2] * 1.4,
        ],
        yaw: yawToward(padSite.position, anchor),
        mesh: buildStarshipMesh(),
        meta: { label: 'Orbital Expedition Starship' },
    });
    occupied.push({ pos: padSite.position, radiusM: 20 });

    // 2. Two Geodesic Research Domes on nearby buildable terraces
    const domeSites: GridSample[] = [];
    for (const s of flatSites.slice(1)) {
        if (domeSites.length >= 2) break;
        const d = Math.hypot(s.position[0] - padSite.position[0], s.position[1] - padSite.position[1], s.position[2] - padSite.position[2]);
        if (d < 34) continue;
        domeSites.push(s);
        props.push({
            id: `frontier-dome-${domeSites.length}`,
            kind: 'structure',
            position: s.position,
            yaw: yawToward(s.position, padSite.position),
            scale: domeSites.length === 1 ? 1.0 : 0.82,
            mesh: buildResearchDomeMesh(),
            meta: { label: `Research Dome ${domeSites.length}` },
        });
        occupied.push({ pos: s.position, radiusM: 18 });
    }

    // 3. Deep-Space Radar Tower on the highest ridge peak
    const peaks = grid.findRidgePeaks({ count: 2, minSpacingM: 55, minFwdM: 90, maxFwdM: 250 });
    const radarSite = peaks[0] ?? nearestCell(grid, 175, 45);
    props.push({
        id: 'frontier-radar-tower',
        kind: 'landmark',
        position: radarSite.position,
        yaw: yawToward(radarSite.position, padSite.position),
        mesh: buildRadarTowerMesh(),
        meta: { label: 'Deep-Space Relay Radar' },
    });
    occupied.push({ pos: radarSite.position, radiusM: 14 });

    // 4. A* Paved Asphalt Mountain Road connecting Landing Pad -> Dome 1 -> Radar Ridge
    const hub = domeSites[0] ?? nearestCell(grid, 110, 28);
    const legA = grid.findRoadPath(padSite, hub, { maxGrade: 0.22, gradeWeight: 20 });
    const legB = grid.findRoadPath(hub, radarSite, { maxGrade: 0.24, gradeWeight: 20 });
    const road = buildTerrainRoad(grid, [...legA, ...legB.slice(1)], {
        id: 'frontier-highway',
        widthM: 5.8,
        style: 'asphalt',
        guardrails: true,
        lamps: true,
        lampSpacingM: 30,
    });
    if (road) {
        props.push(road.prop);
        for (let i = 0; i < road.nodes.length; i += 2) {
            occupied.push({ pos: road.nodes[i]!.position, radiusM: 7 });
        }
        if (road.totalLengthM > 35) {
            props.push(makeRoadRover('frontier-rover-1', road, 7.5, 10, 1.3));
        }
    }

    // 5. Two VTOL Recon Shuttles cruising smooth valley contours
    props.push(makeVtolPatrol('frontier-vtol-1', grid, 120, 0, 75, 95, 34, 0.22, 0.4));
    props.push(makeVtolPatrol('frontier-vtol-2', grid, 165, 25, 90, 110, 52, 0.17, 3.6));

    return {
        id: 'frontier-outpost',
        props,
        grid,
        summary: `Frontier Outpost: 30m Orbital Starship on surveyed pad, ${domeSites.length} Research Domes, Ridge Radar Tower, ${road ? Math.round(road.totalLengthM) + 'm' : '0m'} A* highway, patrolling Rover & 2 VTOL Shuttles.`,
    };
}

/**
 * SCENARIO 3: Canyon Pass Highway — Long-distance A* switchback highway hugging steep alpine flanks
 * with steel guardrails, viaduct piers bridging a valley stream, 3-vehicle illuminated convoy & pine groves.
 */
export async function buildCanyonHighwayScenario(survey: TerrainSurvey, anchor: Vec3, ahead: Vec3): Promise<ScenarioResult> {
    const grid = await surveyLocalPatch(survey, anchor, ahead, {
        forwardCenterM: 155,
        rightCenterM: 0,
        halfWidthM: 185,
        halfLengthM: 150,
        cols: 35,
        rows: 35,
    });

    const props: PropInstance[] = [];
    const occupied: Array<{ pos: Vec3; radiusM: number }> = [];

    // 1. Cross-valley mountain stream
    const { channel } = grid.traceDrainageChannel(8);
    const river = buildRiverFromChannel(grid, channel, {
        id: 'canyon-stream',
        widthM: 14,
        depthLiftM: 1.5,
        clarity: 1.45,
        deepColorHex: 0x0a4a5e,
    });
    if (river) {
        props.push(river.prop);
        for (let i = 0; i < river.samples.length; i += 2) {
            occupied.push({ pos: river.samples[i]!.position, radiusM: river.samples[i]!.widthM * 0.65 });
        }
    }

    // 2. Sweeping long-distance A* mountain switchback highway across the full terrain patch
    const startCell = nearestCell(grid, 26, -125);
    const midCell = nearestCell(grid, 115, 18);
    const endCell = nearestCell(grid, 255, 125);
    const path1 = grid.findRoadPath(startCell, midCell, { maxGrade: 0.20, gradeWeight: 26, slopeWeight: 3.5 });
    const path2 = grid.findRoadPath(midCell, endCell, { maxGrade: 0.20, gradeWeight: 26, slopeWeight: 3.5 });

    const riverClearance = (fm: number, rm: number): number | null => {
        if (!river) return null;
        const p = grid.sampleLocal(fm, rm).position;
        let maxAlt: number | null = null;
        for (const rs of river.samples) {
            const d = Math.hypot(p[0] - rs.position[0], p[1] - rs.position[1], p[2] - rs.position[2]);
            if (d < rs.widthM * 1.15) {
                const blend = Math.max(0, 1 - Math.max(0, d - rs.widthM * 0.55) / (rs.widthM * 0.6));
                const need = rs.altitude + 1.2 + 2.6 * blend;
                maxAlt = maxAlt === null ? need : Math.max(maxAlt, need);
            }
        }
        return maxAlt;
    };

    const highway = buildTerrainRoad(grid, [...path1, ...path2.slice(1)], {
        id: 'canyon-pass-highway',
        widthM: 6.4,
        style: 'asphalt',
        guardrails: true,
        lamps: true,
        lampSpacingM: 34,
        minClearanceAlt: riverClearance,
    });
    if (highway) {
        props.push(highway.prop);
        for (let i = 0; i < highway.nodes.length; i += 2) {
            occupied.push({ pos: highway.nodes[i]!.position, radiusM: 8 });
        }
        if (highway.totalLengthM > 50) {
            props.push(makeRoadRover('convoy-lead', highway, 10.5, 15, 1.5));
            props.push(makeRoadRover('convoy-mid', highway, 10.5, 29, 1.5));
            props.push(makeRoadRover('convoy-tail', highway, 10.5, 43, 1.5));
        }
    }

    // 3. Ridge relay tower + alpine pine groves framing the pass
    const peaks = grid.findRidgePeaks({ count: 1, minFwdM: 120, maxFwdM: 260 });
    if (peaks[0]) {
        props.push({
            id: 'canyon-pass-relay',
            kind: 'landmark',
            position: peaks[0].position,
            mesh: buildRadarTowerMesh(),
            meta: { label: 'Mountain Pass Relay' },
        });
        occupied.push({ pos: peaks[0].position, radiusM: 14 });
    }
    const pines = scatterAlpinePines(grid, occupied, { maxCount: 44, seed: 777 });
    props.push(...pines);

    return {
        id: 'canyon-highway',
        props,
        grid,
        summary: `Canyon Highway: ${highway ? Math.round(highway.totalLengthM) + 'm' : '0m'} A* switchback highway with guardrails & viaduct, mountain stream, 3-vehicle convoy & ${pines.length} pines.`,
    };
}

/**
 * SCENARIO 4: Glacial Alpine Lake Sanctuary — Crystal-clear mountain tarn flooding the natural valley
 * basin (revealing real submerged Gaussian-splat boulders & shoreline foam!), lakeside chalet lodges,
 * ridge watchtower, cobble promenade & pine forest.
 */
export async function buildAlpineLakeScenario(survey: TerrainSurvey, anchor: Vec3, ahead: Vec3): Promise<ScenarioResult> {
    const grid = await surveyLocalPatch(survey, anchor, ahead, {
        forwardCenterM: 115,
        rightCenterM: 0,
        halfWidthM: 135,
        halfLengthM: 115,
        cols: 33,
        rows: 33,
    });

    const props: PropInstance[] = [];
    const occupied: Array<{ pos: Vec3; radiusM: number }> = [];

    // Flood the lowest visible valley basin with a sweeping crystal-clear alpine tarn!
    const valid = grid.samples.filter((s) => s.valid && s.fwdM >= 35 && s.fwdM <= 185);
    valid.sort((a, b) => a.altitude - b.altitude);
    const basin = valid[Math.floor(valid.length * 0.04)] ?? nearestCell(grid, 95, 0);
    const waterLevelOffset = 5.2;
    const lakeAlt = basin.altitude + waterLevelOffset;

    const lake = buildAlpineLake(basin.position, {
        id: 'glacial-tarn',
        radiusM: 115,
        waterLevelOffsetM: waterLevelOffset,
        clarity: 1.75,
        deepColorHex: 0x064159,
        rings: 16,
        segments: 48,
    });
    props.push(lake);

    // Mark submerged cells so buildings & trees spawn strictly on dry shoreline above the lake!
    for (const s of grid.samples) {
        if (s.valid && s.altitude < lakeAlt + 0.8) {
            occupied.push({ pos: s.position, radiusM: 7.5 });
        }
    }

    // Place 4 lakeside chalets right along the scenic shoreline overlooking the water
    const shoreCandidates = grid.samples
        .filter((s) => s.valid && s.altitude >= lakeAlt + 1.2 && s.altitude <= lakeAlt + 14 && s.slopeDeg < 22 && s.fwdM >= 25 && s.fwdM <= 185)
        .sort((a, b) => a.altitude - b.altitude);

    let lodges = 0;
    for (const site of shoreCandidates) {
        if (lodges >= 4) break;
        const tooClose = occupied.some((o) => Math.hypot(site.position[0] - o.pos[0], site.position[1] - o.pos[1], site.position[2] - o.pos[2]) < o.radiusM + 6);
        if (tooClose) continue;
        lodges++;
        props.push({
            id: `lakeside-lodge-${lodges}`,
            kind: 'building',
            position: site.position,
            yaw: yawToward(site.position, basin.position),
            mesh: buildAlpineChaletMesh({ seed: 900 + lodges * 61, roofHex: 0x323d48, wallHex: 0xbbaea0 }),
            meta: { label: `Lakeside Lodge #${lodges}` },
        });
        occupied.push({ pos: site.position, radiusM: 14 });
    }

    if (shoreCandidates[0]) {
        // Place a rustic timber dock extending right out from the shoreline into the turquoise tarn
        const dockSite = shoreCandidates[0];
        const dockUp = unit(dockSite.position);
        const dockR = Math.hypot(...dockSite.position) - dockSite.altitude + lakeAlt + 0.35;
        props.push({
            id: 'lake-timber-dock',
            kind: 'infrastructure',
            position: [dockUp[0] * dockR, dockUp[1] * dockR, dockUp[2] * dockR],
            yaw: yawToward(dockSite.position, basin.position),
            mesh: buildTimberDockMesh(18, 3.2),
            meta: { label: 'Lakeside Timber Dock' },
        });
    }

    const peaks = grid.findRidgePeaks({ count: 1, minFwdM: 60, maxFwdM: 200 });
    if (peaks[0]) {
        props.push({
            id: 'lake-watchtower',
            kind: 'landmark',
            position: peaks[0].position,
            yaw: yawToward(peaks[0].position, basin.position),
            mesh: buildWatchtowerMesh(),
            meta: { label: 'Tarn Overlook Tower' },
        });
        occupied.push({ pos: peaks[0].position, radiusM: 14 });
    }

    const pines = scatterAlpinePines(grid, occupied, { maxCount: 44, seed: 404 });
    props.push(...pines);
    props.push(makeVtolPatrol('lake-shuttle', grid, 110, 0, 65, 80, 32, 0.18, 1.1));

    return {
        id: 'alpine-lake',
        props,
        grid,
        summary: `Glacial Tarn Sanctuary: crystal-clear alpine lake over submerged splat boulders, ${lodges} lakeside lodges, overlook watchtower, ${pines.length} pines & shuttle.`,
    };
}

export async function runScenario(id: ScenarioId, survey: TerrainSurvey, anchor: Vec3, ahead: Vec3): Promise<ScenarioResult> {
    switch (id) {
        case 'alpine-village': return buildAlpineVillageScenario(survey, anchor, ahead);
        case 'frontier-outpost': return buildFrontierOutpostScenario(survey, anchor, ahead);
        case 'canyon-highway': return buildCanyonHighwayScenario(survey, anchor, ahead);
        case 'alpine-lake': return buildAlpineLakeScenario(survey, anchor, ahead);
        case 'pristine':
        default:
            return { id: 'pristine', props: [], grid: null, summary: 'Pristine mote.gs procedural planet (no spawned structures).' };
    }
}
