/**
 * WHY: applies Tornus's generalizable 2D Urban Spatial Conflict Resolver directly to Caernarfon's
 * fused OSM + Overture Maps building footprints (`public/gis/caernarfon/osm-buildings-poly.json`),
 * eliminating all clipping/merged building overlaps, enforcing clearance around hand-built hero
 * landmarks (Caernarfon Castle, Town Walls, St Mary's Church, Segontium Visitor Centre) and active
 * road carriageways, and tagging every perimeter wall edge as `s` (street frontage), `p` (shared
 * terraced party wall — no windows/doors!), or `o` (side/rear open elevation).
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import { pathToFileURL } from 'node:url';

const ROOT = path.resolve(import.meta.dirname, '..');
const tornusDir = process.env.TORNUS_DIR || path.resolve(ROOT, '../tornus');
const { resolveUrbanLayout } = await import(pathToFileURL(path.join(tornusDir, 'engine/urbanLayout.ts')).href);
type LayoutExclusionZone = { pts: ReadonlyArray<readonly [number, number]>; marginM?: number };
const GIS_DIR = path.join(ROOT, 'public/gis/caernarfon');
const BLD_FILE = path.join(GIS_DIR, 'osm-buildings-poly.json');
const ROAD_FILE = path.join(GIS_DIR, 'osm-roads.json');

interface RawBuilding {
    id: number;
    e: number;
    n: number;
    h: number;
    ridge?: number;
    kind: string;
    inWalls: boolean;
    pts: Array<[number, number]>;
    edges?: string;
}

interface RawRoad {
    id: number;
    name?: string;
    highway: string;
    width: number;
    bridge?: boolean;
    railway?: boolean;
    pts: Array<[number, number]>;
}

const bRaw = JSON.parse(fs.readFileSync(BLD_FILE, 'utf-8'));
const rRaw = JSON.parse(fs.readFileSync(ROAD_FILE, 'utf-8'));
const buildings: RawBuilding[] = Array.isArray(bRaw) ? bRaw : bRaw.buildings;
const roads: RawRoad[] = Array.isArray(rRaw) ? rRaw : rRaw.roads;

// Explicit hero landmark exclusion zones so extruded OSM/MVT buildings never clip into surveyed Castle, Church or Segontium Visitor Centre!
const exclusions: LayoutExclusionZone[] = [
    // Caernarfon Castle surveyed 9-tower perimeter
    {
        pts: [
            [247702, 362655], [247743, 362628], [247790, 362643], [247834, 362640],
            [247872, 362658], [247862, 362694], [247826, 362701], [247792, 362688], [247750, 362690],
        ],
        marginM: 2.0,
    },
    // St Mary's Garrison Church (built explicitly in NW corner of Town Walls)
    {
        pts: [
            [247739, 362928], [247757, 362928], [247757, 362952], [247739, 362952],
        ],
        marginM: 1.5,
    },
    // Segontium Visitor Centre (built explicitly in 2026 Modern)
    {
        pts: [
            [248565, 362371], [248583, 362371], [248583, 362385], [248565, 362385],
        ],
        marginM: 2.0,
    },
    // Pont yr Aber Swing Bridge abutment footprint
    {
        pts: [
            [247614, 362610], [247698, 362644], [247694, 362652], [247610, 362618],
        ],
        marginM: 1.5,
    },
];

// Prioritize surveyed OSM footprints (named/typed=3, generic OSM=2) over Overture Maps supplements (id >= 900M -> 1)
const report = resolveUrbanLayout(
    buildings.map((b) => {
        const isMvt = b.id >= 900_000_000;
        const priority = isMvt ? 1 : (b.kind && b.kind !== 'yes' ? 3 : 2);
        return { id: b.id, priority, pts: b.pts, payload: b };
    }),
    roads.map((r) => ({
        pts: r.pts,
        widthM: r.width,
        isStreet: !r.railway && r.highway !== 'footway' && r.highway !== 'steps' && r.highway !== 'cycleway' && r.highway !== 'track',
    })),
    exclusions,
    {
        minAreaM2: 8.0,
        maxOverlapRatio: 0.08,
        maxIntrusionM: 0.65,
        partyWallDistM: 1.25,
        streetSearchDistM: 24.0,
        roadClearanceScale: 0.45,
    },
);

const roleChar = (r: 'street' | 'party' | 'open') => (r === 'street' ? 's' : r === 'party' ? 'p' : 'o');

const cleaned: RawBuilding[] = report.buildings.map((rb: {
    centroid: [number, number];
    pts: Array<[number, number]>;
    edgeRoles: Array<'street' | 'party' | 'open'>;
    payload?: RawBuilding;
}) => {
    const orig = rb.payload!;
    return {
        id: orig.id,
        e: Number(rb.centroid[0].toFixed(1)),
        n: Number(rb.centroid[1].toFixed(1)),
        h: orig.h,
        ...(orig.ridge !== undefined ? { ridge: orig.ridge } : {}),
        kind: orig.id >= 900_000_000 ? 'residential' : orig.kind,
        inWalls: orig.inWalls,
        pts: rb.pts.map(([e, n]: [number, number]) => [Number(e.toFixed(1)), Number(n.toFixed(1))] as [number, number]),
        edges: rb.edgeRoles.map(roleChar).join(''),
    };
});

const outObj = Array.isArray(bRaw) ? cleaned : { ...bRaw, count: cleaned.length, layoutStats: report.stats, buildings: cleaned };
fs.writeFileSync(BLD_FILE, JSON.stringify(outObj), 'utf-8');
console.log('[UrbanLayout] Caernarfon spatial resolution complete:', report.stats);
console.log(`Saved ${cleaned.length} conflict-free buildings (${(fs.statSync(BLD_FILE).size / 1024).toFixed(0)} KB) -> ${BLD_FILE}`);
