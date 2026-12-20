/**
 * WHY: Tornus Layer-2A live spawn registry for high-fidelity 3D structures, settlements, roadways,
 * animated rivers/lakes, historical GIS features, and GLB assets placed onto mote's planet.
 *
 * Editing this file hot-swaps spawned objects in <15ms via Vite HMR with ZERO page reload and
 * ZERO terrain rebuild — while keeping the user's exact camera position, historical era, BNG GIS
 * raster (`ctx.gis`), and GPU topology survey engine (`ctx.survey`) ready on demand!
 */
import type { Vec3 } from '../camera.ts';
import type { GisGpuResources } from '../gis/terrainData.ts';
import type { PropInstance } from '../gpu/props.ts';
import type { TerrainSurvey } from '../gpu/survey.ts';
import { buildResearchDomeMesh } from './architecture.ts';
import {
    buildCaernarfonEraProps,
    type GisLayerVisibility,
    type HistoricalEra,
} from './caernarfon.ts';
import { MeshBuilder, hexColor, offsetAhead, offsetOnPlanet } from './meshKit.ts';
import { runScenario, type ScenarioId } from './scenarios.ts';
import type { TopologyGrid } from './topology.ts';

export { buildTerrainRoad } from './roads.ts';
export { buildAlpineLake, buildRiverFromChannel } from './water.ts';
export { surveyLocalPatch } from './topology.ts';
export {
    CAERNARFON_LANDMARKS,
    bngTangentBasis,
    bngToPlanetWorld,
    bngToWgs84,
    formatOsGridRef,
    planetWorldToBng,
    wgs84ToBng,
    wgs84ToPlanetWorld,
} from '../gis/bng.ts';
export { placePropAtBng, type GisLayerVisibility, type HistoricalEra } from './caernarfon.ts';
export * from './architecture.ts';
export * from './meshKit.ts';

export interface SpawnContext {
    /** Active world mode: real-terrain `caernarfon` Temporal Twin or stock `procedural` Earth. */
    readonly worldMode: 'caernarfon' | 'procedural';
    /** Real-world Caernarfon DEM + GIS land-cover resources (`sampleElevation(e, n)`, `osmBuildings`, etc.). */
    readonly gis: GisGpuResources | null;
    /** Active historical era in Caernarfon mode (`roman_200ad` | `medieval_1315ad` | `victorian_1890` | `modern_2026`). */
    readonly activeEra: HistoricalEra;
    /** Active GIS layer visibility toggles in Caernarfon mode. */
    readonly layers: GisLayerVisibility;
    /** Exact planetary surface point right under the camera (or starting landing spot). */
    readonly groundAnchor: Vec3;
    /** Current camera eye position in planetary metres. */
    readonly eye: Vec3;
    /** Current camera forward unit vector. */
    readonly ahead: Vec3;
    /** Local planetary up unit vector at groundAnchor. */
    readonly up: Vec3;
    /** Live GPU octree raycaster for surveying terrain heightmaps, slopes, plateaus, roads, and rivers. */
    readonly survey: TerrainSurvey;
    /** Active showcase scenario selected by URL (`?scenario=...`) or sidebar (`mote.scenario(...)`) in procedural mode. */
    readonly activeScenario: ScenarioId;
    /** Publish the latest surveyed TopologyGrid so Tornus's `window.__TORNUS_APP_STATE__()` exposes it to Savant. */
    readonly setTopologyGrid: (grid: TopologyGrid | null) => void;
    /** Register or update an async-loaded prop (e.g. from loadGLB('/api/tornus/assets/files/...') or `/api/tornus/datasets/`). */
    readonly addAsyncProp: (prop: PropInstance) => void;
    /** True when the GPU-instanced PBR glTF + alpha-card oak + 3D grass scatter suite is loaded and active. */
    readonly aaaInstancedReady?: boolean;
}

/** Quick single-outpost + hovering drone demo (`?demo=outpost` or `window.mote.spawnDemo()`). */
export function buildOutpostDemo(anchor: Vec3, ahead: Vec3 = [0.81, 0.22, 0.54]): PropInstance[] {
    const hull = { color: hexColor(0xd8dde3), roughness: 0.36, metallic: 0.25 };
    const darkMetal = { color: hexColor(0x28303b), roughness: 0.32, metallic: 0.85 };
    const cyanBeacon = { color: hexColor(0x88f4ff), roughness: 0.15, metallic: 0.0, emissive: [1.2, 5.5, 7.5] as const };

    const drone = new MeshBuilder();
    drone.addTorus([0, 0, 0], 1.35, 0.24, darkMetal, 24, 10);
    drone.addSphere([0, 0.1, 0], 0.72, hull, 18, 12);
    drone.addSphere([0, -0.35, 0], 0.42, cyanBeacon, 14, 10);
    for (let i = 0; i < 4; i++) {
        const a = (i / 4) * Math.PI * 2;
        drone.addCylinder([Math.cos(a) * 1.45, 0.05, Math.sin(a) * 1.45], 0.35, 0.28, 0.25, 10, darkMetal);
    }

    const outpostPos = offsetAhead(anchor, ahead, 55, 10, 3.0);
    const droneHome = offsetAhead(anchor, ahead, 34, -8, 12.0);
    return [
        {
            id: 'demo-research-outpost',
            kind: 'structure',
            position: outpostPos,
            yaw: 0.45,
            mesh: buildResearchDomeMesh(),
            meta: { label: 'Planetary Research Outpost' },
        },
        {
            id: 'demo-recon-drone',
            kind: 'vehicle',
            position: [...droneHome],
            mesh: drone.build(),
            update(prop, time) {
                prop.position = offsetOnPlanet(droneHome, Math.cos(time * 0.45) * 12, Math.sin(time * 1.8) * 1.2, Math.sin(time * 0.45) * 12);
                prop.yaw = -time * 0.45;
            },
            meta: { label: 'Recon Drone' },
        },
    ];
}

/**
 * Custom live Tornus / GIS overlay props appended on top of the active Caernarfon historical era.
 * Tornus edits this helper to add newly excavated Roman/Medieval features, sightlines/viewsheds,
 * or live-streamed GeoJSON/GPX datasets from `/api/tornus/datasets/` with <15ms zero-reload HMR!
 */
async function buildCustomGisOverlays(_ctx: SpawnContext): Promise<PropInstance[]> {
    return [];
}

/**
 * Active spawned world objects.
 * In `caernarfon` mode (default), builds the active historical era (`200 AD` / `1315 AD` / `1890-2026`)
 * plus any live Tornus GIS overlays from `buildCustomGisOverlays(ctx)`.
 */
export async function buildSpawns(ctx: SpawnContext): Promise<PropInstance[]> {
    const params = new URLSearchParams(location.search);
    if (params.get('demo') === 'outpost') {
        return buildOutpostDemo(ctx.groundAnchor, ctx.ahead);
    }
    if (ctx.worldMode === 'caernarfon' && ctx.gis?.enabled) {
        const eraProps = buildCaernarfonEraProps(ctx.gis, ctx.activeEra, ctx.layers, Boolean(ctx.aaaInstancedReady));
        const customProps = await buildCustomGisOverlays(ctx);
        return [...eraProps, ...customProps];
    }
    if (ctx.activeScenario !== 'pristine') {
        const res = await runScenario(ctx.activeScenario, ctx.survey, ctx.groundAnchor, ctx.ahead);
        ctx.setTopologyGrid(res.grid);
        return res.props;
    }
    return [];
}
