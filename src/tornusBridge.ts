/**
 * WHY: connects mote cleanly to Tornus Mode 2 (live wrap):
 *  1) Guards mote's global WASD/hotkey listeners whenever the user types inside Tornus's Shadow-DOM HUD.
 *  2) Persists camera position, view orientation, historical era, time of day, and look levers across
 *     Vite reloads so reshaping shaders never teleports the user away.
 *  3) Exposes `window.__TORNUS_APP_STATE__()` so SubQ Savant receives live EPSG:27700 BNG coordinates,
 *     active historical era, GIS layer toggles, exact ground anchor, spawned props, and GPU stats.
 */
import type { Camera, Vec3 } from './camera.ts';
import { CAERNARFON_LANDMARKS, planetWorldToBng } from './gis/bng.ts';
import type { GisGpuResources } from './gis/terrainData.ts';
import type { Renderer } from './gpu/frame.ts';
import { planetTangentBasis } from './gpu/props.ts';
import type { GisLayerVisibility, HistoricalEra } from './world/caernarfon.ts';
import { RADIUS, type Ground } from './world/ground.ts';
import type { ScenarioId } from './world/scenarios.ts';
import type { TopologyGrid } from './world/topology.ts';
import type { Walker } from './world/walker.ts';

const STORAGE_KEY = 'mote:tornus:session:v2';

/** True when a keyboard event originated inside a text input, textarea, contenteditable, or Tornus's HUD. */
export function isTypingInUi(event: KeyboardEvent): boolean {
    const path = typeof event.composedPath === 'function' ? event.composedPath() : [event.target];
    for (const node of path) {
        if (!(node instanceof HTMLElement)) continue;
        const tag = node.tagName;
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || node.isContentEditable) return true;
        if (node.id === 'tornus-hud-host' || node.id === 'tornus-root') return true;
    }
    return false;
}

export interface PersistedSession {
    worldMode: 'caernarfon' | 'procedural';
    era?: HistoricalEra;
    eye: Vec3;
    heading: Vec3;
    pitch: number;
    speed: number;
    walking: boolean;
    hours: number;
    haze: number;
    bounce: number;
    exposure: number;
    savedAt: number;
}

export function loadPersistedSession(expectedWorld: 'caernarfon' | 'procedural'): PersistedSession | null {
    try {
        const raw = sessionStorage.getItem(STORAGE_KEY);
        if (!raw) return null;
        const parsed = JSON.parse(raw) as Partial<PersistedSession>;
        if (parsed.worldMode !== expectedWorld) return null;
        if (!Array.isArray(parsed.eye) || parsed.eye.length !== 3) return null;
        if (!Array.isArray(parsed.heading) || parsed.heading.length !== 3) return null;
        return parsed as PersistedSession;
    } catch {
        return null;
    }
}

export function savePersistedSession(state: PersistedSession): void {
    try {
        sessionStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch {
        // Ignore storage quota or private-mode failures
    }
}

export function clearPersistedSession(): void {
    try {
        sessionStorage.removeItem(STORAGE_KEY);
    } catch {
        // Ignore
    }
}

export interface TornusBridgeDeps {
    worldMode: 'caernarfon' | 'procedural';
    gis: GisGpuResources | null;
    camera: Camera;
    renderer: Renderer;
    walker: Walker | null;
    ground: Ground | null;
    getHours: () => number;
    getGroundAnchor: () => Vec3;
    getActiveEra: () => HistoricalEra;
    getLayers: () => GisLayerVisibility;
    getActiveScenario: () => ScenarioId;
    getTopologyGrid: () => TopologyGrid | null;
    errors: readonly string[];
}

const unit = (v: Vec3): Vec3 => {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
};

export function installTornusBridge(deps: TornusBridgeDeps): void {
    const persistNow = () => {
        const { camera, renderer } = deps;
        if (!Number.isFinite(camera.eye[0]) || Math.hypot(...camera.eye) < 1000) return;
        savePersistedSession({
            worldMode: deps.worldMode,
            era: deps.getActiveEra(),
            eye: [...camera.eye],
            heading: [...camera.heading],
            pitch: camera.pitch,
            speed: camera.speed,
            walking: camera.walking,
            hours: deps.getHours(),
            haze: renderer.look.haze,
            bounce: renderer.look.bounce,
            exposure: renderer.look.exposure,
            savedAt: Date.now(),
        });
    };

    window.addEventListener('beforeunload', persistNow);
    window.setInterval(persistNow, 1500);

    const w = window as unknown as Record<string, unknown>;
    w.__TORNUS_APP_STATE__ = () => {
        const { camera, renderer, walker, ground } = deps;
        const view = camera.view();
        const r = Math.hypot(...camera.eye);
        const up = unit(camera.eye);
        const [east, , north] = planetTangentBasis(camera.eye);
        const clearance = walker && Number.isFinite(walker.clearance) ? Number(walker.clearance.toFixed(2)) : null;
        const groundAnchor = deps.getGroundAnchor();
        const bngEye = planetWorldToBng(camera.eye);
        const bngGround = planetWorldToBng(groundAnchor);
        const props = renderer.props.list().map((p) => ({
            id: p.id,
            kind: p.kind ?? 'prop',
            position: p.position.map((n) => Number(n.toFixed(2))),
            scale: p.scale ?? 1,
            meta: p.meta ?? null,
        }));

        const grid = deps.getTopologyGrid();
        return {
            engine: 'mote.gs (WebGPU Real-Terrain 1.0 m Welsh Government LiDAR + 24 km Snowdonia DEM Caernarfon & Segontium Temporal Twin + Procedural PBR Masonry/Slate/Foliage Props & Beer-Lambert Estuary Water)',
            worldMode: deps.worldMode,
            activeEra: deps.getActiveEra(),
            gisLayers: deps.getLayers(),
            planetRadiusMeters: RADIUS,
            activeScenario: deps.getActiveScenario(),
            caernarfonGis: deps.gis?.enabled
                ? {
                    crs: 'EPSG:27700 (British National Grid)',
                    lidarResolutionM: deps.gis.lidarEnabled ? 1.0 : null,
                    cameraBng: {
                        gridRef: bngEye.gridRef,
                        easting: Math.round(bngEye.easting),
                        northing: Math.round(bngEye.northing),
                        eyeAltODN: Number(bngEye.altM.toFixed(1)),
                        groundElevODN: Number(deps.gis.sampleElevation(bngEye.easting, bngEye.northing).toFixed(1)),
                        lat: Number(bngEye.lat.toFixed(5)),
                        lon: Number(bngEye.lon.toFixed(5)),
                    },
                    groundAnchorBng: {
                        gridRef: bngGround.gridRef,
                        easting: Math.round(bngGround.easting),
                        northing: Math.round(bngGround.northing),
                        elevODN: Number(deps.gis.sampleElevation(bngGround.easting, bngGround.northing).toFixed(1)),
                    },
                    landmarks: CAERNARFON_LANDMARKS,
                    osmBuildingCount: deps.gis.osmBuildings.length,
                }
                : null,
            camera: {
                eye: camera.eye.map((n) => Number(n.toFixed(2))),
                ahead: view.ahead.map((n) => Number(n.toFixed(4))),
                right: view.right.map((n) => Number(n.toFixed(4))),
                up: up.map((n) => Number(n.toFixed(4))),
                tangentEast: east.map((n) => Number(n.toFixed(4))),
                tangentNorth: north.map((n) => Number(n.toFixed(4))),
                altitudeMeters: Number((r - RADIUS).toFixed(2)),
                groundClearanceMeters: clearance,
                walking: camera.walking,
                speedMps: Number(camera.speed.toFixed(2)),
            },
            groundAnchor: groundAnchor.map((n) => Number(n.toFixed(2))),
            localTopology: grid ? grid.summarizeForTornus() : null,
            lighting: {
                timeOfDayHours: Number(deps.getHours().toFixed(2)),
                sun: renderer.look.sun.map((n) => Number(n.toFixed(4))),
                haze: renderer.look.haze,
                bounce: renderer.look.bounce,
                exposure: renderer.look.exposure,
                shadows: renderer.look.shadows,
            },
            gpu: {
                drawnSize: `${renderer.width}x${renderer.height}`,
                shownSize: `${renderer.shownWidth}x${renderer.shownHeight}`,
                splatsDrawnM: Number((renderer.drawn.splats / 1e6).toFixed(2)),
                bricksDrawn: renderer.drawn.pages,
                storeUsedPct: ground ? Math.round(ground.stats.full * 100) : null,
                pbrTexturesLoaded: renderer.getPbr().loaded,
                gpuInstanceCount: renderer.instanced.totalInstanceCount(),
                gpuErrors: deps.errors.slice(-5),
            },
            spawnedProps: props.slice(0, 40),
            spawnedPropTotalCount: props.length,
            editingGuide: {
                spawn3DObjectsInstantHMR: 'Edit src/world/spawns.ts (`buildCustomGisOverlays(ctx)` or `buildSpawns(ctx)`) — hot-swaps in <15ms with ZERO reload! In Caernarfon mode, place any custom 3D structure, viewshed beam, archaeological findspot, or animated vehicle at exact British National Grid coordinates using `placePropAtBng(ctx.gis, id, easting, northing, mesh)` or `bngToPlanetWorld(easting, northing, ctx.gis.sampleElevation(easting, northing))`. You can also fetch any runtime-dropped GIS file (.geojson, .gpx, .csv) directly from `GET /api/tornus/datasets/` and `GET /api/tornus/datasets/<bankId>/<filename>`!',
                eraStructuresAndLandcover: 'Edit src/world/caernarfon.ts for the 4 eras (`roman_200ad`, `medieval_1315ad`, `victorian_1890`, `modern_2026`), or edit src/shaders/shade.wgsl / emit.wgsl / field.wgsl / vbao.wgsl for live Welsh land-cover, Sentinel-2 satellite imagery draping, VBAO & geology shading.',
                charactersCrowdsAndVoice: 'Compile rigged CC0 .glb historical characters via `POST /api/tornus/character/compile` (loads in relaxed standing bind pose via `loadGltfModel` in src/gpu/gltfLoader.ts and instances via `renderer.instanced`), coordinate multi-agent behavior via `POST /api/npc/decide-batch`, and generate Classical Latin (`la`), Welsh (`cy`), or English speech via `POST /api/npc/tts`.',
            },
        };
    };
}
