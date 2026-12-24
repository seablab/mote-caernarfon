/**
 * WHY: the page. It opens the card, builds the scene, and runs the loop, behind a start-up screen until the first
 * ground is in (loading.ts). `window.mote` holds the levers: every constant that shapes the look can be changed there
 * while the picture runs.
 *
 * Address options:
 *  - ?world=caernarfon (default: real-terrain Caernarfon & Segontium 4-Era Temporal Twin)
 *  - ?world=procedural (stock mote.gs procedural Earth + 4 procedural scenarios)
 *  - ?era=roman_200ad | medieval_1315ad | victorian_1890 | modern_2026
 *  - ?bookmark=walk_castle | walk_segontium | walk_seiont | castle | segontium | snowdonia
 *  - ?scene=marbles, ?splats=20, ?height=720, ?room=2, ?atomics=32, ?fresh=1
 */
import { Camera, type Vec3 } from './camera.ts';
import { bngToPlanetWorld, planetWorldToBng } from './gis/bng.ts';
import { loadCaernarfonGis, type GisGpuResources } from './gis/terrainData.ts';
import { NoGpu, openGpu, type Gpu } from './gpu/device.ts';
import { Renderer } from './gpu/frame.ts';
import { Governor } from './gpu/governor.ts';
import { loadPbrResources } from './gpu/pbrAssets.ts';
import { Loading } from './loading.ts';
import { Panel, showTrouble, type Control, type Slide } from './panel.ts';
import { buildMarbles, marbleField, type Marbles } from './scene/marbles.ts';
import { Steady } from './steady.ts';
import { TemporalTwinUi } from './temporalUi.ts';
import { clearPersistedSession, installTornusBridge, isTypingInUi, loadPersistedSession } from './tornusBridge.ts';
import {
    CAERNARFON_BOOKMARKS,
    DEFAULT_LAYER_VISIBILITY,
    ERA_CONFIG,
    getCaernarfonLabels,
    type CameraBookmark,
    type GisLayerVisibility,
    type HistoricalEra,
} from './world/caernarfon.ts';
import { Day, sunHeight } from './world/day.ts';
import { loadCaernarfonAaaSuite, populateCaernarfonInstances, type CaernarfonAaaSuite } from './world/foliageScatter.ts';
import { MOST_FAMILIES, RADIUS, ROOM_SHARE, buildGround, largestRoom, roomOf, type Ground } from './world/ground.ts';
import { runScenario, type ScenarioId } from './world/scenarios.ts';
import { buildOutpostDemo, buildSpawns, type SpawnContext } from './world/spawns.ts';
import { surveyLocalPatch, type TopologyGrid } from './world/topology.ts';
import { Walker } from './world/walker.ts';

// The engine's code has been read and runs: from here on it says itself what went wrong (index.html).
document.documentElement.dataset.running = 'true';

const options = new URLSearchParams(location.search);
const number = (name: string, fallback: number): number => {
    const value = Number(options.get(name) ?? fallback);
    return Number.isFinite(value) && value > 0 ? value : fallback;
};
const millions = (n: number): string => `${(n / 1e6).toFixed(2)} M`;
const count = (n: number): string => n.toLocaleString('en-GB');

/** What a scene adds to the page. */
interface Stage {
    readonly controls: readonly Control[];
    readonly slides?: readonly Slide[];
    readonly levers: Readonly<Record<string, unknown>>;
    home(): void;
    /** How much of the first ground is in, 0 to 1, a few frames late. 1: the start-up screen may go. */
    settled(): number;
    /** Before each frame. */
    step(seconds: number, gap: number): void;
    rows(panel: Panel): void;
}

async function marbles(gpu: Gpu, renderer: Renderer, camera: Camera): Promise<Stage> {
    let scene: Marbles | null = null;
    const home = (): void => {
        const away = scene!.extent;
        camera.look([away * 0.18, away * 0.34, -away * 1.06], [0, 0.6, away * 0.04]);
    };
    const build = async (wanted: number): Promise<string> => {
        const next = await buildMarbles(gpu, marbleField(wanted * 1e6));
        await renderer.setScene(next);
        scene?.destroy();
        scene = next;
        home();
        return `${(next.splatCount / 1e6).toFixed(1)} million splats in ${next.spheres.length} marbles`;
    };
    await build(number('splats', 10.5));
    return {
        controls: [], levers: { splats: build }, home, step: () => undefined, settled: () => 1,
        rows: (panel) => {
            panel.row('Splats in scene', millions(scene!.splatCount), true);
            panel.row('Splats drawn', millions(renderer.drawn.splats));
            panel.row('Pages drawn', `${count(renderer.drawn.pages)} of ${count(scene!.pageCount)}`);
        },
    };
}

const PLACE: Vec3 = [0.2, 0.6, -0.8];       // where the walk begins, as a direction from the middle
const HOURS = 15.4;                         // golden North Wales afternoon light
const STAND = 8;                            // seconds on the ground before taking off, at most
const DRAG = 0.008;                         // hours for each pixel of mouse travel, with L held

async function ground(gpu: Gpu, renderer: Renderer, camera: Camera): Promise<Stage> {
    const { look } = renderer;
    // Default to Caernarfon real-terrain Temporal Twin unless `?world=procedural`, `?scenario=...`, or `?demo=...` is asked.
    const explicitWorld = options.get('world');
    const wantsProcedural = explicitWorld === 'procedural' || options.has('scenario') || options.has('demo');
    let gis: GisGpuResources | null = null;
    if (!wantsProcedural) {
        try {
            const [loadedGis, loadedPbr] = await Promise.all([
                loadCaernarfonGis(gpu),
                loadPbrResources(gpu).catch(() => null),
            ]);
            gis = loadedGis;
            if (loadedPbr) renderer.setPbr(loadedPbr);
        } catch (err) {
            console.warn('[mote] Caernarfon GIS load failed; falling back to procedural Earth:', err);
            gis = null;
        }
    }
    const worldMode: 'caernarfon' | 'procedural' = gis?.enabled ? 'caernarfon' : 'procedural';
    let aaaSuite: CaernarfonAaaSuite | null = null;

    // The store's size is a setting: more room on the card, more ground held at full detail. A buffer may be 2 GB at most.
    const share = Math.min(number('room', ROOM_SHARE), largestRoom(gpu.device.limits));
    // The programs of the frame are asked for first: the shading takes longest to compile. Then comes the ground's store. The
    // charts themselves come last, in `setScene`: the check that the card has room for the store must not see them.
    const frame = renderer.prepare(false);
    const [scene]: [Ground, void, void] = await Promise.all([buildGround(gpu, roomOf(share), false, gis ?? undefined), renderer.prepare(true), frame]);
    renderer.setGis(gis);
    await renderer.setScene(scene);
    camera.round = true;
    renderer.round = true;
    const walker = new Walker();
    const day = new Day(PLACE, HOURS);
    look.sun = day.sun;
    const at_ = (hours: number): void => { day.set(hours); look.sun = day.sun; };
    let dragging = false;
    window.addEventListener('keydown', (event) => { if (!isTypingInUi(event) && event.code === 'KeyL') dragging = true; });
    window.addEventListener('keyup', (event) => { if (event.code === 'KeyL') dragging = false; });
    window.addEventListener('blur', () => { dragging = false; });
    camera.grab = (x) => { if (dragging) at_(day.hours + x * DRAG); return dragging; };
    renderer.onFeet = (from, heights, probes) => walker.hear(from, heights, probes);
    camera.guide = (_, wish) => walker.guide(camera, wish);
    camera.halt = () => walker.halt(camera);

    const settled = (): number => {
        const { pages, late } = renderer.drawn;
        return pages === 0 ? 0 : late <= pages * 0.002 ? 1 : Math.min(0.99, 1 - late / pages);
    };

    let landing = false;
    let stood = 0;
    let still = 0;
    let height = 0;
    const walk = (on: boolean): void => {
        landing = false;
        camera.walking = on;
        camera.speed = on ? 4 : 45;
    };

    const rawEra = options.get('era');
    let activeEra: HistoricalEra = (
        rawEra === 'roman_200ad' || rawEra === 'medieval_1315ad' || rawEra === 'victorian_1890' || rawEra === 'modern_2026'
    )
        ? rawEra
        : 'medieval_1315ad';
    const layers: GisLayerVisibility = { ...DEFAULT_LAYER_VISIBILITY };
    let activeLabels = worldMode === 'caernarfon' && gis ? getCaernarfonLabels(gis, activeEra) : [];

    const applyEraLook = (era: HistoricalEra): void => {
        const cfg = ERA_CONFIG[era];
        look.eraForest = cfg.eraForest;
        look.eraPasture = cfg.eraPasture;
        look.eraUrban = cfg.eraUrban;
        look.eraIndustrial = cfg.eraIndustrial;
        look.eraOrtho = cfg.eraOrtho;
    };

    let initialHold = worldMode === 'caernarfon';
    let holdHomeEye: Vec3 | null = null;
    let holdHomeTarget: Vec3 | null = null;

    const goToBookmark = (id: CameraBookmark['id'] | 'seiont'): string => {
        if (!gis) return 'procedural mode';
        const resolvedId: CameraBookmark['id'] = id === 'seiont' ? 'walk_seiont' : id;
        const bm = CAERNARFON_BOOKMARKS.find((b) => b.id === resolvedId) ?? CAERNARFON_BOOKMARKS[0]!;
        walk(false);
        camera.speed = bm.walking ? 10 : 45;
        walker.forget();
        const eyeAlt = bm.walking
            ? Math.max(0.6, gis.sampleElevation(bm.eyeBng[0], bm.eyeBng[1])) + bm.eyeBng[2]
            : bm.eyeBng[2];
        const lookAlt = bm.walking
            ? Math.max(0.6, gis.sampleElevation(bm.lookBng[0], bm.lookBng[1])) + bm.lookBng[2]
            : bm.lookBng[2];
        const eyePos = bngToPlanetWorld(bm.eyeBng[0], bm.eyeBng[1], eyeAlt);
        const lookPos = bngToPlanetWorld(bm.lookBng[0], bm.lookBng[1], lookAlt);
        holdHomeEye = eyePos;
        holdHomeTarget = lookPos;
        camera.look(eyePos, lookPos);
        return `Moved to ${bm.label}`;
    };

    const length = Math.hypot(...PLACE);
    const at = (away: number): Vec3 => [PLACE[0] / length * away, PLACE[1] / length * away, PLACE[2] / length * away];
    const home = (): void => {
        clearPersistedSession();
        if (worldMode === 'caernarfon' && gis) {
            const rawBm = options.get('bookmark');
            const bmParam = (rawBm === 'seiont' ? 'walk_seiont' : rawBm) as CameraBookmark['id'] | null;
            const defaultBm: CameraBookmark['id'] = bmParam && CAERNARFON_BOOKMARKS.some((b) => b.id === bmParam)
                ? bmParam
                : (activeEra === 'roman_200ad' ? 'walk_segontium' : 'walk_castle');
            goToBookmark(defaultBm);
            at_(ERA_CONFIG[activeEra].defaultHours);
            return;
        }
        const eye = at(RADIUS + 15000);
        camera.look(eye, [eye[0] + 30, eye[1] + 8, eye[2] + 20]);
        walk(true);
        landing = true;
        stood = still = height = 0;
        walker.forget();
    };
    const orbit = (): void => {
        walk(false);
        walker.forget();
        camera.look(at(RADIUS * 2.9), [0, 0, 0]);
    };

    const saved = (options.has('fresh') || options.has('bookmark') || options.has('era'))
        ? null
        : loadPersistedSession(worldMode);
    if (saved) {
        if (saved.era && worldMode === 'caernarfon') activeEra = saved.era;
        camera.eye = [...saved.eye];
        camera.heading = [...saved.heading];
        camera.pitch = saved.pitch;
        camera.speed = saved.speed;
        camera.walking = saved.walking;
        const r = Math.hypot(...camera.eye) || 1;
        camera.up = [camera.eye[0] / r, camera.eye[1] / r, camera.eye[2] / r];
        at_(saved.hours);
        look.haze = saved.haze;
        look.bounce = saved.bounce;
        look.exposure = saved.exposure;
        landing = false;
    } else {
        home();
    }
    if (worldMode === 'caernarfon') {
        applyEraLook(activeEra);
    }

    let lastGroundAnchor: Vec3 = [...camera.eye];
    const getGroundAnchor = (): Vec3 => {
        if (worldMode === 'caernarfon' && gis) {
            const bng = planetWorldToBng(camera.eye);
            const elev = gis.sampleElevation(bng.easting, bng.northing);
            lastGroundAnchor = bngToPlanetWorld(bng.easting, bng.northing, elev);
            return lastGroundAnchor;
        }
        const r = Math.hypot(...camera.eye) || 1;
        const up: Vec3 = [camera.eye[0] / r, camera.eye[1] / r, camera.eye[2] / r];
        if (Number.isFinite(walker.clearance)) {
            lastGroundAnchor = [
                camera.eye[0] - up[0] * walker.clearance,
                camera.eye[1] - up[1] * walker.clearance,
                camera.eye[2] - up[2] * walker.clearance,
            ];
        }
        return lastGroundAnchor;
    };

    let activeBuildSpawns = buildSpawns;
    let spawnsSeeded = false;
    const rawScenario = options.get('scenario') ?? 'pristine';
    let activeScenario: ScenarioId = (['pristine', 'alpine-village', 'frontier-outpost', 'canyon-highway', 'alpine-lake'].includes(rawScenario)
        ? rawScenario
        : 'pristine') as ScenarioId;
    let latestTopology: TopologyGrid | null = null;
    let spawnToken = 0;

    const makeSpawnContext = (): SpawnContext => {
        const anchor = getGroundAnchor();
        const r = Math.hypot(...anchor) || 1;
        const view = camera.view();
        return {
            worldMode,
            gis,
            activeEra,
            layers: { ...layers },
            groundAnchor: anchor,
            eye: [...camera.eye],
            ahead: [...view.ahead],
            up: [anchor[0] / r, anchor[1] / r, anchor[2] / r],
            survey: renderer.survey,
            activeScenario,
            setTopologyGrid: (grid) => { latestTopology = grid; },
            addAsyncProp: (prop) => renderer.props.addProp(prop),
            aaaInstancedReady: Boolean(aaaSuite),
        };
    };

    const syncAaaInstances = (): void => {
        if (worldMode === 'caernarfon' && gis && aaaSuite) {
            populateCaernarfonInstances(renderer.instanced, aaaSuite, gis, activeEra, layers);
        }
    };

    const applySpawns = (): void => {
        const token = ++spawnToken;
        if (worldMode === 'caernarfon' && gis) {
            activeLabels = getCaernarfonLabels(gis, activeEra);
            syncAaaInstances();
        }
        void Promise.resolve(activeBuildSpawns(makeSpawnContext())).then((list) => {
            if (token !== spawnToken) return;
            renderer.props.setProps(list);
            if (!latestTopology && worldMode === 'procedural') {
                void surveyLocalPatch(renderer.survey, getGroundAnchor(), camera.view().ahead)
                    .then((g) => { if (!latestTopology) latestTopology = g; })
                    .catch(() => undefined);
            }
        }).catch((err: unknown) => {
            showTrouble(`Spawn build failed: ${err instanceof Error ? err.message : String(err)}`);
        });
    };

    let temporalUi: TemporalTwinUi | null = null;

    const setEra = (era: HistoricalEra): string => {
        activeEra = era;
        if (worldMode === 'caernarfon') {
            applyEraLook(era);
            applySpawns();
            spawnsSeeded = true;
            temporalUi?.syncState();
        }
        return ERA_CONFIG[era].label;
    };

    const toggleLayer = (key: keyof GisLayerVisibility): boolean => {
        layers[key] = !layers[key];
        if (worldMode === 'caernarfon') {
            applySpawns();
            temporalUi?.syncState();
        }
        return layers[key];
    };

    if (worldMode === 'caernarfon' && gis) {
        temporalUi = new TemporalTwinUi({
            getEra: () => activeEra,
            setEra,
            getLayers: () => layers,
            toggleLayer,
            goToBookmark,
            getLabels: () => activeLabels,
        });
        // Seed Caernarfon props immediately (exact 1m LiDAR + DEM coordinates are already loaded!)
        applySpawns();
        spawnsSeeded = true;
        // Stream real Poly Haven glTF 2.0 hero ships/props + build GPU-instanced alpha-card oak trees & 3D grass scatter!
        void loadCaernarfonAaaSuite(gpu, renderer.getPbr()).then((suite) => {
            aaaSuite = suite;
            applySpawns();
        }).catch((err: unknown) => {
            console.warn('[mote] AAA glTF/foliage suite load skipped:', err);
        });
    }

    let groundSavedEye: Vec3 | null = null;
    let groundSavedTarget: Vec3 | null = null;
    let inOverlook = false;
    const toggleOverlook = (): void => {
        if (worldMode === 'caernarfon') {
            goToBookmark('snowdonia');
            return;
        }
        const v = camera.view();
        if (inOverlook && groundSavedEye && groundSavedTarget) {
            camera.look(groundSavedEye, groundSavedTarget);
            inOverlook = false;
            return;
        }
        const r = Math.hypot(...v.eye) || 1;
        const up: Vec3 = [v.eye[0] / r, v.eye[1] / r, v.eye[2] / r];
        const d = v.ahead[0] * up[0] + v.ahead[1] * up[1] + v.ahead[2] * up[2];
        const fx = v.ahead[0] - up[0] * d, fy = v.ahead[1] - up[1] * d, fz = v.ahead[2] - up[2] * d;
        const fl = Math.hypot(fx, fy, fz) || 1;
        const fwd: Vec3 = [fx / fl, fy / fl, fz / fl];
        groundSavedEye = [...v.eye];
        groundSavedTarget = [v.eye[0] + v.ahead[0] * 100, v.eye[1] + v.ahead[1] * 100, v.eye[2] + v.ahead[2] * 100];
        walk(false);
        camera.look(
            [v.eye[0] - fwd[0] * 26 + up[0] * 50, v.eye[1] - fwd[1] * 26 + up[1] * 50, v.eye[2] - fwd[2] * 26 + up[2] * 50],
            [v.eye[0] + fwd[0] * 115 + up[0] * 2, v.eye[1] + fwd[1] * 115 + up[1] * 2, v.eye[2] + fwd[2] * 115 + up[2] * 2],
        );
        inOverlook = true;
    };

    const setScenario = async (id: ScenarioId): Promise<string> => {
        activeScenario = id;
        const token = ++spawnToken;
        const res = await runScenario(id, renderer.survey, getGroundAnchor(), camera.view().ahead);
        if (token !== spawnToken) return 'superseded';
        if (res.grid) latestTopology = res.grid;
        renderer.props.setProps(res.props);
        spawnsSeeded = true;
        return res.summary;
    };

    installTornusBridge({
        worldMode,
        gis,
        camera,
        renderer,
        walker,
        ground: scene,
        getHours: () => day.hours,
        getGroundAnchor,
        getActiveEra: () => activeEra,
        getLayers: () => ({ ...layers }),
        getActiveScenario: () => activeScenario,
        getTopologyGrid: () => latestTopology,
        errors: gpu.errors,
    });

    if (import.meta.hot) {
        import.meta.hot.accept('./world/spawns.ts', (mod) => {
            if (mod && typeof mod.buildSpawns === 'function') {
                activeBuildSpawns = mod.buildSpawns;
                applySpawns();
                spawnsSeeded = true;
            }
        });
    }

    const governor = new Governor(MOST_FAMILIES);
    let governed = true;
    renderer.timer.onWhole = (ms) => {
        // Each pass is timed only while the readouts are shown. What was measured last says nothing of the ground made since.
        const making = renderer.watch ? renderer.timer.mean.get('build') : undefined;
        if (governed) governor.hear(ms, MOST_FAMILIES, scene.stats.waiting > 0, renderer.drawn.late / Math.max(1, renderer.drawn.pages), making);
        renderer.share = governed ? governor.families / MOST_FAMILIES : 1;
        whole = Math.max(whole, ms);
    };
    let whole = 0;
    let lastMade = 0;
    let lastAt = performance.now();
    let worst = 0;

    const sceneControls: Control[] = worldMode === 'caernarfon'
        ? [
            { label: '200 AD · Roman Segontium', key: '1', state: () => activeEra === 'roman_200ad', act: () => { setEra('roman_200ad'); } },
            { label: '1315 AD · Edwardian Caernarfon', key: '2', state: () => activeEra === 'medieval_1315ad', act: () => { setEra('medieval_1315ad'); } },
            { label: '1890 · Victorian Slate Port', key: '3', state: () => activeEra === 'victorian_1890', act: () => { setEra('victorian_1890'); } },
            { label: '2026 · Modern (Satellite + OSM)', key: '4', state: () => activeEra === 'modern_2026', act: () => { setEra('modern_2026'); } },
            { label: 'Snowdonia Overlook', key: 'E', act: () => { goToBookmark('snowdonia'); } },
        ]
        : [
            { label: 'Alpine Village', key: '1', state: () => activeScenario === 'alpine-village', act: () => { void setScenario('alpine-village'); } },
            { label: 'Frontier Outpost', key: '2', state: () => activeScenario === 'frontier-outpost', act: () => { void setScenario('frontier-outpost'); } },
            { label: 'Canyon Highway', key: '3', state: () => activeScenario === 'canyon-highway', act: () => { void setScenario('canyon-highway'); } },
            { label: 'Alpine Lake', key: '4', state: () => activeScenario === 'alpine-lake', act: () => { void setScenario('alpine-lake'); } },
            { label: 'Clear Scenario', key: '0', state: () => activeScenario === 'pristine', act: () => { void setScenario('pristine'); } },
            { label: 'Aerial Overlook', key: 'E', state: () => inOverlook, act: toggleOverlook },
        ];

    return {
        slides: [{ label: 'Time of day', least: 0, most: 24, step: 0.02, value: () => day.hours, said: () => day.clock, set: at_ }],
        controls: [
            ...sceneControls,
            { label: 'Let the day run', key: 'T', state: () => day.running, act: () => { day.running = !day.running; } },
            { label: 'Shadows', key: 'X', state: () => look.shadows, act: () => { look.shadows = !look.shadows; } },
            { label: 'Magenta sky', key: 'M', state: () => look.magenta, act: () => { look.magenta = !look.magenta; } },
            { label: 'Slide detail', key: 'N', state: () => look.slide, act: () => { look.slide = !look.slide; } },
            { label: 'Pop meter', key: 'K', state: () => look.pops, act: () => { look.pops = !look.pops; } },
            { label: 'Close gaps', key: 'G', state: () => look.closing, act: () => { look.closing = !look.closing; } },
            { label: 'Blend splats', key: 'J', state: () => look.filter, act: () => { look.filter = !look.filter; } },
            { label: 'Walk', key: 'F', state: () => camera.walking, act: () => walk(!camera.walking) },
            { label: 'Go to orbit', key: 'O', act: orbit },
        ],
        levers: {
            worldMode,
            gis,
            era: (next?: HistoricalEra) => (next ? setEra(next) : activeEra),
            bookmark: (id?: CameraBookmark['id'] | 'seiont') => (id ? goToBookmark(id) : CAERNARFON_BOOKMARKS.map((b) => b.id)),
            flyBng: (eye: readonly [number, number, number], lookAt: readonly [number, number, number], walking = false) => {
                initialHold = false;
                camera.walking = walking;
                const eAlt = walking && gis ? gis.sampleElevation(eye[0], eye[1]) + eye[2] : eye[2];
                const lAlt = walking && gis ? gis.sampleElevation(lookAt[0], lookAt[1]) + lookAt[2] : lookAt[2];
                camera.look(bngToPlanetWorld(eye[0], eye[1], eAlt), bngToPlanetWorld(lookAt[0], lookAt[1], lAlt));
                walker.forget();
            },
            orbit,
            layers: (patch?: Partial<GisLayerVisibility>) => {
                if (patch) {
                    Object.assign(layers, patch);
                    applySpawns();
                    temporalUi?.syncState();
                }
                return { ...layers };
            },
            bng: () => planetWorldToBng(camera.eye),
            time: (hours?: number) => { if (hours !== undefined) at_(hours); return day.hours; },
            ground: scene, walker, governor,
            props: renderer.props,
            survey: renderer.survey,
            groundAnchor: getGroundAnchor,
            scenario: (id?: ScenarioId) => (id ? setScenario(id) : activeScenario),
            surveyHere: async () => {
                latestTopology = await surveyLocalPatch(renderer.survey, getGroundAnchor(), camera.view().ahead);
                return latestTopology.summarizeForTornus();
            },
            spawnDemo: () => {
                const list = buildOutpostDemo(getGroundAnchor(), camera.view().ahead);
                renderer.props.setProps(list);
                spawnsSeeded = true;
                return `${list.length} demo props spawned ahead of camera`;
            },
            clearSpawns: () => {
                activeScenario = 'pristine';
                renderer.props.clear();
                return 'cleared all spawned props';
            },
            govern: (on?: boolean) => { governed = on ?? governed; return governed; },
            making: (ms?: number) => { if (ms !== undefined && ms >= 0) governor.seenMs = ms; return governor.seenMs; },
            room: (times?: number) => {
                if (times !== undefined && times > 0 && times !== share) {
                    const address = new URL(location.href);
                    address.searchParams.set('room', String(Math.min(times, largestRoom(gpu.device.limits))));
                    location.href = address.href;
                }
                return share;
            },
        },
        home,
        settled,
        step: (seconds, gap) => {
            governor.tick(gap * 1000);
            if (initialHold) {
                // Hold exact Caernarfon starting bookmark until coarse root bricks refine past level 6 so walker never ejects eye on frame 1.
                if (holdHomeEye && holdHomeTarget) camera.look(holdHomeEye, holdHomeTarget);
                walker.forget();
                if (settled() >= 1) initialHold = false;
            } else {
                walker.step(camera, renderer, seconds);
            }
            if (landing && walker.clearance < 3) {
                const r = Math.hypot(...camera.eye);
                still = Math.abs(r - height) < 0.01 ? still + seconds : 0;
                height = r;
                stood += seconds;
                if (stood > STAND || (still > 1 && settled() === 1)) walk(false);
            }
            if (!spawnsSeeded && !landing && Number.isFinite(walker.clearance)) {
                applySpawns();
                spawnsSeeded = true;
            }
            if (day.running) { day.step(seconds); look.sun = day.sun; }
            temporalUi?.update(camera.view(), getGroundAnchor());
            worst = Math.max(worst, renderer.drawn.worst);
        },
        rows: (panel) => {
            const now = performance.now();
            const { drawn, meter, popped } = renderer;
            const { stats } = scene;
            const rate = (stats.made - lastMade) / Math.max(1, now - lastAt) * 1000;
            lastMade = stats.made;
            lastAt = now;
            if (worldMode === 'caernarfon') {
                const b = planetWorldToBng(camera.eye);
                panel.row('BNG (EPSG:27700)', b.gridRef, true);
                panel.row('Active era', activeEra === 'roman_200ad' ? '200 AD Roman'
                    : activeEra === 'medieval_1315ad' ? '1315 AD Medieval'
                        : activeEra === 'victorian_1890' ? '1890 Victorian'
                            : '2026 Modern');
            }
            panel.row('Splats drawn', millions(drawn.splats), worldMode !== 'caernarfon');
            panel.row('Bricks drawn', count(drawn.pages));
            panel.row('Store in use', `${(100 * stats.full).toFixed(0)} % of ${(scene.bytes / 2 ** 30).toFixed(1)} GB`);
            panel.row('Families made a second', count(Math.round(rate)));
            panel.row('Families waiting', count(stats.waiting));
            panel.row('Too coarse on screen', drawn.late === 0 ? 'none' : `${count(drawn.late)}, worst ${worst.toFixed(1)} x`);
            worst = 0;
            panel.row('Cells at most', `${(look.detail * stats.strain).toFixed(1)} px`);
            panel.row('Longest on the card', `${whole.toFixed(1)} ms`);
            whole = 0;
            panel.row('Gaps closed, left', `${count(meter.gaps - meter.open)}, ${count(meter.open)}`);
            panel.row('Pops, limit 3', look.pops ? `${popped.patch} of 255, single pixels ${popped.p999}` : 'off');
            panel.refresh();
            panel.row('Sun above the horizon', `${sunHeight(look.sun, camera.eye).toFixed(1)}\u00b0`);
            panel.row('Above the ground', Number.isFinite(walker.clearance) ? `${walker.clearance < 10 ? walker.clearance.toFixed(1) : count(Math.round(walker.clearance))} m` : '');
        },
    };
}

/** Longest the start-up screen waits for the first ground, ms. A slow card gets the world as it comes. */
const LONGEST_START = 30000;

async function start(loading: Loading): Promise<void> {
    const canvas = document.getElementById('view') as HTMLCanvasElement;
    const context = canvas.getContext('webgpu');
    const gpu = await openGpu(showTrouble);
    if (!context) throw new NoGpu('The browser would not draw WebGPU on this page.');
    loading.detail('card', gpu.card);
    loading.begin('shaders');
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device: gpu.device, format, alphaMode: 'opaque' });

    const renderer = new Renderer(gpu, format);
    const { look } = renderer;
    const camera = new Camera();
    camera.attach(canvas);
    const stage = await (options.get('scene') === 'marbles' ? marbles : ground)(gpu, renderer, camera);
    loading.begin('ground');

    let lines = options.has('height') ? Math.round(number('height', 0)) : 0;
    const fit = (): void => {
        const ratio = window.devicePixelRatio || 1;
        canvas.width = Math.max(1, Math.round(canvas.clientWidth * ratio));
        canvas.height = Math.max(1, Math.round(canvas.clientHeight * ratio));
        const drawn = lines > 0 ? Math.min(lines, canvas.height) : canvas.height;
        renderer.resize(Math.max(8, Math.round(drawn * canvas.width / canvas.height)), drawn, canvas.width, canvas.height);
    };
    new ResizeObserver(fit).observe(canvas);
    fit();

    const panel = new Panel([
        ...stage.controls,
        { label: 'Draw every splat', key: 'B', state: () => look.everything, act: () => { look.everything = !look.everything; } },
        { label: 'Show pages', key: 'P', state: () => look.showPages, act: () => { look.showPages = !look.showPages; } },
        { label: 'Smooth over time', key: 'U', state: () => look.upscale, act: () => { look.upscale = !look.upscale; } },
        { label: 'Draw two thirds of the lines', key: 'I', state: () => lines > 0, act: () => { lines = lines > 0 ? 0 : Math.round(canvas.height * 2 / 3); fit(); } },
        { label: 'Back to the start', key: 'R', act: stage.home },
    ], stage.slides);
    panel.note(gpu.hint);

    const lever = <K extends 'radius' | 'spacing' | 'widest' | 'blend' | 'detail' | 'build' | 'bounce' | 'exposure'>(name: K) => (value?: number): number => {
        if (value !== undefined && value > 0) look[name] = value;
        return look[name];
    };
    window.mote = {
        radius: lever('radius'),
        spacing: lever('spacing'),
        widest: lever('widest'),
        blend: lever('blend'),
        detail: lever('detail'),
        build: lever('build'),
        bounce: lever('bounce'),
        exposure: lever('exposure'),
        ao: (value?: number) => { if (value !== undefined && value >= 0) look.ao = value; return look.ao; },
        bloom: (value?: number) => { if (value !== undefined && value >= 0) look.bloom = value; return look.bloom; },
        haze: (value?: number) => { if (value !== undefined && value >= 0) look.haze = value; return look.haze; },
        skyline: (on?: boolean) => { look.skyline = on ?? look.skyline; return look.skyline; },
        upscale: (on?: boolean) => { look.upscale = on ?? look.upscale; return look.upscale; },
        sharpen: (value?: number) => { if (value !== undefined && value >= 0 && value <= 1) renderer.upscaler.sharpness = value; return renderer.upscaler.sharpness; },
        history: (frames?: number) => { if (frames !== undefined && frames >= 1) renderer.upscaler.most = frames; return renderer.upscaler.most; },
        ages: (on?: boolean) => { renderer.upscaler.showAge = on ?? renderer.upscaler.showAge; return renderer.upscaler.showAge; },
        shownDetail: (share?: number) => { if (share !== undefined && share >= 0 && share <= 1) look.shownDetail = share; return look.shownDetail; },
        height: (value?: number) => { if (value === 0 || (value && value >= 90)) { lines = Math.round(value); fit(); } return lines || canvas.height; },
        sun: (x?: number, y?: number, z?: number) => {
            if (x !== undefined && y !== undefined && z !== undefined) look.sun = [x, y, z];
            return look.sun;
        },
        ...stage.levers,
        errors: gpu.errors,
        camera, renderer, gpu,
    };

    const steady = new Steady();
    let last = performance.now();
    let frames = 0;
    let counted = last;
    const began = last;
    let started = false;
    let settled = 0;
    let done: Promise<unknown> = Promise.resolve();     // the card's work up to the last frame, until `started`
    let lost = false;           // a card that is gone is always done at once: the page would run round and never show why
    void gpu.device.lost.then(() => { lost = true; });
    const loop = (now: number): void => {
        const gap = Math.min(0.1, Math.max(0, (now - last) / 1000));
        const seconds = steady.next(gap);
        last = now;
        camera.step(seconds);
        // Behind the start-up screen frames follow the card's pace: the governor must not take that for the screen's.
        stage.step(seconds, started ? gap : 0);
        renderer.watch = !started || panel.visible;
        renderer.frame(camera.view(), context.getCurrentTexture().createView());

        frames++;
        if (!started) {
            settled = Math.max(settled, stage.settled());
            loading.share(settled);
            loading.detail('ground', `${Math.floor(100 * settled)} %`);
            if (settled >= 1 || now - began > LONGEST_START) {
                started = true;
                void loading.finish().then(() => {
                    // Start collapsed to the sleek circular mote mark in Caernarfon mode for an unobstructed panorama (press H or click mark to open).
                    panel.show(stage.levers.worldMode !== 'caernarfon');
                    document.documentElement.dataset.ready = 'true';
                });
            }
        }
        if (now - counted >= 250) {
            const rate = (frames * 1000 / (now - counted)).toFixed(0);
            panel.rate(`${rate} fps`);
            if (panel.visible) {
                panel.row('Drawn inside', `${renderer.width} x ${renderer.height}`);
                panel.row('Shown at', `${canvas.width} x ${canvas.height}`);
                stage.rows(panel);
                const names = ['choose', 'build', 'charts', 'air', 'cut', 'hull', 'splat', 'wide', 'shade', 'filter', 'props', 'vbao', 'upscale', 'present'];
                names.forEach((name, i) => {
                    const t = renderer.timer.mean.get(name);
                    if (t !== undefined) panel.row(name[0]!.toUpperCase() + name.slice(1), `${t.toFixed(2)} ms`, i === 0);
                });
                const moving = Math.hypot(...camera.motion);
                panel.row('Speed', `${count(Number((moving > 0.05 ? moving : 0).toPrecision(2)))} m/s`, true);
                panel.row('Wheel set to', `${count(Number(camera.speed.toPrecision(2)))} m/s`);
            }
            frames = 0;
            counted = now;
        }
        // Behind the start-up screen nobody sees how the frames follow each other: the card gets the next as soon as it has
        // done the one before the last, and so never waits. At the pace of the display the first ground took half as long again.
        if (started || lost) {
            requestAnimationFrame(loop);
        } else {
            const before = done;
            done = gpu.device.queue.onSubmittedWorkDone();
            void before.then(() => { loop(performance.now()); });
        }
    };
    // At once, seen or not: a page opened in the background has its ground when somebody turns to it.
    loop(last);
}

declare global {
    interface Window { mote: Record<string, unknown> }
}

const loading = new Loading();
start(loading).catch((error: unknown) => {
    loading.fail(error);
    document.documentElement.dataset.ready = 'failed';
});
