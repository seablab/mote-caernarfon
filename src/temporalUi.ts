/**
 * WHY: clean top-center dark-glass exploration HUD for the Caernarfon & Segontium 3-Era
 * Temporal Twin — zero overlap with mote's left sidebar or Tornus's bottom dock.
 * Provides:
 *  - 3-Era switcher (200 AD Roman · 1315 AD Medieval · 1890–2026 Slate & Modern)
 *  - Live EPSG:27700 British National Grid readout (`SH 4802 6264 · 44.2 m ODN`)
 *  - Free-roam camera bookmarks (Segontium, Castle, Seiont Crossing, Snowdonia Overlook)
 *  - GIS Layer toggles (Forest, Structures, Roads, Water, Labels)
 *  - Collapsible Demo Prompts Drawer (6 curated Tornus + SPxF live archaeology & GIS prompts)
 *  - Crisp 3D-projected archaeological provenance labels when Labels layer is active
 */
import type { View } from './camera.ts';
import { planetWorldToBng } from './gis/bng.ts';
import {
    CAERNARFON_BOOKMARKS,
    ERA_CONFIG,
    type CameraBookmark,
    type GisLayerVisibility,
    type HistoricalEra,
    type ProvenanceLabel,
} from './world/caernarfon.ts';

export interface DemoPromptCard {
    readonly id: string;
    readonly title: string;
    readonly banks: string;
    readonly eraHint?: HistoricalEra;
    readonly prompt: string;
}

export const DEMO_PROMPTS: readonly DemoPromptCard[] = [
    {
        id: 'roman-mithraeum',
        title: '1. Excavated Mithraeum & Vicus Sanctuary',
        banks: 'roman_segontium_archive + gis_vectors_bng',
        eraHint: 'roman_200ad',
        prompt: 'Consult roman_segontium_archive for the 1959 Boon excavation specs of the Segontium Mithraeum on the marshy Cadnant slope (SH 4844 6260) and add its stone nave, altar niche, warm torch sconces, and timber approach causeway into the 200 AD era in src/world/spawns.ts.',
    },
    {
        id: 'medieval-stone-robbing',
        title: '2. Edwardian Stone-Robbing Supply Road',
        banks: 'medieval_caernarfon_archive + roman_segontium_archive',
        eraHint: 'medieval_1315ad',
        prompt: 'Cross-check medieval_caernarfon_archive and roman_segontium_archive on how Edward I quarried dressed sandstone from Segontium to build Caernarfon Castle: add wooden quarry cranes, dressed-stone sleds, and stacked Roman ashlar blocks beside Queen’s Gate and Segontium’s robbed west rampart in 1315 AD.',
    },
    {
        id: 'segontium-viewshed',
        title: '3. Roman Watchtower Sightlines & Viewshed',
        banks: 'gis_vectors_bng + roman_segontium_archive',
        eraHint: 'roman_200ad',
        prompt: 'Using exact EPSG:27700 coordinates from gis_vectors_bng, build glowing golden line-of-sight arcs from Segontium’s corner watchtowers (SH 4852 6241) out to the Menai Strait entrance, the Seiont bridge crossing, and the Dinorwig valley approach, checking terrain clearance via ctx.gis.sampleElevation.',
    },
    {
        id: 'drop-in-geojson',
        title: '4. Stream Dropped ArcGIS GeoJSON Live',
        banks: 'Live Dropped Bank (/api/tornus/datasets/)',
        eraHint: 'roman_200ad',
        prompt: 'Fetch the newly dropped segontium-mithraeum-and-watchtowers.geojson from /api/tornus/datasets/ at runtime in src/world/spawns.ts, reproject each RFC 7946 WGS84 [lon, lat] feature into EPSG:27700 via wgs84ToBng + bngToPlanetWorld + ctx.gis.sampleElevation, and spawn Roman stone signal watchtowers and glowing findspot beacons at each surveyed coordinate.',
    },
    {
        id: 'slate-export-schooner',
        title: '5. Dinorwig-to-Quay Slate Export Rig',
        banks: 'industrial_dinorwig_modern + gis_vectors_bng',
        eraHint: 'victorian_1890',
        prompt: 'Consult industrial_dinorwig_modern and add an illuminated Victorian harbour lighthouse beacon at the Menai entrance plus an animated loading jib crane swinging blue Welsh slate pallets onto the schooner moored at North-Bank Slate Quay (SH 4780 6261) in the 1890 Victorian era.',
    },
    {
        id: 'gpx-route-on-demand',
        title: '6. Animate Dropped GPX Slate Railway (On Demand)',
        banks: 'Live Dropped GPX (/api/tornus/datasets/)',
        eraHint: 'victorian_1890',
        prompt: 'Stream dinorwig-to-caernarfon-slate-route.gpx from /api/tornus/datasets/ in src/world/spawns.ts, parse its trackpoints into BNG coordinates on the real DEM, and animate a narrow-gauge steam quarry locomotive hauling blue slate wagons smoothly along the route into Caernarfon North-Bank Slate Quay.',
    },
];

export interface TemporalUiCallbacks {
    getEra: () => HistoricalEra;
    setEra: (era: HistoricalEra) => void;
    getLayers: () => GisLayerVisibility;
    toggleLayer: (key: keyof GisLayerVisibility) => void;
    goToBookmark: (id: CameraBookmark['id']) => void;
    getLabels: () => readonly ProvenanceLabel[];
}

export class TemporalTwinUi {
    private readonly host: HTMLDivElement;
    private readonly labelsLayer: HTMLDivElement;
    private readonly coordEl: HTMLElement;
    private readonly eraBtns = new Map<HistoricalEra, HTMLButtonElement>();
    private readonly layerBtns = new Map<keyof GisLayerVisibility, HTMLButtonElement>();
    private readonly promptsDrawer: HTMLDivElement;
    private readonly layersMenu: HTMLDivElement;
    private readonly labelNodes = new Map<string, HTMLDivElement>();
    private readonly cb: TemporalUiCallbacks;
    private lastCoordUpdate = 0;

    constructor(cb: TemporalUiCallbacks) {
        this.cb = cb;

        // Inject crisp scoped styles once
        if (!document.getElementById('temporal-twin-styles')) {
            const style = document.createElement('style');
            style.id = 'temporal-twin-styles';
            style.textContent = `
                #temporal-ui-host {
                    position: fixed;
                    top: 14px;
                    left: 50%;
                    transform: translateX(-50%);
                    z-index: 40;
                    display: flex;
                    flex-direction: column;
                    align-items: center;
                    gap: 8px;
                    font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
                    color: #e8eef5;
                    pointer-events: none;
                    max-width: calc(100vw - 140px);
                }
                .tt-bar {
                    pointer-events: auto;
                    display: flex;
                    align-items: center;
                    flex-wrap: wrap;
                    justify-content: center;
                    gap: 5px;
                    padding: 5px 9px;
                    border-radius: 14px;
                    background: rgba(12, 16, 22, 0.78);
                    border: 1px solid rgba(255, 255, 255, 0.13);
                    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.42);
                    backdrop-filter: blur(14px);
                    -webkit-backdrop-filter: blur(14px);
                }
                .tt-group {
                    display: flex;
                    align-items: center;
                    gap: 4px;
                }
                .tt-sep {
                    width: 1px;
                    height: 18px;
                    background: rgba(255, 255, 255, 0.14);
                    margin: 0 2px;
                }
                .tt-btn {
                    appearance: none;
                    border: 1px solid rgba(255, 255, 255, 0.11);
                    background: rgba(255, 255, 255, 0.05);
                    color: #cbd5e1;
                    font-size: 11px;
                    font-weight: 500;
                    padding: 4px 7px;
                    border-radius: 8px;
                    cursor: pointer;
                    white-space: nowrap;
                    transition: background 0.15s, border-color 0.15s, color 0.15s;
                }
                .tt-btn:hover {
                    background: rgba(255, 255, 255, 0.13);
                    color: #ffffff;
                }
                .tt-btn.active {
                    background: rgba(56, 189, 248, 0.22);
                    border-color: rgba(125, 211, 252, 0.65);
                    color: #f0f9ff;
                    font-weight: 600;
                }
                .tt-btn.era-roman.active {
                    background: rgba(234, 138, 60, 0.25);
                    border-color: rgba(251, 176, 98, 0.72);
                    color: #fff7ed;
                }
                .tt-btn.era-medieval.active {
                    background: rgba(96, 165, 250, 0.24);
                    border-color: rgba(147, 197, 253, 0.72);
                    color: #eff6ff;
                }
                .tt-btn.era-victorian.active {
                    background: rgba(244, 114, 182, 0.22);
                    border-color: rgba(249, 168, 212, 0.72);
                    color: #fdf2f8;
                }
                .tt-btn.era-modern.active {
                    background: rgba(52, 211, 153, 0.24);
                    border-color: rgba(110, 231, 183, 0.74);
                    color: #ecfdf5;
                }
                .tt-coord {
                    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
                    font-size: 11px;
                    color: #93c5fd;
                    background: rgba(15, 23, 42, 0.75);
                    border: 1px solid rgba(147, 197, 253, 0.25);
                    border-radius: 8px;
                    padding: 4px 8px;
                    white-space: nowrap;
                }
                .tt-popover {
                    pointer-events: auto;
                    display: none;
                    background: rgba(12, 16, 22, 0.88);
                    border: 1px solid rgba(255, 255, 255, 0.14);
                    border-radius: 12px;
                    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.55);
                    backdrop-filter: blur(16px);
                    -webkit-backdrop-filter: blur(16px);
                    padding: 10px 12px;
                }
                .tt-popover.open { display: flex; }
                .tt-layers-pop {
                    gap: 6px;
                    flex-wrap: wrap;
                    align-items: center;
                }
                .tt-prompts-pop {
                    flex-direction: column;
                    gap: 8px;
                    width: min(720px, calc(100vw - 64px));
                    max-height: 46vh;
                    overflow-y: auto;
                }
                .tt-prompts-hdr {
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    font-size: 12px;
                    font-weight: 600;
                    color: #f8fafc;
                    border-bottom: 1px solid rgba(255, 255, 255, 0.1);
                    padding-bottom: 6px;
                }
                .tt-prompts-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fill, minmax(310px, 1fr));
                    gap: 8px;
                }
                .tt-pcard {
                    display: flex;
                    flex-direction: column;
                    gap: 5px;
                    padding: 8px 10px;
                    border-radius: 9px;
                    background: rgba(255, 255, 255, 0.04);
                    border: 1px solid rgba(255, 255, 255, 0.09);
                }
                .tt-pcard-top {
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    gap: 6px;
                }
                .tt-pcard-title {
                    font-size: 11.5px;
                    font-weight: 600;
                    color: #f1f5f9;
                }
                .tt-pcard-banks {
                    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
                    font-size: 9.5px;
                    color: #7dd3fc;
                }
                .tt-pcard-text {
                    font-size: 11px;
                    line-height: 1.38;
                    color: #cbd5e1;
                }
                .tt-pcard-actions {
                    display: flex;
                    gap: 6px;
                    margin-top: 2px;
                }
                #temporal-labels-layer {
                    position: fixed;
                    inset: 0;
                    pointer-events: none;
                    z-index: 20;
                    overflow: hidden;
                }
                .tt-marker {
                    position: absolute;
                    transform: translate(-50%, -100%);
                    background: rgba(11, 15, 22, 0.76);
                    border: 1px solid rgba(255, 255, 255, 0.16);
                    border-left: 3px solid #63b3ed;
                    border-radius: 7px;
                    padding: 3px 7px;
                    backdrop-filter: blur(8px);
                    -webkit-backdrop-filter: blur(8px);
                    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.42);
                    max-width: 216px;
                    transition: opacity 0.15s;
                }
                .tt-marker-title {
                    font-family: ui-sans-serif, system-ui, sans-serif;
                    font-size: 10.5px;
                    font-weight: 600;
                    color: #f8fafc;
                    line-height: 1.2;
                }
                .tt-marker-meta {
                    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
                    font-size: 9px;
                    color: #93c5fd;
                    margin-top: 1px;
                }
                .tt-marker-sub {
                    font-family: ui-sans-serif, system-ui, sans-serif;
                    font-size: 9.5px;
                    color: #cbd5e1;
                    line-height: 1.2;
                    margin-top: 1px;
                }
            `;
            document.head.appendChild(style);
        }

        // 3D-projected Provenance Labels overlay
        this.labelsLayer = document.createElement('div');
        this.labelsLayer.id = 'temporal-labels-layer';
        document.body.appendChild(this.labelsLayer);

        // Top-center floating control bar
        this.host = document.createElement('div');
        this.host.id = 'temporal-ui-host';

        const bar = document.createElement('div');
        bar.className = 'tt-bar';
        bar.addEventListener('pointerdown', (e) => e.stopPropagation());
        bar.addEventListener('wheel', (e) => e.stopPropagation());

        // 1. 4-Era Switcher (Roman · Medieval · Victorian Slate · 2026 Modern Satellite + OSM)
        const eraGroup = document.createElement('div');
        eraGroup.className = 'tt-group';
        const eras: Array<{ id: HistoricalEra; short: string; cls: string }> = [
            { id: 'roman_200ad', short: '200 AD Roman', cls: 'era-roman' },
            { id: 'medieval_1315ad', short: '1315 AD Medieval', cls: 'era-medieval' },
            { id: 'victorian_1890', short: '1890 Victorian', cls: 'era-victorian' },
            { id: 'modern_2026', short: '2026 Modern', cls: 'era-modern' },
        ];
        for (const e of eras) {
            const btn = document.createElement('button');
            btn.className = `tt-btn ${e.cls}`;
            btn.textContent = e.short;
            btn.title = ERA_CONFIG[e.id].subtitle;
            btn.addEventListener('click', () => {
                this.cb.setEra(e.id);
                this.syncState();
            });
            this.eraBtns.set(e.id, btn);
            eraGroup.appendChild(btn);
        }
        bar.appendChild(eraGroup);

        bar.appendChild(this.sep());

        // 2. Live EPSG:27700 BNG Coordinate & Elevation Readout
        this.coordEl = document.createElement('span');
        this.coordEl.className = 'tt-coord';
        this.coordEl.title = 'Live British National Grid (EPSG:27700) Easting/Northing & Elevation ODN';
        this.coordEl.textContent = 'SH 4802 6264 · 44 m ODN';
        bar.appendChild(this.coordEl);

        bar.appendChild(this.sep());

        // 3. Camera Bookmarks (Ground-Level Eye-Height Walks + Aerial Overlooks)
        const bmGroup = document.createElement('div');
        bmGroup.className = 'tt-group';
        let addedAirSep = false;
        for (const bm of CAERNARFON_BOOKMARKS) {
            if (!bm.walking && !addedAirSep) {
                bmGroup.appendChild(this.sep());
                addedAirSep = true;
            }
            const btn = document.createElement('button');
            btn.className = 'tt-btn';
            btn.textContent = bm.shortLabel;
            btn.title = bm.walking ? `Walk at eye height: ${bm.label}` : `Fly to ${bm.label}`;
            btn.addEventListener('click', () => this.cb.goToBookmark(bm.id));
            bmGroup.appendChild(btn);
        }
        bar.appendChild(bmGroup);

        bar.appendChild(this.sep());

        // 4. GIS Layers & Demo Prompts toggles
        const utilGroup = document.createElement('div');
        utilGroup.className = 'tt-group';

        const layersBtn = document.createElement('button');
        layersBtn.className = 'tt-btn';
        layersBtn.textContent = 'GIS Layers';
        utilGroup.appendChild(layersBtn);

        const promptsBtn = document.createElement('button');
        promptsBtn.className = 'tt-btn';
        promptsBtn.textContent = 'Demo Prompts ▾';
        promptsBtn.title = 'Curated Tornus + SPxF live archaeology & GIS demo prompts';
        utilGroup.appendChild(promptsBtn);
        bar.appendChild(utilGroup);
        this.host.appendChild(bar);

        // Layers popover
        this.layersMenu = document.createElement('div');
        this.layersMenu.className = 'tt-popover tt-layers-pop';
        this.layersMenu.addEventListener('pointerdown', (e) => e.stopPropagation());
        const layerDefs: Array<{ key: keyof GisLayerVisibility; label: string }> = [
            { key: 'forest', label: 'Forest Cover' },
            { key: 'structures', label: 'Structures' },
            { key: 'roads', label: 'Roads & Rail' },
            { key: 'water', label: 'Water & Estuary' },
            { key: 'labels', label: 'Provenance Labels' },
        ];
        for (const l of layerDefs) {
            const b = document.createElement('button');
            b.className = 'tt-btn';
            b.textContent = l.label;
            b.addEventListener('click', () => {
                this.cb.toggleLayer(l.key);
                this.syncState();
            });
            this.layerBtns.set(l.key, b);
            this.layersMenu.appendChild(b);
        }
        this.host.appendChild(this.layersMenu);

        // Collapsible Demo Prompts Drawer
        this.promptsDrawer = document.createElement('div');
        this.promptsDrawer.className = 'tt-popover tt-prompts-pop';
        this.promptsDrawer.addEventListener('pointerdown', (e) => e.stopPropagation());
        this.promptsDrawer.addEventListener('wheel', (e) => e.stopPropagation());

        const pHdr = document.createElement('div');
        pHdr.className = 'tt-prompts-hdr';
        pHdr.innerHTML = `<span>Caernarfon Temporal Twin — Live Tornus + SPxF Demo Prompts</span><span style="font-weight:400;font-size:11px;color:#94a3b8;">Click Copy or Fill Tornus Prompt</span>`;
        this.promptsDrawer.appendChild(pHdr);

        const grid = document.createElement('div');
        grid.className = 'tt-prompts-grid';
        for (const p of DEMO_PROMPTS) {
            const card = document.createElement('div');
            card.className = 'tt-pcard';
            card.innerHTML = `
                <div class="tt-pcard-top">
                    <span class="tt-pcard-title">${p.title}</span>
                </div>
                <div class="tt-pcard-banks">SPxF: ${p.banks}</div>
                <div class="tt-pcard-text">${p.prompt}</div>
            `;
            const actions = document.createElement('div');
            actions.className = 'tt-pcard-actions';

            const copyBtn = document.createElement('button');
            copyBtn.className = 'tt-btn';
            copyBtn.textContent = 'Copy';
            copyBtn.addEventListener('click', () => {
                void navigator.clipboard?.writeText(p.prompt).catch(() => undefined);
                copyBtn.textContent = 'Copied ✓';
                setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1400);
            });

            const fillBtn = document.createElement('button');
            fillBtn.className = 'tt-btn active';
            fillBtn.textContent = 'Load into Tornus';
            fillBtn.addEventListener('click', () => {
                if (p.eraHint && this.cb.getEra() !== p.eraHint) {
                    this.cb.setEra(p.eraHint);
                    this.syncState();
                }
                const filled = this.tryFillTornusPrompt(p.prompt);
                void navigator.clipboard?.writeText(p.prompt).catch(() => undefined);
                fillBtn.textContent = filled ? 'Loaded in Dock ✓' : 'Copied to Clipboard ✓';
                setTimeout(() => { fillBtn.textContent = 'Load into Tornus'; }, 1600);
                this.promptsDrawer.classList.remove('open');
                promptsBtn.classList.remove('active');
            });

            actions.appendChild(copyBtn);
            actions.appendChild(fillBtn);
            card.appendChild(actions);
            grid.appendChild(card);
        }
        this.promptsDrawer.appendChild(grid);
        this.host.appendChild(this.promptsDrawer);

        layersBtn.addEventListener('click', () => {
            const open = this.layersMenu.classList.toggle('open');
            layersBtn.classList.toggle('active', open);
            if (open) {
                this.promptsDrawer.classList.remove('open');
                promptsBtn.classList.remove('active');
            }
        });

        promptsBtn.addEventListener('click', () => {
            const open = this.promptsDrawer.classList.toggle('open');
            promptsBtn.classList.toggle('active', open);
            if (open) {
                this.layersMenu.classList.remove('open');
                layersBtn.classList.remove('active');
            }
        });

        document.body.appendChild(this.host);
        this.syncState();
    }

    private sep(): HTMLSpanElement {
        const s = document.createElement('span');
        s.className = 'tt-sep';
        return s;
    }

    private tryFillTornusPrompt(text: string): boolean {
        try {
            const hud = document.getElementById('tornus-hud-host');
            const root = hud?.shadowRoot;
            const input = root?.querySelector<HTMLInputElement | HTMLTextAreaElement>('#prompt-input, textarea, input[type="text"]');
            if (!input) return false;
            input.value = text;
            input.dispatchEvent(new Event('input', { bubbles: true }));
            input.focus();
            return true;
        } catch {
            return false;
        }
    }

    syncState(): void {
        const era = this.cb.getEra();
        for (const [id, btn] of this.eraBtns) {
            btn.classList.toggle('active', id === era);
        }
        const layers = this.cb.getLayers();
        for (const [key, btn] of this.layerBtns) {
            btn.classList.toggle('active', layers[key]);
        }
        this.labelsLayer.style.display = layers.labels ? 'block' : 'none';
    }

    /** Called every frame to keep live EPSG:27700 readout and 3D provenance labels crisp. */
    update(view: View, groundAnchor: readonly [number, number, number]): void {
        const now = performance.now();
        if (now - this.lastCoordUpdate >= 120) {
            this.lastCoordUpdate = now;
            const bng = planetWorldToBng([groundAnchor[0], groundAnchor[1], groundAnchor[2]]);
            const eyeBng = planetWorldToBng(view.eye);
            const groundElev = Number.isFinite(bng.altM) ? bng.altM : eyeBng.altM;
            this.coordEl.textContent = `${bng.gridRef} · ${groundElev.toFixed(1)} m ODN`;
        }

        const layers = this.cb.getLayers();
        if (!layers.labels) return;

        const labels = this.cb.getLabels();
        const activeIds = new Set(labels.map((l) => l.id));
        for (const [id, node] of this.labelNodes) {
            if (!activeIds.has(id)) {
                node.remove();
                this.labelNodes.delete(id);
            }
        }

        const vw = window.innerWidth;
        const vh = window.innerHeight;
        const focal = (0.5 * vh) / Math.tan(view.fov * 0.5);
        const panelEl = document.getElementById('panel');
        const panelOpen = Boolean(panelEl && !panelEl.hidden && !panelEl.classList.contains('shut'));
        const leftMargin = panelOpen ? 310 : 96;

        // First project all visible labels, sort front-to-back, then resolve 2D screen-space overlaps cleanly
        const projected: Array<{ lbl: ProvenanceLabel; node: HTMLDivElement; sx: number; sy: number; z: number }> = [];

        for (const lbl of labels) {
            let node = this.labelNodes.get(lbl.id);
            if (!node) {
                node = document.createElement('div');
                node.className = 'tt-marker';
                node.style.borderLeftColor = lbl.accent;
                node.innerHTML = `
                    <div class="tt-marker-title"></div>
                    <div class="tt-marker-meta"></div>
                    <div class="tt-marker-sub"></div>
                `;
                this.labelsLayer.appendChild(node);
                this.labelNodes.set(lbl.id, node);
            }
            node.style.borderLeftColor = lbl.accent;
            (node.children[0] as HTMLElement).textContent = lbl.title;
            (node.children[1] as HTMLElement).textContent = `BNG ${lbl.bng} · ${lbl.elevM.toLocaleString('en-GB')} m ODN`;
            (node.children[2] as HTMLElement).textContent = lbl.detail;

            const rx = lbl.position[0] - view.eye[0];
            const ry = lbl.position[1] - view.eye[1];
            const rz = lbl.position[2] - view.eye[2];
            const z = rx * view.ahead[0] + ry * view.ahead[1] + rz * view.ahead[2];
            const minZ = lbl.minDistM ?? 8;
            const maxZ = lbl.maxDistM ?? 6500;
            if (z < minZ || z > maxZ) {
                node.style.display = 'none';
                continue;
            }
            const x = rx * view.right[0] + ry * view.right[1] + rz * view.right[2];
            const y = rx * view.up[0] + ry * view.up[1] + rz * view.up[2];
            const sx = vw * 0.5 + (x / z) * focal;
            const sy = vh * 0.5 - (y / z) * focal;
            if (sx < leftMargin || sx > vw - 105 || sy < 95 || sy > vh - 125) {
                node.style.display = 'none';
                continue;
            }
            projected.push({ lbl, node, sx, sy, z });
        }

        projected.sort((a, b) => a.z - b.z);
        const placedBoxes: Array<{ x0: number; y0: number; x1: number; y1: number }> = [];
        for (const item of projected) {
            const boxW = 224;
            const boxH = 54;
            let sy = item.sy;
            for (let attempt = 0; attempt < 4; attempt++) {
                const x0 = item.sx - boxW * 0.5;
                const x1 = item.sx + boxW * 0.5;
                const y0 = sy - boxH;
                const y1 = sy;
                const hit = placedBoxes.find((b) => x0 < b.x1 && x1 > b.x0 && y0 < b.y1 && y1 > b.y0);
                if (!hit) break;
                sy = hit.y0 - 8;
            }
            if (sy - boxH < 86) {
                item.node.style.display = 'none';
                continue;
            }
            const maxZ = item.lbl.maxDistM ?? 6500;
            placedBoxes.push({ x0: item.sx - boxW * 0.5, y0: sy - boxH, x1: item.sx + boxW * 0.5, y1: sy });
            item.node.style.display = 'block';
            item.node.style.left = `${item.sx.toFixed(1)}px`;
            item.node.style.top = `${sy.toFixed(1)}px`;
            item.node.style.opacity = item.z > maxZ * 0.6 ? '0.76' : '0.95';
        }
    }

    destroy(): void {
        this.host.remove();
        this.labelsLayer.remove();
    }
}
