/**
 * WHY: the order of work in a frame. Each pass is one or two dispatches whose size the card decides, so
 * this file stays short whatever the world holds.
 */
import type { Vec3, View } from '../camera.ts';
import { CAERNARFON_PATCH, DEM_EAST, DEM_NORTH, DEM_ORIGIN_AT, DEM_ORIGIN_REST, DEM_UP, bngToWgs84 } from '../gis/bng.ts';
import { createEmptyGisResources, type GisGpuResources } from '../gis/terrainData.ts';
import type { Scene } from '../scene/scene.ts';
import { Air, exposureFor, hazeRange } from './air.ts';
import { Charts } from './charts.ts';
import type { Gpu } from './device.ts';
import { InstancedPropRenderer } from './instancedProps.ts';
import { Records, structLayout } from './layout.ts';
import { createFallbackPbrResources, type PbrGpuResources } from './pbrAssets.ts';
import { COMMON, bind, computeProgram, shaderModule } from './programs.ts';
import { PropRenderer } from './props.ts';
import { TerrainSurvey } from './survey.ts';
import { PassTimer } from './timing.ts';
import { Upscaler } from './upscaler.ts';
import { MOST_FAMILIES, RADIUS } from '../world/ground.ts';

/** What may be turned while looking. Every one has a console lever or a key, see src/main.ts. */
export interface Look {
    /** Footprint of a splat, in spacings. */
    radius: number;
    /** Pages are thinned until splats are this many pixels apart. */
    spacing: number;
    /** Splats with a larger radius, in pixels, are drawn by the triangle hardware. */
    widest: number;
    /** Reach of the filter that blends neighbouring splats, pixels. */
    blend: number;
    /** Towards the sun. */
    sun: Vec3;
    /** A sun that nothing hides, and no air: for the marbles, and for checks of shape and colour. */
    plain: boolean;
    shadows: boolean;
    /** Ground that rises around a place hides some of the sky. */
    skyline: boolean;
    /** Dust in the air, times what is usual. */
    haze: number;
    /** Light thrown back by the ground, times what is true. */
    bounce: number;
    /** Brightness of the picture, on top of what the eye gets used to. */
    exposure: number;
    /** Strength of screen-space visibility bitmask occlusion and colour bleed on nearby geometry. */
    ao: number;
    /** Strength of dual-lobe highlight glow. */
    bloom: number;
    /** Draw every page and every splat, whatever the pixels can use. */
    everything: boolean;
    showPages: boolean;
    /** A sky that cannot be mistaken for ground. */
    magenta: boolean;
    closing: boolean;
    filter: boolean;
    /** Detail slides in. Off: it switches at once. */
    slide: boolean;
    /** Ground cells may look this many pixels wide. */
    detail: number;
    /** Families of bricks made in a frame, at most. */
    build: number;
    /** Count what each change of detail does to the picture. Draws everything twice. */
    pops: boolean;
    /** Smoothing over time: anti-aliasing, and the upscaler when fewer lines are drawn than shown. Off: a plain stretch. */
    upscale: boolean;
    /** 0 to 1: how far ground and splats are made for the pixels shown rather than the fewer drawn, while upscaling. At 1
     * the ground is the same whatever is drawn, and the upscaler gathers its detail over a few frames; at 0 it is made for
     * the pixels drawn, cheaper and as soft as a stretch. */
    shownDetail: number;
    /** Real-world Caernarfon EPSG:27700 DEM terrain mode (false = stock procedural Earth). */
    demMode: boolean;
    /** Live era land-cover weights (0..1) applied instantaneously in shade.wgsl with zero rebuild flash. */
    eraForest: number;
    eraPasture: number;
    eraUrban: number;
    eraIndustrial: number;
    /** 0..1 blend weight for draping real Esri World Imagery satellite orthophoto onto terrain (1.0 in 2026 Modern). */
    eraOrtho: number;
}

export const DEFAULT_LOOK: Readonly<Look> = {
    radius: 1.1, spacing: 1, widest: 96, blend: 0.35, sun: [-0.52, 0.66, -0.54],
    everything: false, showPages: false, magenta: false, closing: true, filter: true,
    slide: true, detail: 1.5, build: 384, pops: false, upscale: true, shownDetail: 1,
    plain: false, shadows: true, skyline: true, haze: 1, bounce: 1, exposure: 1, ao: 1, bloom: 1,
    demMode: false, eraForest: 0, eraPasture: 0, eraUrban: 0, eraIndustrial: 0, eraOrtho: 0,
};

/** Where rays look for the ground: down from `at`, and down along the way. */
export interface Feet {
    at: Vec3; down: Vec3;
    /** Level direction of travel, and how fast that goes round the world, radians a second. */
    course?: Vec3; arc?: number;
    /** How fast the eye climbs, and whatever the one who asks wants back with the answer. */
    rise?: number; way?: { r: number; up: Vec3; rise: number; level: number; course: Vec3 };
}

export interface Drawn {
    splats: number; pages: number; blocks: number;
    /** Splats so wide that the triangle hardware drew them. */
    wide: number;
    /** Pages on screen whose cells look too large, and how many times too large the worst is. */
    late: number; worst: number;
}
export interface Meter {
    /** Pixels filled from a neighbour, and pixels where none was found, in one frame. */
    gaps: number; open: number;
}
/**
 * What the last change of detail did to the picture, in steps of 255: all but one in a thousand changed less than
 * `patch` (means of 4 x 4 pixels) and `p999` (single pixels). `largest` is the worst patch.
 */
export interface Pops { patch: number; p999: number; largest: number }

const WORK_BYTES = 48;
const METER_BYTES = 8;
const RAYS = 25;                    // answers of feet.wgsl, four numbers each: rays down, then probes along the way
const HEIGHTS = 64 * 4;
const STEPS_BYTES = 2048;
const WIDE_BYTES = 16;
const BACK_BYTES = WORK_BYTES + METER_BYTES + HEIGHTS * 4 + STEPS_BYTES + WIDE_BYTES;
const READBACKS = 6;
const MOST_BLOCKS = 1 << 20;
const MOST_WIDE = 1 << 16;

interface Back { readonly buffer: GPUBuffer; busy: boolean }
interface Groups {
    cut: GPUBindGroup; finish: GPUBindGroup; hull: GPUBindGroup; splat: GPUBindGroup; wide: GPUBindGroup; shade: GPUBindGroup; filter: GPUBindGroup;
    /** The scene's own cut, if it has one. */
    show: { program: GPUComputePipeline; group: GPUBindGroup } | null;
    feet?: GPUBindGroup;
}

const SIGHT_START = 64;     // the sight clock's first tick: see `clock`

export class Renderer {
    readonly timer: PassTimer;
    readonly look: Look = { ...DEFAULT_LOOK, sun: [...DEFAULT_LOOK.sun] };
    width = 0;
    height = 0;
    /** The size shown, at least the size drawn. */
    shownWidth = 0;
    shownHeight = 0;
    /** Smoothing over time and the upscaler, step 7. */
    readonly upscaler: Upscaler;
    /** What the eye is used to, times the lever: as the last frame was drawn. */
    exposure = 1;
    /** What the card chose to draw, and what it found, a few frames ago. Kept up to date while `watch` is on. */
    drawn: Drawn = { splats: 0, pages: 0, blocks: 0, wide: 0, late: 0, worst: 0 };
    meter: Meter = { gaps: 0, open: 0 };
    popped: Pops = { patch: 0, p999: 0, largest: 0 };
    onPops: ((pops: Pops) => void) | null = null;
    watch = true;
    /** Where to look for the ground, and who hears the 25 heights and 39 probes found: see feet.wgsl. */
    feet: Feet | null = null;
    onFeet: ((from: Feet, heights: Float32Array, probes: Float32Array) => void) | null = null;
    /** Where the eye is about to be and to look. Without it the ground is chosen for where it is. */
    soon: { eye: Vec3; ahead: Vec3 } | null = null;
    /** The eye moves or turns, or did a moment ago. While it is still, detail must not go back and forth. */
    moving = true;
    /** What the governor allows: this share of the new ground. */
    share = 1;
    /** The scene is a round world with its middle at the origin. */
    round = false;
    /** About how far the nearest thing is, metres. Depth in the finished picture is kept relative to it. */
    deep = 1;
    /** Of the eye, metres a second. Ground that streams past is made less fine. */
    speed: Vec3 = [0, 0, 0];

    /** Nearness and splat number for each pixel. */
    seen: GPUBuffer | null = null;
    /** Light, and nearness in the fourth channel: as shaded, and after the filter. */
    picture: GPUTexture | null = null;
    smoothed: GPUTexture | null = null;

    private readonly gpu: Gpu;
    private readonly format: GPUTextureFormat;
    private readonly record = new Records(structLayout(COMMON, 'Frame'));
    readonly uniform: GPUBuffer;
    private readonly meterBuffer: GPUBuffer;
    private readonly heights: GPUBuffer;
    private readonly steps: GPUBuffer;
    private before: GPUTexture | null = null;
    private popGroup: GPUBindGroup | null = null;
    private readonly began = performance.now();
    private readonly blocks: GPUBuffer;
    private readonly wide: GPUBuffer;
    private readonly noneWide: GPUBuffer;
    private readonly backs: Back[];
    private readonly sampler: GPUSampler;
    private programs: Programs | null = null;
    private scene: Scene | null = null;
    /** The Work of the frame, then the pages drawn, then the batches of chunks: `Drawing`, common.wgsl. One store, so that
     * no pass binds more than eight; the dispatches and draws it sizes read their numbers from its head. */
    private drawing: GPUBuffer | null = null;
    private sight: GPUBuffer | null = null;
    /** Ticks while the eye moves; each brick on screen notes it (shade.wgsl), and one unseen for 40 ticks may be hidden.
     * It starts well past 40: started at 1, beside notes of 0, no brick had been out of sight long enough, the skyline
     * hid nothing until the eye first moved, and a cold start made every hidden hillside at full detail. */
    private clock = SIGHT_START;
    /** Where each pixel's splat truly is, and which way it faces. */
    offsets: GPUTexture | null = null;
    private hullDepth: GPUTexture | null = null;
    private groups: Groups | null = null;
    private shown: GPUBindGroup | null = null;
    private turn = 0;
    /** The last frame shown was smoothed over time: if not, the next starts a new history. */
    private upscaling = false;
    readonly air: Air;
    /** Depth-composited physically-lit 3D spawned objects & structures. */
    readonly props: PropRenderer;
    /** GPU-instanced PBR glTF 2.0 hero models, alpha-card oak trees & 3D grass/foliage scatter. */
    readonly instanced: InstancedPropRenderer;
    /** Batch GPU octree terrain topology raycaster. */
    readonly survey: TerrainSurvey;
    /** Made when a scene first stands in real light. Until then, empty ones. */
    charts: Charts;
    private charted = false;
    private readonly fallbackGis: GisGpuResources;
    private gis: GisGpuResources | null = null;
    private readonly fallbackPbr: PbrGpuResources;
    private pbr: PbrGpuResources | null = null;

    constructor(gpu: Gpu, format: GPUTextureFormat) {
        const { device } = gpu;
        this.gpu = gpu;
        this.format = format;
        this.timer = new PassTimer(gpu);
        const own = (label: string, size: number, usage: number): GPUBuffer => device.createBuffer({ label, size, usage });
        const { STORAGE, COPY_DST, COPY_SRC, INDIRECT, UNIFORM, MAP_READ } = GPUBufferUsage;
        this.uniform = own('frame', this.record.layout.size, UNIFORM | COPY_DST);
        this.meterBuffer = own('meter', METER_BYTES, STORAGE | COPY_DST | COPY_SRC);
        this.heights = own('heights', HEIGHTS * 4, STORAGE | COPY_SRC);
        this.steps = own('steps', STEPS_BYTES, STORAGE | COPY_DST | COPY_SRC);
        this.blocks = own('blocks', MOST_BLOCKS * 4, STORAGE);
        this.wide = own('wide', WIDE_BYTES + MOST_WIDE * 4, STORAGE | INDIRECT | COPY_DST | COPY_SRC);
        this.noneWide = own('none wide', WIDE_BYTES, COPY_SRC | COPY_DST);
        device.queue.writeBuffer(this.noneWide, 0, new Uint32Array([6, 0, 0, 0]));
        this.backs = Array.from({ length: READBACKS }, () => ({ buffer: own('back', BACK_BYTES, MAP_READ | COPY_DST), busy: false }));
        this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
        this.air = new Air(gpu);
        this.props = new PropRenderer(gpu);
        this.instanced = new InstancedPropRenderer(gpu);
        this.survey = new TerrainSurvey(gpu);
        this.charts = new Charts(gpu, false);
        this.upscaler = new Upscaler(gpu, format);
        this.fallbackGis = createEmptyGisResources(gpu);
        this.fallbackPbr = createFallbackPbrResources(gpu);
    }

    /** Attach real-world GIS GPU textures (DEM + land-cover mask) for shade.wgsl live land-cover rendering. */
    setGis(gis: GisGpuResources | null): void {
        this.gis = gis;
        this.look.demMode = Boolean(gis?.enabled);
        this.groups = null;
    }

    /** Attach real photographed CC0 PBR texture arrays (albedo/normal/ARM + foliage atlas) from Tornus AssetBridge. */
    setPbr(pbr: PbrGpuResources | null): void {
        this.pbr = pbr;
        this.groups = null;
        this.props.invalidateBindings();
        this.instanced.invalidateBindings();
    }

    getPbr(): PbrGpuResources {
        return this.pbr ?? this.fallbackPbr;
    }

    async setScene(scene: Scene): Promise<void> {
        const { device } = this.gpu;
        if (!this.programs) {
            this.programs = await loadPrograms(this.gpu, this.format);
            await this.air.load(this.uniform);
            await this.props.load();
            await this.instanced.load();
            await this.survey.load();
            await this.upscaler.load();
        }
        this.upscaler.forget();
        if (scene.ground && !this.charted) {
            this.charted = true;
            this.charts.destroy();
            this.charts = new Charts(this.gpu, true);
            await this.charts.load();
        }
        this.charts.forget();
        if (scene.ground) this.charts.attach(scene, this.uniform);
        this.survey.attach(scene, this.uniform);
        this.scene = scene;
        this.drawing?.destroy();
        this.sight?.destroy();
        this.sight = device.createBuffer({ label: 'sight', size: scene.pageCount * 4, usage: GPUBufferUsage.STORAGE });
        this.clock = SIGHT_START;
        const { STORAGE, INDIRECT, COPY_DST, COPY_SRC } = GPUBufferUsage;
        this.drawing = device.createBuffer({
            label: 'drawing', size: WORK_BYTES + (scene.pageCount + scene.chunkCount) * 8, usage: STORAGE | INDIRECT | COPY_DST | COPY_SRC,
        });
        this.groups = null;
        this.shown = null;
        this.props.invalidateBindings();
        this.instanced.invalidateBindings();
    }

    /** The size drawn, and the size shown when that is larger: the upscaler makes up the difference. */
    resize(width: number, height: number, shownWidth = width, shownHeight = height): void {
        this.shownWidth = Math.max(width, shownWidth);
        this.shownHeight = Math.max(height, shownHeight);
        if (width === this.width && height === this.height) return;
        const { device } = this.gpu;
        this.width = width;
        this.height = height;
        for (const old of [this.seen, this.picture, this.smoothed, this.offsets, this.hullDepth, this.before]) old?.destroy();
        this.seen = device.createBuffer({
            label: 'seen', size: width * height * 8,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        const { STORAGE_BINDING, TEXTURE_BINDING, COPY_SRC, RENDER_ATTACHMENT } = GPUTextureUsage;
        const own = (label: string, format: GPUTextureFormat, usage: number): GPUTexture => device.createTexture({ label, size: [width, height], format, usage });
        this.picture = own('picture', 'rgba16float', STORAGE_BINDING | TEXTURE_BINDING | COPY_SRC);
        this.smoothed = own('smoothed', 'rgba16float', STORAGE_BINDING | TEXTURE_BINDING | COPY_SRC | RENDER_ATTACHMENT);
        this.offsets = own('offsets', 'rg32uint', STORAGE_BINDING | TEXTURE_BINDING);
        this.hullDepth = own('hull', 'depth32float', RENDER_ATTACHMENT | TEXTURE_BINDING);
        this.props.resize(width, height);
        this.before = null;
        this.popGroup = null;
        this.groups = null;
        this.shown = null;
        this.props.invalidateBindings();
        this.instanced.invalidateBindings();
    }

    private bindScene(p: Programs, scene: Scene): Groups {
        const { gpu, uniform, drawing, sight, blocks, wide, seen, picture, smoothed, offsets, hullDepth, meterBuffer: meter, heights } = this;
        if (!drawing || !sight || !seen || !picture || !smoothed || !offsets || !hullDepth) throw new Error('set a size before drawing');
        const solid = hullDepth.createView();
        const pbr = this.pbr ?? this.fallbackPbr;
        const groups: Groups = {
            show: scene.attach?.({ uniform, drawing, blocks, sight }) ?? null,
            cut: bind(gpu, p.cut, uniform, scene.pages, drawing),
            finish: bind(gpu, p.finish, null, null, drawing),
            hull: bind(gpu, p.hull, uniform, scene.pages, blocks),
            splat: bind(gpu, p.splat, uniform, scene.pages, drawing, scene.place, scene.look, seen, solid, wide),
            wide: bind(gpu, p.wide, uniform, scene.pages, drawing, scene.table, scene.place, scene.look, wide, seen, solid),
            shade: bind(gpu, p.shade, uniform, seen, scene.look, picture.createView(), offsets.createView(), scene.pages, scene.place, solid, meter,
                drawing, scene.table, sight, ...this.charts.looks, ...this.air.looks, (this.gis ?? this.fallbackGis).maskView,
                pbr.albedoView, pbr.normalView, pbr.armView, pbr.sampler, (this.gis ?? this.fallbackGis).orthoView),
            filter: bind(gpu, p.filter, uniform, picture.createView(), offsets.createView(), smoothed.createView()),
        };
        if (scene.ground) {
            const { nodes, field } = scene.ground;
            groups.feet = bind(gpu, p.feet, uniform, nodes, field, heights);
        }
        this.groups = groups;
        return groups;
    }

    /** `finer`: how many times smaller cells and splat spacings are asked for than the pixels drawn would want. */
    private write(view: View, scene: Scene, shift: readonly [number, number], finer: number): void {
        const { look, record: r } = this;
        const real = !!scene.ground && !look.plain;
        // The eye in whole steps and a rest. Further out than whole numbers reach, the rest takes it all: from there
        // nobody sees half a metre.
        const { unit } = scene;
        const whole = view.eye.map((v) => Math.max(-2e9, Math.min(2e9, Math.floor(v / unit))));
        r.set('eye_at', whole);
        r.set('eye_rest', view.eye.map((v, k) => v - whole[k]! * unit));
        r.set('unit', unit);
        r.set('middle', this.round ? view.eye.map((v) => -v) : [0, -1e7, 0]);
        r.set('deep', this.deep);
        const seen = (p: Vec3 | undefined): number[] => (p ? p.map((v, k) => v - view.eye[k]!) : [0, 0, 0]);
        r.set('right', view.right);
        r.set('up', view.up);
        r.set('ahead', view.ahead);
        r.set('focal', 0.5 * this.height / Math.tan(view.fov * 0.5));
        r.set('shift', shift);
        r.set('width', this.width);
        r.set('height', this.height);
        r.set('near', 0.02);
        const s = Math.hypot(...look.sun) || 1;
        const sun = look.sun.map((v) => v / s) as Vec3;
        r.set('sun', sun);
        const away = Math.hypot(...view.eye);
        const high = Math.max(0.001, (away - RADIUS) / 1000);
        const [hazeNear, hazeFar] = hazeRange(high);
        if (real) this.charts.plan(view.eye, sun, this.deep, (this.scene as { stats?: { made: number } } | null)?.stats?.made ?? 0);
        r.set('high', high);
        r.set('haze', look.haze);
        r.set('haze_near', hazeNear);
        r.set('haze_far', hazeFar);
        r.set('bounce', look.bounce);
        this.exposure = look.exposure * (real ? exposureFor(view.eye.reduce((sum, v, k) => sum + v / away * sun[k]!, 0), high) : 1);
        r.set('exposure', this.exposure);
        r.set('charts_from', this.charts.from);
        r.set('sky_charts', this.charts.sky && look.skyline ? 1 : 0);
        r.set('radius', look.radius);
        r.set('spacing', look.spacing / finer);
        r.set('widest', look.widest);
        r.set('blend', look.blend);
        r.set('pages', scene.pageCount);
        r.set('chunks', scene.chunkCount);
        r.set('flags', (look.everything ? 3 : 0) | (look.showPages ? 4 : 0) | (look.magenta ? 8 : 0)
            | (look.closing ? 0 : 16) | (look.filter ? 0 : 32) | (look.slide ? 0 : 64)
            | (real ? 0 : 256) | (look.shadows ? 0 : 512));
        r.set('feet', seen(this.feet?.at));
        r.set('down', this.feet?.down ?? [0, -1, 0]);
        r.set('course', this.feet?.course ?? [0, 0, 0]);
        r.set('arc', this.feet?.arc ?? 0);
        r.set('rise', this.feet?.rise ?? 0);
        r.set('speed', this.speed);
        if (this.moving) this.clock++;
        r.set('clock', this.clock);
        r.set('detail', look.detail / finer);
        r.set('soon', seen(this.soon?.eye));
        r.set('soon_ahead', this.soon?.ahead ?? view.ahead);
        r.set('time', (performance.now() - this.began) / 1000);
        r.set('budget', Math.max(0, Math.min(MOST_FAMILIES, Math.round(look.build * this.share))));
        r.set('turn', this.turn);
        r.set('dem_mode', look.demMode ? 1 : 0);
        r.set('dem_origin_at', DEM_ORIGIN_AT);
        r.set('dem_half', this.gis?.halfSizeM ?? CAERNARFON_PATCH.halfSizeM);
        r.set('dem_origin_rest', DEM_ORIGIN_REST);
        r.set('era_forest', look.eraForest);
        r.set('dem_east', DEM_EAST);
        r.set('era_pasture', look.eraPasture);
        r.set('dem_north', DEM_NORTH);
        r.set('era_urban', look.eraUrban);
        r.set('dem_up', DEM_UP);
        r.set('era_industrial', look.eraIndustrial);
        r.set('lidar_min_m', this.gis?.lidarMinOffsetM ?? [0, 0]);
        r.set('lidar_size_m', this.gis?.lidarSizeM ?? 0);
        r.set('era_ortho', this.gis?.orthoEnabled ? look.eraOrtho : 0);
        const centerWgs = bngToWgs84(
            this.gis?.meta?.centerEasting ?? CAERNARFON_PATCH.centerEasting,
            this.gis?.meta?.centerNorthing ?? CAERNARFON_PATCH.centerNorthing,
        );
        const lat0 = centerWgs.lat * (Math.PI / 180);
        const lon0 = centerWgs.lon * (Math.PI / 180);
        r.set('earth_trig', [Math.sin(lat0), Math.cos(lat0), Math.sin(lon0), Math.cos(lon0)]);
        r.set('ao', real ? look.ao : 0);
        r.set('bloom', real ? look.bloom : 0);
        this.gpu.device.queue.writeBuffer(this.uniform, 0, r.bytes);
    }

    /** Draws one frame. With no target the picture is made but not shown. */
    frame(view: View, target: GPUTextureView | null): void {
        const { device } = this.gpu;
        const { scene, programs: p, timer, width, height } = this;
        if (!scene || !p) return;
        const groups = this.groups ?? this.bindScene(p, scene);
        this.turn++;
        // Only a frame that is shown is shifted and kept: the checks' frames are drawn as they are.
        const upscale = !!target && this.look.upscale;
        if (upscale) {
            if (!this.upscaling) this.upscaler.forget();
            this.upscaler.size(width, height, this.shownWidth, this.shownHeight);
        }
        if (target) this.upscaling = upscale;
        // Ground made for the pixels drawn would be as soft shown larger as a stretch: no shift brings back a stone that was
        // never made. So it is made for the pixels shown, and each frame samples it at other places. Frames that are not
        // shown ask for the same, or the ground would change between them.
        if ((this.props.consumeShadowsDirty() || this.instanced.consumeShadowsDirty()) && scene.ground) this.charts.invalidate();
        const finer = this.look.upscale ? Math.max(1, this.shownHeight / height) ** Math.min(1, Math.max(0, this.look.shownDetail)) : 1;
        this.write(view, scene, upscale ? this.upscaler.shift() : [0, 0], finer);

        const encoder = device.createCommandEncoder({ label: 'frame' });
        timer.begin(this.watch);
        const named = (label: string): GPUComputePassDescriptor => ({ label, ...timer.pass(label) });
        const run = (label: string, program: GPUComputePipeline, group: GPUBindGroup, x: number, y = 1): void => {
            const pass = encoder.beginComputePass(named(label));
            pass.setPipeline(program);
            pass.setBindGroup(0, group);
            pass.dispatchWorkgroups(x, y);
            pass.end();
        };
        const tiles = [Math.ceil(width / 8), Math.ceil(height / 8)] as const;
        const draw = (timed: boolean): void => {
            const says = timed ? named : (label: string): GPUComputePassDescriptor => ({ label: `${label}, before` });
            const one = (label: string, program: GPUComputePipeline, group: GPUBindGroup, x: number, y = 1): void => {
                const pass = encoder.beginComputePass(says(label));
                pass.setPipeline(program);
                pass.setBindGroup(0, group);
                pass.dispatchWorkgroups(x, y);
                pass.end();
            };
            encoder.clearBuffer(this.meterBuffer);
            encoder.clearBuffer(this.drawing!, 0, WORK_BYTES);
            encoder.clearBuffer(this.seen!);
            encoder.copyBufferToBuffer(this.noneWide, 0, this.wide, 0, WIDE_BYTES);
            const cut = encoder.beginComputePass(says('cut'));
            cut.setPipeline(groups.show?.program ?? p.cut);
            cut.setBindGroup(0, groups.show?.group ?? groups.cut);
            cut.dispatchWorkgroups(Math.ceil(scene.pageCount / 64));
            cut.setPipeline(p.finish);
            cut.setBindGroup(0, groups.finish);
            cut.dispatchWorkgroups(1);
            cut.end();

            const hull = encoder.beginRenderPass({
                label: 'hull', ...(timed ? timer.pass('hull') : {}), colorAttachments: [],
                depthStencilAttachment: { view: this.hullDepth!.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
            });
            hull.setPipeline(p.hull);
            hull.setBindGroup(0, groups.hull);
            hull.drawIndirect(this.drawing!, 24);
            hull.end();

            const splat = encoder.beginComputePass(says('splat'));
            splat.setPipeline(p.splat);
            splat.setBindGroup(0, groups.splat);
            splat.dispatchWorkgroupsIndirect(this.drawing!, 0);
            splat.end();

            const wide = encoder.beginRenderPass({
                label: 'wide', ...(timed ? timer.pass('wide') : {}), colorAttachments: [],
                depthStencilAttachment: { view: this.hullDepth!.createView(), depthReadOnly: true },
            });
            wide.setPipeline(p.wide);
            wide.setBindGroup(0, groups.wide);
            wide.drawIndirect(this.wide, 0);
            wide.end();
            one('shade', p.shade, groups.shade, ...tiles);
            one('filter', p.filter, groups.filter, ...tiles);
        };

        // Prepare 3D props & GPU-instanced glTF/foliage batches BEFORE charts & main draw!
        this.props.prepare(view);
        this.instanced.prepare(view);

        // Light first, from the ground as it was drawn last. The pop meter then sees changes of detail only.
        if (scene.ground && !this.look.plain) {
            this.charts.draw(encoder, scene.pageCount, named, this.props, this.instanced);
            this.air.draw(encoder, this.look.haze, named);
        }
        // For the pop meter: the same camera, but still with the bricks and slides of the last frame.
        const pops = this.look.pops && !!scene.prepare && this.turn > 2;
        if (pops) {
            this.before ??= device.createTexture({
                label: 'before', size: [width, height], format: 'rgba16float', usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,
            });
            this.popGroup ??= bind(this.gpu, p.pops, this.before.createView(), this.smoothed!.createView(), this.steps, this.uniform);
            draw(false);
            encoder.copyTextureToTexture({ texture: this.smoothed! }, { texture: this.before }, [width, height]);
        }
        scene.prepare?.(encoder, named, this.watch);
        this.survey.dispatch(encoder, view.eye);
        draw(true);
        if (pops) {
            encoder.clearBuffer(this.steps);
            run('pop meter', p.pops, this.popGroup!, ...tiles);
        }
        if (this.props.list().length > 0 || this.instanced.hasBatches()) {
            const runVbao = !!scene.ground && !this.look.plain && (this.look.ao > 0 || this.look.bloom > 0);
            this.props.draw(
                encoder,
                timer.pass('props').timestampWrites,
                this.uniform,
                this.picture!,
                this.smoothed!,
                this.charts.looks,
                this.air.looks,
                this.pbr ?? this.fallbackPbr,
                this.instanced,
                runVbao ? named('vbao') : undefined,
            );
        }
        if (upscale) this.upscaler.gather(encoder, named('upscale'), this.uniform, this.smoothed!, view, 0.5 * height / Math.tan(view.fov * 0.5), this.exposure);
        const back = this.watch || this.feet ? this.backs.find((b) => !b.busy) : undefined;
        const feet = back && this.feet && groups.feet ? this.feet : null;
        if (feet) run('feet', p.feet, groups.feet!, 1);

        if (target && upscale) {
            this.upscaler.show(encoder, { label: 'present', ...timer.pass('present') }, this.uniform, target);
        } else if (target) {
            this.shown ??= bind(this.gpu, p.present, this.smoothed!.createView(), this.sampler, this.uniform);
            const present = encoder.beginRenderPass({
                label: 'present', ...timer.pass('present'),
                colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store' }],
            });
            present.setPipeline(p.present);
            present.setBindGroup(0, this.shown);
            present.draw(3);
            present.end();
        }

        timer.end(encoder);
        if (back) {
            encoder.copyBufferToBuffer(this.drawing!, 0, back.buffer, 0, WORK_BYTES);
            encoder.copyBufferToBuffer(this.meterBuffer, 0, back.buffer, WORK_BYTES, METER_BYTES);
            encoder.copyBufferToBuffer(this.heights, 0, back.buffer, WORK_BYTES + METER_BYTES, HEIGHTS * 4);
            if (pops) encoder.copyBufferToBuffer(this.steps, 0, back.buffer, WORK_BYTES + METER_BYTES + HEIGHTS * 4, STEPS_BYTES);
            encoder.copyBufferToBuffer(this.wide, 0, back.buffer, BACK_BYTES - WIDE_BYTES, WIDE_BYTES);
        }
        device.queue.submit([encoder.finish()]);
        timer.collect();
        this.survey.submitted();
        scene.submitted?.();
        if (back) this.readBack(back, feet, pops);
    }

    private readBack(back: Back, feet: Feet | null, pops: boolean): void {
        back.busy = true;
        back.buffer.mapAsync(GPUMapMode.READ).then(() => {
            const copy = back.buffer.getMappedRange().slice(0);
            back.buffer.unmap();
            back.busy = false;
            const w = new Uint32Array(copy);
            this.drawn = { splats: w[4]!, pages: w[5]!, blocks: w[7]!, wide: w[(BACK_BYTES - WIDE_BYTES) / 4 + 1]!, late: w[10]!, worst: w[11]! / 100 };
            this.meter = { gaps: w[WORK_BYTES / 4]!, open: w[WORK_BYTES / 4 + 1]! };
            if (feet) {
                const all = new Float32Array(copy, WORK_BYTES + METER_BYTES, HEIGHTS);
                this.onFeet?.(feet, Float32Array.from({ length: RAYS }, (_, i) => all[i * 4]!), all.slice(RAYS * 4));
            }
            if (pops) {
                const first = (WORK_BYTES + METER_BYTES) / 4 + HEIGHTS;
                // The value that all but one in a thousand stay below, and the largest.
                const read = (at: number): [number, number] => {
                    const steps = w.subarray(at, at + 256);
                    const all = steps.reduce((a, b) => a + b, 0);
                    let p999 = 0, largest = 0, above = all;
                    for (let v = 0; v < 256; v++) {
                        above -= steps[v]!;
                        if (steps[v]! > 0) largest = v;
                        if (above > all * 0.001) p999 = v + 1;
                    }
                    return [p999, largest];
                };
                const [p999] = read(first);
                const [patch, largest] = read(first + 256);
                this.popped = { patch, p999, largest };
                this.onPops?.(this.popped);
            }
        }, () => { back.busy = false; });
    }
}

interface Programs {
    readonly cut: GPUComputePipeline;
    readonly finish: GPUComputePipeline;
    readonly hull: GPURenderPipeline;
    readonly splat: GPUComputePipeline;
    readonly wide: GPURenderPipeline;
    readonly shade: GPUComputePipeline;
    readonly filter: GPUComputePipeline;
    readonly pops: GPUComputePipeline;
    readonly feet: GPUComputePipeline;
    readonly present: GPURenderPipeline;
}

async function loadPrograms(gpu: Gpu, format: GPUTextureFormat): Promise<Programs> {
    if (structLayout(COMMON, 'Work').size !== WORK_BYTES) throw new Error('the Work record changed size');
    const hull = async (): Promise<GPURenderPipeline> => gpu.device.createRenderPipelineAsync({
        label: 'hull', layout: 'auto',
        vertex: { module: await shaderModule(gpu, 'hull'), entryPoint: 'corner' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    });
    const wide = async (): Promise<GPURenderPipeline> => {
        const module = await shaderModule(gpu, 'wide', ['atomic_vec2u_min_max']);
        return gpu.device.createRenderPipelineAsync({
            label: 'wide', layout: 'auto',
            vertex: { module, entryPoint: 'corner' },
            fragment: { module, entryPoint: 'show', targets: [] },
            // No test: a disc leans, and its corner's depth says nothing. The shader asks the hull itself.
            depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
        });
    };
    const present = async (): Promise<GPURenderPipeline> => {
        const module = await shaderModule(gpu, 'present');
        return gpu.device.createRenderPipelineAsync({
            label: 'present', layout: 'auto',
            vertex: { module, entryPoint: 'corner' },
            fragment: { module, entryPoint: 'show', targets: [{ format }] },
        });
    };
    const [cut, finish, hulls, splat, wides, shade, filter, pops, feet, shown] = await Promise.all([
        computeProgram(gpu, 'cut'),
        computeProgram(gpu, 'cut', { entry: 'finish' }),
        hull(),
        computeProgram(gpu, 'splat', { enable: ['atomic_vec2u_min_max'] }),
        wide(),
        computeProgram(gpu, 'shade'),
        computeProgram(gpu, 'filter'),
        computeProgram(gpu, 'pops'),
        computeProgram(gpu, 'feet', { enable: ['f16'] }),
        present(),
    ]);
    return { cut, finish, hull: hulls, splat, wide: wides, shade, filter, pops, feet, present: shown };
}
