/**
 * WHY: decides when each chart is drawn anew, and draws it. A chart is the ground as seen by the sun, or from
 * straight above: see src/shaders/chart.wgsl. Only a few are drawn in a frame, the ones that need it most, so the
 * cost is the same whether the sun stands still or is dragged across the sky.
 */
import type { Vec3 } from '../camera.ts';
import type { Scene } from '../scene/scene.ts';
import type { Gpu } from './device.ts';
import { Records, structLayout, wordsOf } from './layout.ts';
import { bind, computeProgram, drawProgram, shaderText } from './programs.ts';
import type { InstancedPropRenderer } from './instancedProps.ts';
import type { PropRenderer } from './props.ts';

const text = shaderText('chart');
const constant = (name: string): number => Number(new RegExp(`const ${name}\\s*=\\s*([\\d.]+)`).exec(text)![1]);
const SUN = constant('SUN_CHARTS'), TOP = constant('TOP_CHARTS'), ALL = constant('ALL_CHARTS'), ON_HAND = constant('ON_HAND');
const SUN_SIZE = constant('SUN_SIZE'), TOP_SIZE = constant('TOP_SIZE'), TILE = constant('TILE');
const KEPT = { sun: constant('SUN_KEPT'), top: constant('TOP_KEPT') };
const FIRST_HALF = constant('FIRST_HALF'), HELD = constant('HELD'), HELD_BY_NEXT = constant('HELD_BY_NEXT'), DRIFT_UNIT = constant('DRIFT_UNIT');
const NO_TOP = constant('NO_TOP'), MOST_LEAN = constant('MOST_LEAN');
const CHART = structLayout(text, 'Chart'), ROW = structLayout(text, 'SunRow');
const { right: RIGHT, half_: HALF, up: UP, texel: TEXEL, towards: TOWARDS, room: ROOM, offset: OFFSET, lies: LIES, shown: SHOWN, hole: HOLE,
    eye_on: EYE_ON, top: TOP_WORD } = wordsOf(CHART) as Record<string, number>;
const { right: ROW_RIGHT, up: ROW_UP, drift: ROW_DRIFT, holds: ROW_HOLDS, high: ROW_HIGH, layer: ROW_LAYER } = wordsOf(ROW) as Record<string, number>;
const HIGHEST = 26;                 // level of a chart that holds the whole world, seen from far out
const NOT_DUE = 0xffffffff;
const ROOMS = { sun: 6, top: 4 };   // charts drawn in one frame, at most: all of the sun's in a few frames while it is dragged
const USUAL = { sun: 2, top: 1 };
const FEWEST_BATCHES = 1 << 19;     // room in the list of what the charts of one frame draw, at the least: see `attach`
const WORK_BYTES = 32;
const ANCHORED = 5000;              // metres the eye may go before the grid is counted from a new point
const STILL = 60;                   // frames without new ground or a step of the eye, after which charts are drawn anew by age only now and then
const FADE = 8;                     // frames over which a chart drawn anew comes in from the one before
const AGED = 3;                     // a chart is drawn anew by age once in this many rounds of all of them
const LATE = 1.5;                   // what the need of one from above must come to before it is drawn after two of the sun's
const MUST = 0.16;                  // how far from its middle the eye may be, in halves of it, before a chart is drawn whatever else is
const TOO_FAR = 0.18;               // the same for one that is still coming in
const APART = 0.04;                 // of a smaller chart's half: with its middle no further off, of every place one of the two is sure (sun.wgsl)
const HOLDS = 0.3;                  // and with this, it holds all that the next one leaves out
const NOT_HELD = 0x80000000;        // sun.wgsl
const EARLY = 0.06;                 // of a chart's half: so far ahead of a flying eye its middle is laid
const SOON = 45;                    // but no further than the eye comes in so many frames
const RIPE = 0.9;                   // levels the smallest chart may be too small before the next one takes over, once that has come in
const OUTGROWN = 1.3;               // and before it does so in any case
const LEFT = 0.6;                   // how far behind the smallest may lie, in halves of it, when it is about to be done with
const KEPT_BEFORE = 0.8;            // when it is, its last drawing must have come in so far, or the one before is what goes out
const AHEAD = 0.0036;               // radians: while the sun moves, a chart is drawn for where it will stand so much later
const PAST = 0.0024;                // and is due again when the sun has gone so far beyond that
const FURTHEST = 0.018;             // so far from the sun a chart was drawn for, shadows are still moved on it (`driftOf`)
const REST = 0.0012;                // once the sun stands still: how far off it a chart may stay
const LONG = 48;                    // frames over which a chart comes in at most, while the sun moves
const PAUSE = 20;                   // frames without a step of the sun, after which it stands still: a hand on the mouse does not move it in each
const DRAGGED = [0.0005, 0.0012];   // radians a frame: from here on the sun is being dragged a little, and altogether. A day of 24 minutes makes 0.00007
const SNAP = 0.02;                  // radians: a sun turned further than this since the one before shows the new one at once
const SLOW = 16;                    // frames over which one drawn by age alone comes in: all that changes then is new ground
const SPARE = 4;                    // layers kept free for charts the eye or the sun needs, while others come in slowly
const ARRIVING = 30;                // frames after the ground last made something in which it still counts as changing
const NOTHING = { tops_sure: 0, tops_new: 0, suns_held: 0, suns_new: 0, suns_two: 0, suns_gone: 0, suns_apart: 0, suns_hollow: 0, suns_were_hollow: 0, suns_due: 0, tops_due: 0, sun_quick: 0,
    tops_right: [1, 0, 0] as Vec3, tops_up: [0, 0, -1] as Vec3, tops_towards: [0, 1, 0] as Vec3 };

/** Where the k-th chart of a frame is drawn in the store of heights, in words: the sun's first. */
const placeOf = (k: number): number => (k < ROOMS.sun ? k * SUN_SIZE ** 2 : ROOMS.sun * SUN_SIZE ** 2 + (k - ROOMS.sun) * TOP_SIZE ** 2);

const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const along = (a: Vec3, s: number, b: Vec3, t: number): Vec3 => [a[0] * s + b[0] * t, a[1] * s + b[1] * t, a[2] * s + b[2] * t];
const unit = (a: Vec3): Vec3 => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
/** How far apart two places are. This and the functions below run for dozens of charts in every frame: no small arrays in them. */
const gap = (a: Vec3, b: Vec3): number => Math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2);
/** How far `a` lies from `b` along `c`. */
const further = (a: Vec3, b: Vec3, c: Vec3): number => (a[0] - b[0]) * c[0] + (a[1] - b[1]) * c[1] + (a[2] - b[2]) * c[2];
/** Half the edge of a chart, metres. */
const halfOf = (level: number): number => FIRST_HALF * 2 ** level;

/** `at`: the place it was drawn round, `eye`: where the eye was then. */
interface Chart { level: number; hole: number; middle: Vec3; at: Vec3; eye: Vec3; right: Vec3; up: Vec3; towards: Vec3; sun: Vec3; turn: number }
export interface ChartPrograms {
    cut: GPUComputePipeline; finish: GPUComputePipeline; splat: GPUComputePipeline;
    depth: GPURenderPipeline; each: GPUComputePipeline; spread: GPUComputePipeline;
    fill: GPUComputePipeline; skyline: GPUComputePipeline;
}

/** Asked for by themselves, long before the charts take their room. */
export async function chartPrograms(gpu: Gpu): Promise<ChartPrograms> {
    const [cut, finish, splat, depth, each, spread, fill, skyline] = await Promise.all([
        computeProgram(gpu, 'chart-cut'), computeProgram(gpu, 'chart-cut', { entry: 'finish' }), computeProgram(gpu, 'chart-splat'),
        drawProgram(gpu, 'chart-sun', [], (module) => ({
            fragment: { module, entryPoint: 'depth', targets: [] },
            depthStencil: { format: 'depth16unorm', depthWriteEnabled: true, depthCompare: 'always' },
        })),
        computeProgram(gpu, 'chart-sun', { entry: 'each' }), computeProgram(gpu, 'chart-sun', { entry: 'spread' }),
        computeProgram(gpu, 'chart-top', { entry: 'fill' }), computeProgram(gpu, 'chart-top', { entry: 'skyline' }),
    ]);
    return { cut, finish, splat, depth, each, spread, fill, skyline };
}

/** A share from -1 to 1 as a whole number of so many bits. */
const packed = (share: number, bits: number): number => Math.round(Math.max(-1, Math.min(1, share)) * (2 ** (bits - 1) - 1)) & (2 ** bits - 1);

/** How far shadows have moved on a chart of the sun since it was drawn, for each step of height; nothing once the sun has gone too far. */
function driftOf(c: Chart, sun: Vec3): number {
    const ahead = Math.max(dot(sun, c.towards), 0.5);
    const x = dot(sun, c.right) / ahead;
    const y = dot(sun, c.up) / ahead;
    const t = Math.min(1, Math.max(0, (Math.sqrt(x * x + y * y) - FURTHEST) / 0.004));
    const gentle = (1 - t * t * (3 - 2 * t)) / DRIFT_UNIT;
    return (packed(x * gentle, 16) | packed(y * gentle, 16) << 16) >>> 0;
}

/** How far the eye has strayed from the stretch between where it was when a chart was drawn and the place that was drawn round, metres. */
function strayed(c: Chart, eye: Vec3): number {
    const x = c.at[0] - c.eye[0], y = c.at[1] - c.eye[1], z = c.at[2] - c.eye[2];
    const share = Math.max(0, Math.min(1, (x * (eye[0] - c.eye[0]) + y * (eye[1] - c.eye[1]) + z * (eye[2] - c.eye[2])) / Math.max(1e-9, x * x + y * y + z * z)));
    return Math.sqrt((eye[0] - c.eye[0] - x * share) ** 2 + (eye[1] - c.eye[1] - y * share) ** 2 + (eye[2] - c.eye[2] - z * share) ** 2);
}

/** How far the eye has come past the place a chart was drawn round, metres: less than nothing while it still lies ahead. */
function past(c: Chart, eye: Vec3, course: Vec3): number {
    const pace = Math.sqrt(dot(course, course));
    return pace > 0 ? further(eye, c.at, course) / pace : gap(eye, c.at);
}

/** The ball in which the next smaller chart holds all there is, as `holds` in the shader's `SunRow` wants it: in both of its
 * drawings, while a new one comes in. */
function ballOf(c: Chart, now: Chart | null, then: Chart | null): number {
    const a = now?.level === c.level - 1 ? now : then;
    const b = then?.level === c.level - 1 ? then : a;
    if (a?.level !== c.level - 1 || !b) return packed(-1, 8) << 16;       // no ball at all: everything counts
    const s = 1 / halfOf(c.level);
    const x = (0.5 * (a.middle[0] + b.middle[0]) - c.middle[0]) * s;
    const y = (0.5 * (a.middle[1] + b.middle[1]) - c.middle[1]) * s;
    const z = (0.5 * (a.middle[2] + b.middle[2]) - c.middle[2]) * s;
    const large = 0.5 * HELD - 0.5 * gap(a.middle, b.middle) * s - 0.0054;      // less what the few bits lose at most
    if (Math.sqrt(x * x + y * y + z * z) + HELD_BY_NEXT <= large) return 0;
    const share = (v: Vec3): number => packed((x * v[0] + y * v[1] + z * v[2]) / 0.5, 8);
    return (share(c.right) | share(c.up) << 8 | share(c.towards) << 16 | packed(Math.max(0, large) / 0.5, 8) << 24) >>> 0;
}

/** How far a chart lies from the next smaller one, in halves of that; 0 when it left nothing out for it. */
const apart = (finer: Chart | null, c: Chart): number => (c.hole === 0 ? 0 : finer?.level !== c.level - 1 ? 9
    : gap(finer.middle, c.middle) / halfOf(finer.level));

/** Writes what the shaders are told of a chart, `k` its place among them and those before. */
function tell(r: Records, k: number, c: Chart | null, layer: number, shown: number, eye: Vec3): void {
    const { f32, u32 } = r;
    const at = k * r.words;
    f32[at + HALF!] = c ? halfOf(c.level) : 0;
    u32[at + ROOM!] = NOT_DUE;
    if (!c) return;
    for (let j = 0; j < 3; j++) {
        f32[at + RIGHT! + j] = c.right[j]!;
        f32[at + UP! + j] = c.up[j]!;
        f32[at + TOWARDS! + j] = c.towards[j]!;
        f32[at + OFFSET! + j] = eye[j]! - c.middle[j]!;
    }
    f32[at + TEXEL!] = 2 * halfOf(c.level) / (k % ALL < SUN ? SUN_SIZE : TOP_SIZE);
    u32[at + LIES!] = c.level | layer << 8;
    f32[at + SHOWN!] = shown;
    f32[at + HOLE!] = c.hole;
}

/** And what one from above is looked up with. `known`: the axes all of them share, against which one drawn before they last
 * changed leans a little. */
function lookedDown(r: Records, k: number, c: Chart | null, layer: number, eye: Vec3, known: typeof NOTHING): void {
    const { f32, u32 } = r;
    const at = k * r.words;
    u32[at + TOP_WORD!] = NO_TOP;
    if (!c) return;
    f32[at + EYE_ON!] = further(eye, c.middle, c.right);
    f32[at + EYE_ON! + 1] = further(eye, c.middle, c.up);
    f32[at + EYE_ON! + 2] = further(eye, c.middle, c.towards);
    const lean = (along_: Vec3): number => packed(dot(c.towards, along_) / MOST_LEAN, 11);
    u32[at + TOP_WORD!] = (c.level | layer << 5 | lean(known.tops_right) << 10 | lean(known.tops_up) << 21) >>> 0;
}

/** And what a chart of the sun is looked up with: worked out in full precision here, so a place on it is as good as its own numbers. */
function lookedUp(r: Records, k: number, c: Chart, layer: number, eye: Vec3, sun: Vec3, finer: Chart | null, then: Chart | null): void {
    const { f32, u32 } = r;
    const at = k * r.words;
    const s = 0.5 / halfOf(c.level);
    for (let j = 0; j < 3; j++) { f32[at + ROW_RIGHT! + j] = c.right[j]! * s; f32[at + ROW_UP! + j] = c.up[j]! * s; }
    f32[at + ROW_RIGHT! + 3] = further(eye, c.middle, c.right) * s + 0.5;
    f32[at + ROW_UP! + 3] = further(eye, c.middle, c.up) * s + 0.5;
    u32[at + ROW_DRIFT!] = driftOf(c, sun);
    u32[at + ROW_HOLDS!] = c.hole > 0 ? ballOf(c, finer, then) : 0;
    f32[at + ROW_HIGH!] = further(eye, c.middle, c.towards) * s + 0.5;
    u32[at + ROW_LAYER!] = layer;
}

export class Charts {
    /** What shade.wgsl binds, in its order. */
    readonly looks: (GPUBuffer | GPUTextureView | GPUSampler)[];
    /** And after the air's: what the charts of the sun are looked up with, `SunRow` in chart.wgsl. */
    readonly rows: GPUTextureView;
    /** Level of the smallest chart. */
    from = 0;
    /** Whether the charts from above are of any use from here. */
    sky = false;
    /** Splats drawn onto charts, and how many charts, in the last frame. Only for the checks. */
    readonly work: GPUBuffer;
    /** How many charts of each kind were drawn in this frame. */
    due = { sun: 0, top: 0 };

    private readonly gpu: Gpu;
    private readonly record = new Records(CHART, ON_HAND);
    /** The charts as they stood before this frame drew any: what a chart that is drawn later in the frame still holds. */
    private readonly prior = new Records(CHART, ON_HAND);
    private readonly row = new Records(ROW, 2 * SUN);
    private readonly rowsPicture: GPUTexture;
    private readonly uniform: GPUBuffer;
    private readonly before: GPUBuffer;
    private readonly textures: GPUTexture[];
    private readonly buffers: GPUBuffer[];
    private readonly heights: GPUBuffer;
    private batches: GPUBuffer | null = null;
    /** Lists of batches outgrown by a larger store: let go with the rest, as a frame on its way may still read one. */
    private readonly outgrown: GPUBuffer[] = [];
    private readonly rough: GPUBuffer;
    private readonly dueList: GPUBuffer;
    private readonly which: GPUBuffer[];
    private readonly smooth: GPUSampler;
    private readonly nearer: GPUSampler;
    private readonly charts: (Chart | null)[] = Array.from({ length: ALL }, () => null);
    /** Each chart as it was before it was last drawn, while the new one comes in. */
    private readonly was: (Chart | null)[] = Array.from({ length: ALL }, () => null);
    /** The layers in which the pictures of both lie, among those of their kind. A new one is drawn into a free layer: the ones
     * before were copied aside instead, a tenth of a millisecond a frame in flight and over two tenths in the slowest. */
    private readonly layer: number[] = Array.from({ length: ALL }, (_, i) => (i < SUN ? i : i - SUN));
    private readonly slot: number[] = Array.from({ length: ALL }, () => 0);
    /** For each place in `heights` the number of the last drawing there, 1 to 255 (`height_in`, chart.wgsl), and the places that
     * have run through all of them and must be wiped. */
    private readonly drawing = new Uint32Array(ROOMS.sun + ROOMS.top);
    private readonly worn = new Set<number>();
    /** How far each has come in, 0 to 1, and how much further it comes in each frame. */
    private readonly come: number[] = Array.from({ length: ALL }, () => 1);
    private readonly pace: number[] = Array.from({ length: ALL }, () => 1 / FADE);
    private readonly bornFade: boolean[] = Array.from({ length: ALL }, () => false);
    private steppedUp = false;
    /** The mean of the sun's last steps, a frame; all 0 when it stands still. And frames since its last. */
    private swing: Vec3 = [0, 0, 0];
    private paused = 0;
    /** How much the sun is being dragged, 0 to 1. It fades in and out: shadows are moved another way then (`caster`, sun.wgsl). */
    private quick = 0;
    /** The eye's last steps, evened out: metres a frame. */
    private course: Vec3 = [0, 0, 0];
    /** The level the smallest chart should have, by how many it rises a frame, and the frames until the one there is done with. */
    private wished: number | null = null;
    private rising = 0;
    private soon = Infinity;
    /** Frames in which neither the eye moved nor any ground was made. */
    private settled = 0;
    private readonly programs: ChartPrograms | null;
    private groups: { cut: GPUBindGroup; finish: GPUBindGroup; splat: GPUBindGroup; depth: GPUBindGroup; each: GPUBindGroup; spread: GPUBindGroup;
        fill: (k: number, above: number) => GPUBindGroup; skyline: (k: number) => GPUBindGroup; rooms: GPUTextureView[] } | null = null;
    private north: Vec3 = [1, 0, 0];
    private east: Vec3 = [1, 0, 0];
    private above: Vec3 = [0, 1, 0];
    private anchor: Vec3 = [0, 0, 0];
    private turn = 0;
    /** What the ground had made, and the frame in which that last changed. */
    private made = -1;
    private madeAt = -ARRIVING;
    /** What the shaders know of the charts without reading their records, a bit for each: the fields of Frame by these names. */
    known = { ...NOTHING };
    /** Added to how much every chart is needed: the checks have all of them drawn anew with it. */
    hurry = 0;
    private last: { eye: Vec3; sun: Vec3 } | null = null;
    private dueNow: { sun: number[]; top: number[] } = { sun: [], top: [] };
    /** The charts before this frame drew any, and where they lay. */
    private readonly earlier: (Chart | null)[] = Array.from({ length: ALL }, () => null);
    private readonly lay: number[] = Array.from({ length: ALL }, () => 0);
    private readonly dueWords = new Uint32Array(8);
    private readonly taken = new Uint8Array(ALL + KEPT.sun);

    /** Without programs it makes empty ones, for scenes in plain light. */
    constructor(gpu: Gpu, programs: ChartPrograms | null) {
        const { device } = gpu;
        this.gpu = gpu;
        this.programs = programs;
        const real = programs !== null;
        const { STORAGE, COPY_DST, COPY_SRC, INDIRECT, UNIFORM } = GPUBufferUsage;
        const { STORAGE_BINDING, TEXTURE_BINDING, RENDER_ATTACHMENT, COPY_DST: INTO } = GPUTextureUsage;
        const own = (label: string, size: number, usage: number): GPUBuffer => device.createBuffer({ label, size, usage });
        const picture = (label: string, size: number, layers: number, format: GPUTextureFormat, usage: number): GPUTexture => device.createTexture({
            label, size: real ? [size, size, layers] : [1, 1, 1], format, usage: usage | TEXTURE_BINDING,
        });
        const some = (bytes: number): number => (real ? bytes : 256);
        this.uniform = own('charts', this.record.bytes.byteLength, UNIFORM | COPY_DST);
        this.before = own('charts before', this.record.bytes.byteLength, UNIFORM | COPY_DST);
        this.heights = own('chart heights', some((ROOMS.sun * SUN_SIZE ** 2 + ROOMS.top * TOP_SIZE ** 2) * 4), STORAGE | COPY_DST);
        this.rough = own('chart tiles', some(ROOMS.sun * (SUN_SIZE / TILE) ** 2 * 4), STORAGE);
        this.work = own('chart work', WORK_BYTES, STORAGE | INDIRECT | COPY_DST | COPY_SRC);
        this.dueList = own('charts due', 32, STORAGE | COPY_DST);
        this.which = Array.from({ length: TOP }, () => own('chart level', 16, UNIFORM | COPY_DST));
        this.buffers = [this.uniform, this.before, this.heights, this.rough, this.work, this.dueList, ...this.which];
        // A few more layers than charts: they hold the ones going out, while new ones come in.
        const depths = picture('sun charts', SUN_SIZE, SUN + KEPT.sun, 'depth16unorm', RENDER_ATTACHMENT);
        const tiles = picture('sun tiles', SUN_SIZE / TILE, SUN + KEPT.sun, 'rg32float', STORAGE_BINDING);
        const tops = picture('mean heights', TOP_SIZE, TOP + KEPT.top, 'rgba16float', STORAGE_BINDING);
        const skylines = picture('skylines', TOP_SIZE, 2 * (TOP + KEPT.top), 'rgba8unorm', STORAGE_BINDING);
        this.rowsPicture = device.createTexture({ label: 'sun chart rows', size: [3, 2 * SUN], format: 'rgba32uint', usage: TEXTURE_BINDING | INTO });
        this.rows = this.rowsPicture.createView();
        this.textures = [depths, tiles, tops, skylines, this.rowsPicture];
        this.smooth = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
        this.nearer = device.createSampler({ magFilter: 'linear', minFilter: 'linear', compare: 'less' });
        const all = (t: GPUTexture): GPUTextureView => t.createView({ dimension: '2d-array' });
        this.looks = [this.uniform, all(depths), all(tiles), all(tops), all(skylines), this.smooth, this.nearer];
    }

    attach(scene: Scene, frame: GPUBuffer): void {
        const { gpu, programs: p, uniform, work, heights, rough, dueList } = this;
        if (!p || !scene.ground) throw new Error('charts need a ground and their programs');
        // Every brick the charts of a frame take must find a place in this list: one that does not is left out of its
        // chart, and its shadow is missing until the chart is drawn again. Twelve charts in one frame, as while the sun
        // is dragged or all are drawn anew, asked for 400,000 to 880,000 batches with a full store, at 1440 and 2160 lines,
        // and a list of 524,288 left out other bricks in every frame: shadows flashed, and charts drawn twice in a row
        // with nothing changed disagreed on 1 % of points. So the list holds a batch for every chunk the store holds,
        // twice the most seen.
        const wanted = Math.max(FEWEST_BATCHES, scene.chunkCount) * 8;
        if (!this.batches || this.batches.size < wanted) {
            if (this.batches) this.outgrown.push(this.batches);
            this.batches = gpu.device.createBuffer({ label: 'chart batches', size: wanted, usage: GPUBufferUsage.STORAGE });
        }
        const { batches } = this;
        const { nodes } = scene.ground;
        const [depths, tiles, tops, skylines] = this.textures as [GPUTexture, GPUTexture, GPUTexture, GPUTexture];
        const each = (t: GPUTexture, layers: number, at_once = 1): GPUTextureView[] => Array.from({ length: layers / at_once }, (_, k) =>
            t.createView({ dimension: at_once === 1 ? '2d' : '2d-array', baseArrayLayer: k * at_once, arrayLayerCount: at_once }));
        const top = each(tops, TOP + KEPT.top), pair = each(skylines, 2 * (TOP + KEPT.top), 2);
        const all = (t: GPUTexture): GPUTextureView => t.createView({ dimension: '2d-array' });
        const depthsAll = all(depths), tilesAll = all(tiles);
        // The layer of the chart from above beside one, a level down or up, if there is any.
        const beside = (k: number, by: number): number => this.layer[SUN + (k + by + TOP) % TOP]!;
        this.groups = {
            cut: bind(gpu, p.cut, frame, scene.pages, nodes, scene.table, uniform, batches, work),
            finish: bind(gpu, p.finish, null, null, null, null, null, batches, work),
            splat: bind(gpu, p.splat, frame, scene.pages, nodes, batches, work, scene.place, scene.look, uniform, heights),
            depth: bind(gpu, p.depth, uniform, heights),
            each: bind(gpu, p.each, uniform, null, rough, null, dueList, depthsAll, gpu.device.createSampler()),
            spread: bind(gpu, p.spread, uniform, null, rough, tilesAll, dueList),
            // Each time anew: which layers they are changes with every drawing. `above`: where the next coarser one lay before.
            fill: (k, above) => bind(gpu, p.fill, frame, uniform, heights, this.which[k]!, top[beside(k, -1)]!, top[beside(k, 0)]!,
                null, null, top[above]!, null, this.smooth, depthsAll, tilesAll, this.nearer, this.before, this.rows),
            skyline: (k) => bind(gpu, p.skyline, frame, uniform, null, this.which[k]!, null, null,
                top[beside(k, 0)]!, pair[beside(k, 1)]!, top[beside(k, 1)]!, pair[beside(k, 0)]!, this.smooth),
            rooms: each(depths, SUN + KEPT.sun),
        };
    }

    /** All charts are of another world now. */
    forget(): void { this.charts.fill(null); this.was.fill(null); this.bornFade.fill(false); this.groups = null; }

    /** Mark all charts stale so they redraw cleanly with updated props without detaching bind groups. */
    invalidate(): void { this.charts.fill(null); this.was.fill(null); this.bornFade.fill(false); }

    /** Chooses the charts of this frame. `deep`: how far the nearest ground is, metres. `made`: bricks the ground has made. */
    plan(eye: Vec3, sun: Vec3, deep: number, made = 0): void {
        this.turn++;
        // Ground that is still being made changes the charts as much as a moving eye: with the eye in one place and turning,
        // new stones beyond the kept ring may still be made. Turning alone without new bricks changes no chart.
        if (made !== this.made) { this.made = made; this.madeAt = this.turn; }
        /** Metres the eye has come since the frame before. */
        const went = this.last ? along(eye, 1, this.last.eye, -1) : [0, 0, 0] as Vec3;
        const stride = Math.hypot(...went);
        this.course = this.hurry > 0 ? [0, 0, 0] : along(this.course, 0.75, went, 0.25);
        const step = this.last ? along(sun, 1, this.last.sun, -1) : [0, 0, 0] as Vec3;
        const jumped = Math.hypot(...step);
        this.paused = jumped > 0 ? 0 : this.paused + 1;
        this.swing = this.paused > PAUSE || jumped > 0.05 || this.hurry > 0 ? [0, 0, 0] : along(this.swing, 0.75, step, 0.25);
        this.settled = stride === 0 && this.turn - this.madeAt >= ARRIVING ? this.settled + 1 : 0;
        this.last = { eye: [...eye], sun: [...sun] };
        // All the way in when next to nothing is missing: the shaders see a share as 32 bits, where that is 1 already.
        for (let i = 0; i < ALL; i++) { const c = this.come[i]! + this.pace[i]!; this.come[i] = c > 0.999 ? 1 : c; }
        // The smallest chart reaches about twice as far as the nearest ground. Near rock that distance changes all the time,
        // and every change of the smallest chart changes the shadows close by: so it changes only when it is a whole level off.
        const wish = Math.log2(Math.max(deep, 1e-3) / FIRST_HALF) + 1;
        this.rising = this.hurry > 0 || this.wished === null ? 0 : 0.5 * this.rising + 0.5 * (wish - this.wished);
        this.wished = wish;
        const was = this.from;
        const off = wish - this.from;
        const next = (this.from + 1) % SUN;
        // Out of the smallest one's reach the ground needs it no more. Then the next one fills its middle, and is drawn anew for it:
        // best when it has just come in.
        const ripe = off > RIPE && this.charts[next]?.level === this.from + 1 && this.shown(next) >= 1;
        if (off < -1.1 || off > OUTGROWN || ripe) {
            const target = Math.max(0, Math.min(HIGHEST - 4, Math.round(wish)));
            // One level a frame while flying in or out, so fine charts fade in and out over `FADE` frames instead of
            // popping whole rings of shadows on or off in a single frame, and each new top chart finds its roof ready.
            const ready = this.hurry === 0 && Math.abs(target - was) <= 16 && this.charts.some(Boolean);
            this.from = ready ? was + Math.sign(target - was) : target;
        }
        this.steppedUp = this.from > was;
        this.soon = this.rising > 0 ? (OUTGROWN - (wish - this.from)) / this.rising : Infinity;
        // When the smallest chart grows, the old sun chart retires over `FADE` frames while the next sun and top charts
        // redraw their middles at once (keeping their previous layers to cross-fade from).
        if (this.steppedUp && this.from - was === 1 && was + SUN > HIGHEST) {
            const ret = was % SUN;
            const old = this.charts[ret];
            const room = this.freeSlot(0, SUN);
            // With the drawing before, unless the last one is nearly in: drawn lower down, it holds more of the ground.
            if (this.was[ret]?.level === was && this.shown(ret) < KEPT_BEFORE && this.hurry === 0) this.bornFade[ret] = false;
            else if (old && old.level === was && this.hurry === 0 && room >= 0) {
                this.was[ret] = old;
                this.slot[ret] = this.layer[ret]!;
                this.layer[ret] = room;     // for the one that will take its place
                this.come[ret] = 1 / FADE;
                this.pace[ret] = 1 / FADE;
                this.bornFade[ret] = false;
            }
            this.charts[ret] = null;
        }
        this.sky = deep < 80000;

        // The grid is counted from a point close by. Counted from the middle of the world it would slide along with the
        // eye, and race through the ground whenever the sun moves: light trembled on every edge.
        if (Math.hypot(...along(eye, 1, this.anchor, -1)) > ANCHORED) {
            this.anchor = [...eye];
            this.above = unit(eye);
        }
        // The axes of a chart follow the sun, or the eye round the world, without ever flipping over.
        this.north = unit(along(this.north, 1, sun, -dot(this.north, sun)));
        const up = this.above;
        this.east = unit(along(this.east, 1, up, -dot(this.east, up)));
        for (let i = 0; i < ALL; i++) { this.earlier[i] = this.charts[i]!; this.lay[i] = this.layer[i]!; }
        // Each drawing cuts the edges of shadows into other texels. Drawn anew every 0.0012 radians, 16 frames of a day that runs,
        // they swayed to and fro six times as far as they went. So while the sun moves its charts are drawn for a place ahead of it,
        // serve until it has gone as far beyond, shadows moved on them all the while, and come in slowly.
        const turning = Math.hypot(...this.swing);
        const quick = Math.max(0, Math.min(1, (turning - DRAGGED[0]!) / (DRAGGED[1]! - DRAGGED[0]!)));
        this.quick = Math.max(this.quick - 1 / 32, Math.min(this.quick + 1 / 8, quick));
        const lead = Math.max(AHEAD * (1 + this.quick), Math.min(FURTHEST, 1.5 * turning));
        const later = turning > 0 ? unit(along(sun, 1, this.swing, lead / turning)) : sun;
        const suns = this.pick(0, SUN, eye, later, unit(along(this.north, 1, later, -dot(this.north, later))), sun, ROOMS.sun, USUAL.sun, 0, stride);
        const tops = this.sky ? this.pick(SUN, TOP, eye, up, this.east, sun, ROOMS.top, USUAL.top, suns.length, stride) : [];
        this.dueNow = { sun: suns, top: tops };
        this.due = { sun: suns.length, top: tops.length };

        const { record: r, prior, row } = this;
        const known = { ...NOTHING, sun_quick: this.quick, tops_right: this.east, tops_up: cross(up, this.east), tops_towards: up };
        for (let i = 0; i < ALL; i++) {
            const count = i < SUN ? SUN : TOP;
            const now = this.charts[i]!, before = this.was[i]!;
            const shown = this.shown(i);
            const there = now !== null && now.level >= this.from && now.level < this.from + count;
            // The one before, while the new one comes in, or while a small one of the sun's that is done with goes out.
            const same = before !== null && now?.level === before.level;
            const retiring = i < SUN && before !== null && !same && before.level < this.from;
            const on = before !== null && shown < 1 && ((same && before.level >= this.from && before.level < this.from + count) || retiring) && (i < SUN || this.sky);
            tell(r, i, there && (i < SUN || this.sky) ? now : null, this.layer[i]!, shown, eye);
            tell(r, ALL + i, on ? before : null, this.slot[i]!, retiring ? 1 - shown : 1, eye);
            if (i >= SUN) {
                lookedDown(r, i, there && this.sky ? now : null, this.layer[i]!, eye, known);
                lookedDown(r, ALL + i, on ? before : null, this.slot[i]!, eye, known);
                const bit = 1 << (i - SUN);
                if (shown < 1) known.tops_new |= bit;
                if (there && this.sky && gap(eye, now.middle) < 0.2 * halfOf(now.level)) known.tops_sure |= bit;
                continue;
            }
            const bit = 1 << i;
            // The next smaller one, as it is and as it was before the new ones came in.
            const j = (i + SUN - 1) % SUN;
            const finer = this.charts[j]!;
            const then = this.shown(j) >= 1 ? finer : this.was[j] !== null ? this.was[j]! : this.bornFade[j] ? null : finer;
            if (there) {
                known.suns_held |= bit;
                if (now.hole > 0) known.suns_hollow |= bit;
                lookedUp(row, i, now, this.layer[i]!, eye, sun, finer, then);
            }
            if (on) {
                known.suns_two |= bit;
                if (before.hole > 0) known.suns_were_hollow |= bit;
                if (retiring) { known.suns_gone |= bit; known.suns_held |= bit; }
                lookedUp(row, SUN + i, before, this.slot[i]!, eye, sun, finer, then);
            }
            if (on || shown < 1) known.suns_new |= bit;
            const off = Math.max(there ? apart(finer, now) : 0, on ? apart(then, before) : there && shown >= 1 ? apart(then, now) : 0);
            if (off > APART) known.suns_apart |= bit;
            if (off > HOLDS) known.suns_apart |= NOT_HELD;
        }
        for (const i of suns) known.suns_due |= 1 << i;
        for (const i of tops) known.tops_due |= 1 << (i - SUN);
        this.known = known;
        const { queue } = this.gpu.device;
        // Each chart from above that is drawn asks what the next larger one held before this frame.
        if (tops.length > 0) {
            prior.u32.set(r.u32);
            for (const i of tops) {
                const c = this.earlier[i]!;
                tell(prior, i, c !== null && c.level >= this.from && c.level < this.from + TOP ? c : null, this.lay[i]!, 1, eye);
                this.dueWords.fill(0);
                this.dueWords[0] = this.charts[i]!.level;
                queue.writeBuffer(this.which[i - SUN]!, 0, this.dueWords, 0, 4);
            }
            queue.writeBuffer(this.before, 0, prior.bytes);
        }
        if (suns.length > 0) {
            suns.forEach((i, k) => { this.dueWords[k] = i; });
            queue.writeBuffer(this.dueList, 0, this.dueWords);
        }
        const place = (k: number): number => {
            this.drawing[k]!++;
            if (this.drawing[k]! > 255) { this.drawing[k] = 1; this.worn.add(k); }
            return placeOf(k) + this.drawing[k]!;
        };
        suns.forEach((i, k) => { r.u32[i * r.words + ROOM!] = place(k); });
        tops.forEach((i, k) => { r.u32[i * r.words + ROOM!] = place(ROOMS.sun + k); });
        queue.writeBuffer(this.uniform, 0, r.bytes);
        queue.writeTexture({ texture: this.rowsPicture }, row.bytes, { bytesPerRow: 48 }, [3, 2 * SUN]);
    }

    /** The charts that need it most: missing ones, then those whose eye or sun has moved furthest, then the oldest. Beyond the
     * `usual` number only those that press. */
    private pick(first: number, count: number, eye: Vec3, towards: Vec3, right: Vec3, sun: Vec3, most: number, usual: number, already: number, stride: number): number[] {
        const turning = Math.hypot(...this.swing);
        const wants: { i: number; level: number; need: number; pressing: number; must: boolean }[] = [];
        let hadAny = false;
        for (let i = first; i < first + count; i++) hadAny ||= this.charts[i] !== null;
        for (let level = this.from; level < this.from + count && level <= HIGHEST; level++) {
            const i = first + level % count;
            const c = this.charts[i];
            const half = halfOf(level);
            let need = 1000 - level;
            let pressing = need;
            let must = true;
            if (c && c.level === level) {
                const went = gap(eye, c.at) / half;
                const sunTurned = gap(sun, c.sun);
                const fillHole = this.steppedUp && level === this.from;
                const turned = first > 0 ? sunTurned / 0.0018 : turning > 0 ? (further(sun, c.sun, this.swing) > 0 ? sunTurned / (PAST * (1 + this.quick)) : 0)
                    : sunTurned > SNAP ? sunTurned / REST : Math.min(sunTurned / REST, 1.1);
                pressing = fillHole ? 500 : strayed(c, eye) / half * 10 + turned;
                // Not while it comes in, unless the sun, a fast-moving eye (`went >= 0.18`, inside `OVERLAP = 0.55`), or a
                // newly retired inner chart (`fillHole`) needs its middle filled at once.
                const shown = this.shown(i);
                // The smallest of an eye that climbs fast would be done with before a new drawing had come in: it stays where it is.
                if (!fillHole && level === this.from && this.soon < FADE && turned < 1.7 && went < LEFT && this.hurry === 0) continue;
                if (!fillHole && shown < 1 && turned < 1.7 && went < TOO_FAR && this.hurry === 0) {
                    // One that comes in slowly comes in the rest of the way as fast as any other, from where it is: faster, and the
                    // light of the sky jumped while walking.
                    if (pressing >= 0.25 || this.steppedUp) this.pace[i] = Math.max(this.pace[i]!, (1 - shown) / FADE);
                    // And has come in when the eye will have gone too far for it. Drawn anew before that, the one going out was
                    // dropped with most of its share still showing: zooming out fast, shadows jumped by up to nine tenths.
                    if (stride > 0) this.pace[i] = Math.max(this.pace[i]!, (1 - shown) / Math.max(1, (TOO_FAR * half - past(c, eye, this.course)) / stride));
                    continue;
                }
                // By age only now and then: all that changes by age is the ground, as new detail comes, and a chart drawn
                // anew is looked up twice while it comes in. While new bricks are arriving, near sun charts spend the age
                // turns close by so stone shadows grow in with their stones; otherwise every ring gets an even turn. Half as often
                // while the eye moves: every 14 frames, and 16 to come in, the six nearest were looked up twice in the whole flight.
                const ring = level - this.from;
                const arriving = this.turn - this.madeAt < ARRIVING;
                const span = first === 0 && arriving ? (ring > 9 ? 80 : (ring < 6 ? 14 : 28) * (stride > 0 ? 2 : 1)) : AGED * count / usual;
                const aged = (this.turn - c.turn) * (1 + this.hurry) / (this.settled > STILL ? 200 : span);
                need = (this.hurry > 0 ? aged : Math.min(aged, 2)) + pressing;
                // Not by age: after a long stand all are old at once, and the first step had six and four of them drawn.
                must = fillHole || went > MUST;
            }
            if (need >= 0.99) wants.push({ i, level, need, pressing, must });
        }
        wants.sort((a, b) => b.need - a.need);
        // Each chart is twice as wide as the one before, so in even flight many fall due in the same frame: six and four at once
        // cost 3 ms that the frames round it did not, and a few frames later they are as good. So after the neediest one each has
        // to press harder than the one before it, until it must: none lies further off than it did when all of them were
        // drawn as soon as the third one pressed.
        // And one from above waits after two of the sun's, until it is late: three came in every fifth frame of a calm flight,
        // and none in the next. The sun's do not wait for each other: 12 to 15 points in the low flight's shade flashed then.
        if (wants.length === 0 || (already > 1 && wants[0]!.need < LATE && this.hurry === 0)) return [];
        const chosen = wants.splice(0, 1);
        let bar = usual > 1 ? 1 : 1.2;
        for (const w of [...wants].sort((a, b) => b.pressing - a.pressing)) {
            if (chosen.length === most) break;
            if (!w.must && this.hurry === 0) {
                if (w.pressing < bar) continue;
                bar += 0.2;
            }
            chosen.push(w);
        }
        for (const w of wants) if (chosen.length < usual && !chosen.includes(w)) chosen.push(w);
        // From above, finer ones first: each fills its middle from the next finer.
        chosen.sort((a, b) => a.level - b.level);
        const up = cross(towards, right);
        const drawn: number[] = [];
        for (const { i, level, pressing } of chosen) {
            const old = this.charts[i];
            const sunTurned = old ? gap(sun, old.sun) : 0;
            const room = this.freeSlot(first, count);
            // Drawn again though little of the last drawing shows yet: the one going out stays, and the new one takes the place of
            // the last.
            const before = this.was[i];
            const goesOn = before !== null && old?.level === before.level && this.shown(i) < (old.level < this.from ? KEPT_BEFORE : 0.5)
                && (old.level === level || old.level < this.from) && this.hurry === 0
                && gap(sun, before.sun) < SNAP;
            // Unless the eye has gone too far for it, it waits for a layer to come in from: shown at once, a stone's shadow came all
            // at once.
            const waits = first === 0 && turning > 0 ? pressing < 1.8 && gap(eye, old?.at ?? eye) < MUST * halfOf(level)
                : pressing < 0.9 && sunTurned < 1e-4;
            if (room < 0 && waits && !goesOn && old?.level === level && this.hurry === 0) continue;
            drawn.push(i);
            const texel = 2 * halfOf(level) / (first === 0 ? SUN_SIZE : TOP_SIZE);
            // Laid a little ahead of an eye that flies, a chart serves half as long again. Not up into the air: the ground is what it holds.
            const top = unit(eye);
            const ahead = along(this.course, 1, top, -Math.max(0, dot(this.course, top)));
            const pace = Math.hypot(...ahead);
            const at = along(eye, 1, ahead, pace > 0 ? Math.min(SOON, EARLY * halfOf(level) / pace) : 0);
            // On a grid that is fixed to the world: the eye may move, the texels do not.
            const snap = (axis: Vec3): number => { const a = further(at, this.anchor, axis); return Math.round(a / texel) * texel - a; };
            const middle = along(along(along(at, 1, right, snap(right)), 1, up, snap(up)), 1, towards, snap(towards));
            // The one before comes along, unless the sun has gone so far since that its light lies elsewhere. The checks
            // that have all drawn anew at once want them as they are.
            // And only while a layer is free to keep it in; else the new one shows at once, as when flying fast.
            if (!goesOn) {
                this.was[i] = old && (old.level === level || (first === 0 && old.level < this.from)) && sunTurned < SNAP && this.hurry === 0 && room >= 0 ? old : null;
                if (this.was[i]) { this.slot[i] = this.layer[i]!; this.layer[i] = room; }
                this.bornFade[i] = this.was[i] === null && (!old || old.level > level) && hadAny && this.hurry === 0;
                // Drawn before movement demands it, only new ground has changed: a stone that came since grows its shadow, rather
                // than throwing all of it in a few frames. While layers are left over for what the eye or the sun needs.
                const frames = first === 0 && turning > 0 ? Math.max(1, Math.min(LONG, Math.round(0.75 * (AHEAD + PAST) * (1 + this.quick) / turning)))
                    : first === 0 && pressing < 0.9 && !this.bornFade[i] && sunTurned < 1e-4 && this.freeSlots(first, count) > SPARE ? SLOW : FADE;
                this.pace[i] = 1 / frames;
                this.come[i] = this.pace[i]!;
            }
            const fIdx = first + (level - 1) % count;
            const finer = level > this.from ? this.charts[fIdx] : null;
            const hole = finer !== null && finer.level === level - 1 && (!this.bornFade[fIdx] || this.shown(fIdx) >= 1) ? 1 : 0;
            this.charts[i] = { level, hole, middle, at, eye: [...eye], right: [...right], up, towards: [...towards], sun: first === 0 ? [...towards] : [...sun], turn: this.turn };
        }
        return drawn;
    }

    /** A layer in which no chart of this kind lies, nor one that is still going out, or -1. */
    private freeSlot(first: number, count: number): number {
        const kept = first === 0 ? KEPT.sun : KEPT.top;
        this.taken.fill(0);
        for (let i = first; i < first + count; i++) {
            this.taken[this.layer[i]!] = 1;
            if (this.was[i] !== null && this.shown(i) < 1) this.taken[this.slot[i]!] = 1;
        }
        for (let room = 0; room < count + kept; room++) if (this.taken[room] === 0) return room;
        return -1;
    }

    /** How many such layers there are. */
    private freeSlots(first: number, count: number): number {
        const kept = first === 0 ? KEPT.sun : KEPT.top;
        let free = kept;
        for (let i = first; i < first + count; i++) if (this.was[i] !== null && this.shown(i) < 1) free--;
        return free;
    }

    /** How far a chart has come in, 0 to 1. */
    private shown(k: number): number {
        return this.was[k] || this.bornFade[k] ? this.come[k]! : 1;
    }

    draw(encoder: GPUCommandEncoder, pages: number, named: (label: string) => GPUComputePassDescriptor, props?: PropRenderer, instanced?: InstancedPropRenderer): void {
        const { programs: p, groups: g, dueNow: due } = this;
        if (!p || !g || due.sun.length + due.top.length === 0) return;
        encoder.clearBuffer(this.work);
        for (const k of this.worn) encoder.clearBuffer(this.heights, placeOf(k) * 4, (k < ROOMS.sun ? SUN_SIZE : TOP_SIZE) ** 2 * 4);
        this.worn.clear();
        const run = (pass: GPUComputePassEncoder, program: GPUComputePipeline, group: GPUBindGroup, x: number, y = 1, z = 1): void => {
            pass.setPipeline(program);
            pass.setBindGroup(0, group);
            pass.dispatchWorkgroups(x, y, z);
        };
        const cut = encoder.beginComputePass(named('charts'));
        run(cut, p.cut, g.cut, Math.ceil(pages / 64));
        run(cut, p.finish, g.finish, 1);
        cut.setPipeline(p.splat);
        cut.setBindGroup(0, g.splat);
        cut.dispatchWorkgroupsIndirect(this.work, 0);
        cut.end();
        if (due.sun.length > 0 && (props?.hasShadowCasters() || instanced?.hasShadowCasters())) {
            for (const i of due.sun) {
                const depthRoom = g.rooms[this.layer[i]!]!;
                if (props?.hasShadowCasters()) props.drawShadowIntoChart(encoder, i, this.uniform, this.heights, depthRoom);
                if (instanced?.hasShadowCasters()) instanced.drawShadowIntoChart(encoder, i, this.uniform, this.heights, depthRoom);
            }
        }
        due.sun.forEach((i) => {
            const pass = encoder.beginRenderPass({
                ...named('charts') as object, colorAttachments: [],
                depthStencilAttachment: { view: g.rooms[this.layer[i]!]!, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
            });
            pass.setPipeline(p.depth);
            pass.setBindGroup(0, g.depth);
            pass.draw(3, 1, 0, i);
            pass.end();
        });
        const rest = encoder.beginComputePass(named('charts'));
        if (due.sun.length > 0) {
            const across = SUN_SIZE / TILE / 8;
            run(rest, p.each, g.each, across, across, due.sun.length);
            run(rest, p.spread, g.spread, across, across, due.sun.length);
        }
        // Each fills its middle from the next finer, and takes its far skyline from the next coarser. So all are filled from
        // fine to coarse first, and then the skylines are drawn from coarse to fine.
        for (const i of due.top) run(rest, p.fill, g.fill(i - SUN, this.lay[SUN + (i - SUN + 1) % TOP]!), TOP_SIZE / 8, TOP_SIZE / 8);
        for (const i of [...due.top].reverse()) run(rest, p.skyline, g.skyline(i - SUN), TOP_SIZE / 8, TOP_SIZE / 8);
        rest.end();
    }

    destroy(): void {
        for (const thing of [...this.textures, ...this.buffers, ...this.outgrown]) thing.destroy();
        this.batches?.destroy();
    }
}
