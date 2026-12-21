/**
 * WHY: decides when each chart is drawn anew, and draws it. A chart is the ground as seen by the sun, or from
 * straight above: see src/shaders/chart.wgsl. Only a few are drawn in a frame, the ones that need it most, so the
 * cost is the same whether the sun stands still or is dragged across the sky.
 */
import type { Vec3 } from '../camera.ts';
import type { Scene } from '../scene/scene.ts';
import type { Gpu } from './device.ts';
import { Records, structLayout } from './layout.ts';
import { bind, computeProgram, shaderModule, shaderText } from './programs.ts';
import type { InstancedPropRenderer } from './instancedProps.ts';
import type { PropRenderer } from './props.ts';

const text = shaderText('chart');
const constant = (name: string): number => Number(new RegExp(`const ${name}\\s*=\\s*([\\d.]+)`).exec(text)![1]);
const SUN = constant('SUN_CHARTS'), TOP = constant('TOP_CHARTS'), ALL = constant('ALL_CHARTS'), ON_HAND = constant('ON_HAND');
const SUN_SIZE = constant('SUN_SIZE'), TOP_SIZE = constant('TOP_SIZE'), TILE = constant('TILE');
const KEPT = { sun: constant('SUN_KEPT'), top: constant('TOP_KEPT') };
const FIRST_HALF = constant('FIRST_HALF');
const HIGHEST = 26;                 // level of a chart that holds the whole world, seen from far out
const NOT_DUE = 0xffffffff;
const ROOMS = { sun: 6, top: 4 };   // charts drawn in one frame, at most: all of the sun's in a few frames while it is dragged
const USUAL = { sun: 2, top: 1 };
const FEWEST_BATCHES = 1 << 19;     // room in the list of what the charts of one frame draw, at the least: see `attach`
const WORK_BYTES = 32;
const ANCHORED = 5000;              // metres the eye may go before the grid is counted from a new point
const STILL = 240;                  // frames without any change, after which charts are drawn anew only now and then
const FADE = 8;                     // frames over which a chart drawn anew comes in from the one before
const AGED = 3;                     // a chart is drawn anew by age once in this many rounds of all of them
const SNAP = 0.0045;                // radians: a sun turned further than this since the one before shows the new one at once
const SLOW = 16;                    // frames over which one drawn by age alone comes in: all that changes then is new ground
const SPARE = 4;                    // layers kept free for charts the eye or the sun needs, while others come in slowly
const ARRIVING = 30;                // frames after the ground last made something in which it still counts as changing

const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const along = (a: Vec3, s: number, b: Vec3, t: number): Vec3 => [a[0] * s + b[0] * t, a[1] * s + b[1] * t, a[2] * s + b[2] * t];
const unit = (a: Vec3): Vec3 => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

interface Chart { level: number; hole: number; middle: Vec3; eye: Vec3; right: Vec3; up: Vec3; towards: Vec3; sun: Vec3; turn: number }
interface Programs {
    cut: GPUComputePipeline; finish: GPUComputePipeline; splat: GPUComputePipeline;
    depth: GPURenderPipeline; each: GPUComputePipeline; spread: GPUComputePipeline;
    fill: GPUComputePipeline; skyline: GPUComputePipeline;
}

export class Charts {
    /** What shade.wgsl binds, in its order. */
    readonly looks: (GPUBuffer | GPUTextureView | GPUSampler)[];
    /** Level of the smallest chart. */
    from = 0;
    /** Whether the charts from above are of any use from here. */
    sky = false;
    /** Splats drawn onto charts, and how many charts, in the last frame. Only for the checks. */
    readonly work: GPUBuffer;
    /** How many charts of each kind were drawn in this frame. */
    due = { sun: 0, top: 0 };

    private readonly gpu: Gpu;
    private readonly record = new Records(structLayout(text, 'Chart'), ON_HAND);
    /** The charts as they stood before this frame drew any: what a chart that is drawn later in the frame still holds. */
    private readonly prior = new Records(structLayout(text, 'Chart'), ON_HAND);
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
    /** Each chart as it was before it was last drawn, while the new one comes in; the frame it was drawn; and the layer, among
     * those after the charts of its kind, that keeps the one before. */
    private readonly was: (Chart | null)[] = Array.from({ length: ALL }, () => null);
    private readonly drawnAt: number[] = Array.from({ length: ALL }, () => -FADE);
    private readonly slot: number[] = Array.from({ length: ALL }, () => 0);
    /** Frames over which each comes in, and whether that has been cut short already. */
    private readonly fadeOf: number[] = Array.from({ length: ALL }, () => FADE);
    private readonly rushed: boolean[] = Array.from({ length: ALL }, () => false);
    private readonly bornFade: boolean[] = Array.from({ length: ALL }, () => false);
    private readonly retiringSun: number[] = [];
    private steppedUp = false;
    private programs: Programs | null = null;
    private groups: { cut: GPUBindGroup; finish: GPUBindGroup; splat: GPUBindGroup; depth: GPUBindGroup; each: GPUBindGroup; spread: GPUBindGroup;
        fill: GPUBindGroup[]; skyline: GPUBindGroup[]; rooms: GPUTextureView[] } | null = null;
    private north: Vec3 = [1, 0, 0];
    private east: Vec3 = [1, 0, 0];
    private above: Vec3 = [0, 1, 0];
    private anchor: Vec3 = [0, 0, 0];
    private turn = 0;
    private still = 0;
    /** What the ground had made, and the frame in which that last changed. */
    private made = -1;
    private madeAt = -ARRIVING;
    /** Added to how much every chart is needed: the checks have all of them drawn anew with it. */
    hurry = 0;
    private last: { eye: Vec3; sun: Vec3 } | null = null;
    private dueNow: { sun: number[]; top: number[] } = { sun: [], top: [] };

    /** `real`: false makes empty ones, for scenes in plain light. */
    constructor(gpu: Gpu, real: boolean) {
        const { device } = gpu;
        this.gpu = gpu;
        const { STORAGE, COPY_DST, COPY_SRC, INDIRECT, UNIFORM } = GPUBufferUsage;
        const { STORAGE_BINDING, TEXTURE_BINDING, RENDER_ATTACHMENT, COPY_SRC: FROM, COPY_DST: INTO } = GPUTextureUsage;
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
        // A few more layers than charts: they keep the ones going out, while new ones come in.
        const depths = picture('sun charts', SUN_SIZE, SUN + KEPT.sun, 'depth16unorm', RENDER_ATTACHMENT | FROM | INTO);
        const tiles = picture('sun tiles', SUN_SIZE / TILE, SUN + KEPT.sun, 'rg32float', STORAGE_BINDING | FROM | INTO);
        const tops = picture('mean heights', TOP_SIZE, TOP + KEPT.top, 'rgba16float', STORAGE_BINDING | FROM | INTO);
        const skylines = picture('skylines', TOP_SIZE, 2 * (TOP + KEPT.top), 'rgba8unorm', STORAGE_BINDING | FROM | INTO);
        this.textures = [depths, tiles, tops, skylines];
        this.smooth = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
        this.nearer = device.createSampler({ magFilter: 'linear', minFilter: 'linear', compare: 'less' });
        const all = (t: GPUTexture): GPUTextureView => t.createView({ dimension: '2d-array' });
        this.looks = [this.uniform, all(depths), all(tiles), all(tops), all(skylines), this.smooth, this.nearer];
    }

    async load(): Promise<void> {
        const { gpu } = this;
        const module = await shaderModule(gpu, 'chart-sun');
        const depth = gpu.device.createRenderPipelineAsync({
            label: 'chart depth', layout: 'auto', vertex: { module, entryPoint: 'corner' }, fragment: { module, entryPoint: 'depth', targets: [] },
            depthStencil: { format: 'depth16unorm', depthWriteEnabled: true, depthCompare: 'always' },
        });
        const [cut, finish, splat, depth_, each, spread, fill, skyline] = await Promise.all([
            computeProgram(gpu, 'chart-cut'), computeProgram(gpu, 'chart-cut', { entry: 'finish' }), computeProgram(gpu, 'chart-splat'), depth,
            computeProgram(gpu, 'chart-sun', { entry: 'each' }), computeProgram(gpu, 'chart-sun', { entry: 'spread' }),
            computeProgram(gpu, 'chart-top', { entry: 'fill' }), computeProgram(gpu, 'chart-top', { entry: 'skyline' }),
        ]);
        this.programs = { cut, finish, splat, depth: depth_, each, spread, fill, skyline };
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
        // The new ones only: those before them lie in the second half of the layers.
        const layer = (t: GPUTexture, k: number, of: number): GPUTextureView => t.createView({ dimension: '2d', baseArrayLayer: k % of, arrayLayerCount: 1 });
        const pair = (k: number): GPUTextureView => skylines.createView({ dimension: '2d-array', baseArrayLayer: (k % TOP) * 2, arrayLayerCount: 2 });
        const tilesAll = tiles.createView({ dimension: '2d-array' });
        this.groups = {
            cut: bind(gpu, p.cut, frame, scene.pages, nodes, scene.table, uniform, batches, work),
            finish: bind(gpu, p.finish, null, null, null, null, null, batches, work),
            splat: bind(gpu, p.splat, frame, scene.pages, nodes, batches, work, scene.place, scene.look, uniform, heights),
            depth: bind(gpu, p.depth, uniform, heights),
            each: bind(gpu, p.each, uniform, heights, rough, null, dueList),
            spread: bind(gpu, p.spread, null, null, rough, tilesAll, dueList),
            fill: Array.from({ length: TOP }, (_, k) => bind(gpu, p.fill, frame, uniform, heights, this.which[k]!, layer(tops, k + TOP - 1, TOP), layer(tops, k, TOP),
                null, null, layer(tops, k + 1, TOP), null, this.smooth, depths.createView({ dimension: '2d-array' }), tilesAll, this.nearer, this.before)),
            skyline: Array.from({ length: TOP }, (_, k) => bind(gpu, p.skyline, frame, uniform, null, this.which[k]!, null, null,
                layer(tops, k, TOP), pair(k + 1), layer(tops, k + 1, TOP), pair(k), this.smooth)),
            rooms: Array.from({ length: SUN }, (_, k) => layer(depths, k, SUN)),
        };
    }

    /** All charts are of another world now. */
    forget(): void { this.charts.fill(null); this.was.fill(null); this.bornFade.fill(false); this.retiringSun.length = 0; this.groups = null; }

    /** Mark all charts stale so they redraw cleanly with updated props without detaching bind groups. */
    invalidate(): void { this.charts.fill(null); this.was.fill(null); this.bornFade.fill(false); this.retiringSun.length = 0; }

    /** Chooses the charts of this frame. `deep`: how far the nearest ground is, metres. `made`: bricks the ground has made. */
    plan(eye: Vec3, sun: Vec3, deep: number, made = 0): void {
        this.turn++;
        const moved = this.last ? Math.hypot(...along(eye, 1, this.last.eye, -1)) + Math.hypot(...along(sun, 1, this.last.sun, -1)) : 1;
        // Ground that is still being made changes the charts as much as a moving eye: with the eye in one place and turning,
        // new stones beyond the kept ring may still be made. Turning alone without new bricks changes no chart.
        if (made !== this.made) { this.made = made; this.madeAt = this.turn; }
        this.still = moved > 0 || this.turn - this.madeAt < ARRIVING ? 0 : this.still + 1;
        this.last = { eye: [...eye], sun: [...sun] };
        // The smallest chart reaches about twice as far as the nearest ground. Near rock that distance changes all the time,
        // and every change of the smallest chart changes the shadows close by: so it changes only when it is a whole level off.
        const wish = Math.log2(Math.max(deep, 1e-3) / FIRST_HALF) + 1;
        const was = this.from;
        this.retiringSun.length = 0;
        if (Math.abs(wish - this.from) > 1.1) {
            const target = Math.max(0, Math.min(HIGHEST - 4, Math.round(wish)));
            // One level a frame while flying in or out, so fine charts fade in and out over `FADE` frames instead of
            // popping whole rings of shadows on or off in a single frame, and each new top chart finds its roof ready.
            const ready = this.hurry === 0 && Math.abs(target - was) <= 16 && this.charts.some(Boolean);
            this.from = ready ? was + Math.sign(target - was) : target;
        }
        this.steppedUp = this.from > was;
        // When the smallest chart grows, the old sun chart retires over `FADE` frames while the next sun and top charts
        // redraw their middles at once (keeping their previous layers to cross-fade from).
        if (this.steppedUp && this.from - was === 1 && was + SUN > HIGHEST) {
            const ret = was % SUN;
            const old = this.charts[ret];
            const room = this.freeSlot(0, SUN);
            if (old && old.level === was && this.hurry === 0 && room >= 0) {
                this.was[ret] = old;
                this.slot[ret] = room;
                this.drawnAt[ret] = this.turn;
                this.fadeOf[ret] = FADE;
                this.rushed[ret] = false;
                this.bornFade[ret] = false;
                this.retiringSun.push(ret);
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
        const prior = [...this.charts];
        this.dueNow = {
            sun: this.pick(0, SUN, eye, sun, this.north, sun, ROOMS.sun, USUAL.sun),
            top: this.sky ? this.pick(SUN, TOP, eye, up, this.east, sun, ROOMS.top, USUAL.top) : [],
        };
        this.due = { sun: this.dueNow.sun.length, top: this.dueNow.top.length };

        const write = (r: Records, charts: (Chart | null)[]): void => charts.forEach((c, i) => {
            const held = c && c.level >= this.from && c.level < this.from + (i < SUN ? SUN : TOP) && (i < SUN || this.sky);
            r.set('half_', held ? FIRST_HALF * 2 ** c.level : 0, i);
            r.set('room', NOT_DUE, i);
            if (!c || !held) return;
            r.set('level', c.level, i);
            r.set('texel', FIRST_HALF * 2 ** (c.level + 1) / (i < SUN ? SUN_SIZE : TOP_SIZE), i);
            r.set('right', c.right, i);
            r.set('up', c.up, i);
            r.set('towards', c.towards, i);
            r.set('offset', along(eye, 1, c.middle, -1), i);
            r.set('shown', this.shown(i), i);
            r.set('hole', c.hole, i);
        });
        const { record: r } = this;
        write(r, this.charts);
        write(this.prior, prior);
        // The ones before, while the new ones come in (or while a retired fine sun chart fades out).
        for (let i = 0; i < ALL; i++) {
            const c = this.was[i];
            const same = c !== null && this.charts[i]?.level === c.level;
            const retiring = i < SUN && c !== null && !same && c.level < this.from;
            const on = c !== null && this.shown(i) < 1 && ((same && c.level >= this.from
                && c.level < this.from + (i < SUN ? SUN : TOP)) || retiring) && (i < SUN || this.sky);
            r.set('half_', on ? FIRST_HALF * 2 ** c.level : 0, ALL + i);
            if (!on) continue;
            r.set('level', c.level, ALL + i);
            r.set('texel', FIRST_HALF * 2 ** (c.level + 1) / (i < SUN ? SUN_SIZE : TOP_SIZE), ALL + i);
            r.set('right', c.right, ALL + i);
            r.set('up', c.up, ALL + i);
            r.set('towards', c.towards, ALL + i);
            r.set('offset', along(eye, 1, c.middle, -1), ALL + i);
            r.set('room', this.slot[i]!, ALL + i);
            r.set('shown', retiring ? 1 - this.shown(i) : 1, ALL + i);
            r.set('hole', c.hole, ALL + i);
        }
        this.dueNow.sun.forEach((i, k) => r.set('room', k * SUN_SIZE ** 2, i));
        this.dueNow.top.forEach((i, k) => r.set('room', ROOMS.sun * SUN_SIZE ** 2 + k * TOP_SIZE ** 2, i));
        const { queue } = this.gpu.device;
        queue.writeBuffer(this.uniform, 0, r.bytes);
        queue.writeBuffer(this.before, 0, this.prior.bytes);
        queue.writeBuffer(this.dueList, 0, new Uint32Array([...this.dueNow.sun, ...Array<number>(8).fill(0)].slice(0, 8)));
        for (const i of this.dueNow.top) queue.writeBuffer(this.which[i - SUN]!, 0, new Uint32Array([this.charts[i]!.level, 0, 0, 0]));
    }

    /** The charts that need it most: missing ones, then those whose eye or sun has moved furthest, then the oldest. */
    private pick(first: number, count: number, eye: Vec3, towards: Vec3, right: Vec3, sun: Vec3, most: number, usual: number): number[] {
        const wants: { i: number; level: number; need: number; pressing: number }[] = [];
        const hadAny = this.charts.slice(first, first + count).some(Boolean);
        for (let level = this.from; level < this.from + count && level <= HIGHEST; level++) {
            const i = first + level % count;
            const c = this.charts[i];
            const half = FIRST_HALF * 2 ** level;
            let need = 1000 - level;
            let pressing = need;
            if (c && c.level === level) {
                const went = Math.hypot(...along(eye, 1, c.eye, -1)) / half;
                const sunTurned = Math.hypot(...along(sun, 1, c.sun, -1));
                const fillHole = this.steppedUp && level === this.from;
                pressing = fillHole ? 500 : went * 10 + sunTurned / (first === 0 ? 0.0012 : 0.0018);
                // Not while it comes in, unless the sun, a fast-moving eye (`went >= 0.18`, inside `OVERLAP = 0.55`), or a
                // newly retired inner chart (`fillHole`) needs its middle filled at once.
                if (!fillHole && this.shown(i) < 1 && sunTurned < 0.003 && went < 0.18 && this.hurry === 0) {
                    if (pressing >= 0.25 || this.steppedUp) this.rush(i);
                    continue;
                }
                // By age only now and then: all that changes by age is the ground, as new detail comes, and a chart drawn
                // anew is looked up twice while it comes in. While new bricks are arriving, near sun charts spend the age
                // turns close by so stone shadows grow in with their stones; otherwise every ring gets an even turn.
                const ring = level - this.from;
                const arriving = this.turn - this.madeAt < ARRIVING;
                const span = first === 0 && arriving ? (ring < 6 ? 14 : ring < 10 ? 28 : 80) : AGED * count / usual;
                const aged = (this.turn - c.turn) * (1 + this.hurry) / (this.still > STILL ? 200 : span);
                need = (this.hurry > 0 ? aged : Math.min(aged, 2)) + pressing;
            }
            if (need >= 0.99) wants.push({ i, level, need, pressing });
        }
        wants.sort((a, b) => b.need - a.need);
        const chosen = wants.slice(0, (wants[usual]?.pressing ?? 0) >= 1.0 || (wants[usual]?.need ?? 0) > 2.5 ? most : usual);
        // From above, finer ones first: each fills its middle from the next finer.
        chosen.sort((a, b) => a.level - b.level);
        const up = cross(towards, right);
        const drawn: number[] = [];
        for (const { i, level, pressing } of chosen) {
            const old = this.charts[i];
            const sunTurned = old ? Math.hypot(...along(sun, 1, old.sun, -1)) : 0;
            const room = this.freeSlot(first, count);
            // Due by age alone it waits for a layer to come in from: shown at once, a stone's shadow came all at once.
            if (pressing < 0.9 && sunTurned < 1e-4 && room < 0 && old?.level === level && this.hurry === 0) continue;
            drawn.push(i);
            const texel = FIRST_HALF * 2 ** (level + 1) / (first === 0 ? SUN_SIZE : TOP_SIZE);
            // On a grid that is fixed to the world: the eye may move, the texels do not.
            const snap = (axis: Vec3): number => { const a = dot(along(eye, 1, this.anchor, -1), axis); return Math.round(a / texel) * texel - a; };
            const middle = along(along(along(eye, 1, right, snap(right)), 1, up, snap(up)), 1, towards, snap(towards));
            // The one before comes along, unless the sun has gone so far since that its light lies elsewhere. The checks
            // that have all drawn anew at once want them as they are.
            // And only while a layer is free to keep it in; else the new one shows at once, as when flying fast.
            this.was[i] = old && (old.level === level || (first === 0 && old.level < this.from)) && sunTurned < SNAP && this.hurry === 0 && room >= 0 ? old : null;
            this.bornFade[i] = this.was[i] === null && (!old || old.level > level) && hadAny && this.hurry === 0;
            this.slot[i] = room;
            this.drawnAt[i] = this.turn;
            // Drawn before movement demands it, only new ground has changed: a stone that came since grows its shadow, rather
            // than throwing all of it in a few frames. While layers are left over for what the eye or the sun needs; and only
            // while the sun stands still, or moving shadows would linger for sixteen frames.
            this.fadeOf[i] = first === 0 && sunTurned >= 0.0012 ? 3
                : first === 0 && pressing < 0.9 && !this.bornFade[i] && sunTurned < 1e-4 && this.freeSlots(first, count) > SPARE ? SLOW : FADE;
            this.rushed[i] = false;
            const fIdx = first + (level - 1) % count;
            const finer = level > this.from ? this.charts[fIdx] : null;
            const hole = finer !== null && finer.level === level - 1 && (!this.bornFade[fIdx] || this.shown(fIdx) >= 1) ? 1 : 0;
            this.charts[i] = { level, hole, middle, eye: [...eye], right: [...right], up, towards: [...towards], sun: [...sun], turn: this.turn };
        }
        return drawn;
    }

    /** A layer after the charts of a kind that no chart coming in uses, or -1. */
    private freeSlot(first: number, count: number): number {
        const kept = first === 0 ? KEPT.sun : KEPT.top;
        for (let room = count; room < count + kept; room++) {
            let busy = false;
            for (let i = first; i < first + count && !busy; i++) busy = this.was[i] !== null && this.slot[i] === room && this.shown(i) < 1;
            if (!busy) return room;
        }
        return -1;
    }

    /** Layers after the charts of a kind that no chart coming in uses. */
    private freeSlots(first: number, count: number): number {
        const kept = first === 0 ? KEPT.sun : KEPT.top;
        let free = kept;
        for (let i = first; i < first + count; i++) if (this.was[i] !== null && this.shown(i) < 1) free--;
        return free;
    }

    /** How far a chart has come in, 0 to 1. */
    private shown(k: number): number {
        return this.was[k] || this.bornFade[k] ? Math.min(1, (this.turn - this.drawnAt[k]! + 1) / this.fadeOf[k]!) : 1;
    }

    /** One that comes in slowly comes in the rest of the way as fast as any other, from where it is: faster, and the
     * light of the sky jumped while walking. */
    private rush(k: number): void {
        const shown = this.shown(k);
        // Once: cut short again every frame, it crept towards the end and never got there.
        if (this.rushed[k] || this.fadeOf[k]! <= FADE || shown >= 1) return;
        this.rushed[k] = true;
        this.fadeOf[k] = FADE / (1 - shown);
        this.drawnAt[k] = this.turn + 1 - shown * this.fadeOf[k]!;
    }

    draw(encoder: GPUCommandEncoder, pages: number, named: (label: string) => GPUComputePassDescriptor, props?: PropRenderer, instanced?: InstancedPropRenderer): void {
        const { programs: p, groups: g, dueNow: due } = this;
        if (!p || !g || due.sun.length + due.top.length + this.retiringSun.length === 0) return;
        // What a chart held before it is drawn anew: it is shown a little longer, from the second half of the layers.
        const [depths, tiles, tops, skylines] = this.textures as [GPUTexture, GPUTexture, GPUTexture, GPUTexture];
        const keep = (t: GPUTexture, size: number, from: number, to: number, layers = 1): void => {
            encoder.copyTextureToTexture({ texture: t, origin: [0, 0, from] }, { texture: t, origin: [0, 0, to] }, [size, size, layers]);
        };
        for (const i of [...this.retiringSun, ...due.sun]) {
            if (!this.was[i]) continue;
            keep(depths, SUN_SIZE, i, this.slot[i]!);
            keep(tiles, SUN_SIZE / TILE, i, this.slot[i]!);
        }
        if (due.sun.length + due.top.length === 0) return;
        for (const i of due.top) {
            if (!this.was[i]) continue;
            const k = i - SUN;
            keep(tops, TOP_SIZE, k, this.slot[i]!);
            keep(skylines, TOP_SIZE, 2 * k, 2 * this.slot[i]!, 2);
        }
        encoder.clearBuffer(this.work);
        if (due.sun.length > 0) encoder.clearBuffer(this.heights, 0, due.sun.length * SUN_SIZE ** 2 * 4);
        if (due.top.length > 0) encoder.clearBuffer(this.heights, ROOMS.sun * SUN_SIZE ** 2 * 4, due.top.length * TOP_SIZE ** 2 * 4);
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
        if (due.sun.length > 0 && (props?.hasShadowCasters() || instanced?.hasShadowCasters())) {
            cut.end();
            for (const i of due.sun) {
                if (props?.hasShadowCasters()) props.drawShadowIntoChart(encoder, i, this.uniform, this.heights, g.rooms[i]!);
                if (instanced?.hasShadowCasters()) instanced.drawShadowIntoChart(encoder, i, this.uniform, this.heights, g.rooms[i]!);
            }
            const post = encoder.beginComputePass(named('charts'));
            const across = SUN_SIZE / TILE / 8;
            run(post, p.each, g.each, across, across, due.sun.length);
            run(post, p.spread, g.spread, across, across, due.sun.length);
            post.end();
        } else {
            if (due.sun.length > 0) {
                const across = SUN_SIZE / TILE / 8;
                run(cut, p.each, g.each, across, across, due.sun.length);
                run(cut, p.spread, g.spread, across, across, due.sun.length);
            }
            cut.end();
        }
        due.sun.forEach((i) => {
            const pass = encoder.beginRenderPass({
                ...named('charts') as object, colorAttachments: [],
                depthStencilAttachment: { view: g.rooms[i]!, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
            });
            pass.setPipeline(p.depth);
            pass.setBindGroup(0, g.depth);
            pass.draw(3, 1, 0, i);
            pass.end();
        });
        if (due.top.length === 0) return;
        // Each fills its middle from the next finer, and takes its far skyline from the next coarser. So all are filled from
        // fine to coarse first, and then the skylines are drawn from coarse to fine.
        const top = encoder.beginComputePass(named('charts'));
        for (const i of due.top) run(top, p.fill, g.fill[i - SUN]!, TOP_SIZE / 8, TOP_SIZE / 8);
        for (const i of [...due.top].reverse()) run(top, p.skyline, g.skyline[i - SUN]!, TOP_SIZE / 8, TOP_SIZE / 8);
        top.end();
    }

    destroy(): void {
        for (const thing of [...this.textures, ...this.buffers, ...this.outgrown]) thing.destroy();
        this.batches?.destroy();
    }
}
