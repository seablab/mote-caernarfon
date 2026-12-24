/**
 * WHY: the ground as a scene. It owns the stores on the card and the order in which the card chooses,
 * makes and lets go of bricks. The processor takes no part in the choice: it only starts the passes.
 */
import { createEmptyGisResources, type GisGpuResources } from '../gis/terrainData.ts';
import { NoGpu, type Gpu } from '../gpu/device.ts';
import { structLayout } from '../gpu/layout.ts';
import { COMMON, bind, computeProgram, shaderText } from '../gpu/programs.ts';
import type { Scene } from '../scene/scene.ts';

/** Of the world, metres. The shaders say it once. */
export const RADIUS = Number(/const RADIUS\s*=\s*([\d.]+)/.exec(shaderText('field'))![1]);
const STEP = Number(/const STEP\s*=\s*([\d.]+)/.exec(shaderText('field'))![1]);
/** A brick's weights: 16-bit floats, two to a word, on every card (field.wgsl). */
export const FIELD_BYTES = Number(/const WORDS\s*=\s*(\d+)/.exec(shaderText('field'))![1]) * 4;
const CHUNK = 64;
export const MOST_FAMILIES = 384;   // made in one frame, at most
const ROOT_COUNT = 64;
const CONTROL_BYTES = 48 + 64 * 4 + 16;  // Control before its stacks, forest.wgsl
const ORDERS_BYTES = 96;            // the orders before the plans, choose.wgsl
export const MADE_BYTES = 1808;     // `Made`, stones.wgsl
const WAYS = 512;                   // of the skyline, choose.wgsl

/** Room on the card, in families of eight bricks, kept fields, and chunks of 64 splats. */
export interface Room { families: number; fields: number; chunks: number }
// Of the bricks with children, 29 to 34 in a hundred keep their field, wherever the eye is and however it flies (log,
// 2026-12-21): this leaves a fifth of the fields to spare, so that they are never what runs out.
export const ROOM: Readonly<Room> = { families: 57344, fields: 24576, chunks: 983040 };
/** Times `ROOM` the store holds unless asked otherwise (`?room=`): 3 GB. At half of that it was full with the ground in view
 * still too coarse, and all of it grew coarser after it had come in. */
export const ROOM_SHARE = 2;

/** `ROOM` times `share`. */
export function roomOf(share: number): Room {
    // In 64s: a pass over all bricks goes 64 at a time, and beyond the last of them it would find the last one again.
    const times = (n: number): number => Math.round(n * share / 64) * 64;
    return { families: times(ROOM.families), fields: times(ROOM.fields), chunks: times(ROOM.chunks) };
}

/** The largest share of `ROOM` this card's buffers hold: the largest are the two halves of the splats, then the kept fields. And
 * `init` hands out all the chunks in one dispatch, 64 a group. */
export function largestRoom(limits: GPUSupportedLimits): number {
    const most = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
    const byFields = (most / FIELD_BYTES - MOST_FAMILIES * 9) / ROOM.fields;
    const bySplats = most / (CHUNK * 8) / ROOM.chunks;
    const byTurns = limits.maxComputeWorkgroupsPerDimension * 64 / ROOM.chunks;
    return Math.floor(Math.min(byFields, bySplats, byTurns) * 10) / 10;
}

export interface Stats {
    /** Families wanted but not made yet. */
    waiting: number;
    /** Families made since the start. */
    made: number;
    /** Share of the fullest store that is in use. */
    full: number;
    bricks: number;
    /** Above 1: the card has no room for the detail asked for. */
    strain: number;
    keep: number;
}

export interface Ground extends Scene {
    stats: Stats;
    readonly bytes: number;
    readonly room: Room;
    /** Behind the kept fields: places nobody hands out, for the checks. */
    readonly spare: { from: number; places: number };
}

export async function buildGround(
    gpu: Gpu,
    room: Room = roomOf(Math.min(ROOM_SHARE, largestRoom(gpu.device.limits))),
    whole = false,
    gisInput?: GisGpuResources,
): Promise<Ground> {
    // `whole`: with room for the field of every brick. The checks make those there that were let go.
    const ownedGis = gisInput ? null : createEmptyGisResources(gpu);
    const gis = gisInput ?? ownedGis!;
    const { device } = gpu;
    const { families, fields, chunks } = room;
    const spare = { from: fields + MOST_FAMILIES * 9, places: whole ? Math.round(families * 0.75) : 0 };
    const nodeCount = families * 8;
    const splats = chunks * CHUNK;
    const stones = shaderText('stones');
    const size = (file: string, name: string): number => structLayout(file === 'common' ? COMMON : shaderText(file), name).size;
    let bytes = 0;
    const own = (label: string, length: number, usage = 0): GPUBuffer => {
        bytes += length;
        return device.createBuffer({ label, size: length, usage: GPUBufferUsage.STORAGE | usage });
    };
    const { COPY_SRC, COPY_DST, INDIRECT } = GPUBufferUsage;
    const stone = structLayout(stones, 'Stone').size;
    const list = size('forest', 'Job') + 16 + stone * 80;      // List, stones.wgsl
    const room_ = (name: string): number => Number(new RegExp(`const ${name}\\s*=\\s*(\\d+)u`).exec(stones)![1]);
    const stockBytes = 16 + structLayout(stones, 'Stand').size * room_('ON_IT') + stone * room_('GROWN');
    // A card without room for the store says so here, rather than as a lost device later.
    device.pushErrorScope('out-of-memory');
    const b = {
        nodes: own('nodes', nodeCount * size('forest', 'Node'), COPY_SRC),
        // What each split brick keeps of its stones: `Stock`, stones.wgsl.
        stock: own('stock', families * stockBytes),
        // The sizes of the dispatches that make bricks, read straight from here, then a plan for each brick.
        plans: own('plans', ORDERS_BYTES + nodeCount * 4, INDIRECT),
        // The counts, then the stacks of free families, fields and chunks.
        control: own('control', CONTROL_BYTES + (families + fields + chunks) * 4, COPY_SRC),
        pages: own('pages', nodeCount * size('common', 'Page')),
        // The page of each chunk, the chunks of each page (8 a page), and its solid blocks (8 bytes a page): common.wgsl.
        table: own('chunk table', chunks * 4 + nodeCount * 32 + nodeCount * 8, COPY_SRC),
        // Behind the skyline a bit for each family, 16 to a word: is its parent's field being made again in this frame?
        skyline: own('skyline', 2 * WAYS * 64 * 4 + Math.ceil(families / 16) * 4, COPY_DST),
        // For each brick being made, then each being split, then each whose field is made again: its job, and the stones that
        // touch it.
        lists: own('lists', MOST_FAMILIES * 11 * list),
        // What the steps that make a brick leave for each other: `Made`, stones.wgsl.
        made: own('bricks being made', MOST_FAMILIES * 8 * MADE_BYTES),
        // Where each splat lies, then how its parent looked.
        place: own('place', splats * 8),
        look: own('look', splats * 8),
        // Behind the kept fields lies room for those of the bricks being made and split.
        field: own('field', (spare.from + spare.places) * FIELD_BYTES),
    };
    const lacking = device.popErrorScope();

    const constants = { FAMILIES: families, FIELDS: fields, CHUNKS: chunks, MOST_KIDS: MOST_FAMILIES * 8, MOST_SPLITS: MOST_FAMILIES };
    const shared = device.createBindGroupLayout({
        label: 'choose',
        entries: Array.from({ length: 9 }, (_, binding) => ({
            binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: binding === 0 ? 'uniform' as const : 'storage' as const },
        })),
    });
    const layout = device.createPipelineLayout({ label: 'choose', bindGroupLayouts: [shared] });
    const step = (entry: string): Promise<GPUComputePipeline> => computeProgram(gpu, 'choose', { entry, constants, layout });
    const splitting = { constants: { ...constants, ONE: 1, FOR_SPLITS: 1 } };
    const refining = (how: Record<string, number>): Promise<GPUComputePipeline> => computeProgram(gpu, 'refine', { constants: { ...constants, ...how } });
    // Asked for before the card has said whether the store fits, those that take longest to compile first.
    const making = Promise.all([
        refining({ KEEP_LAND: 1 }), refining({ LIST_BASE: MOST_FAMILIES * 8, HALVES: 1 }), refining({ LIST_BASE: MOST_FAMILIES * 9, HALVES: 1 }),
        computeProgram(gpu, 'gather', { constants }), computeProgram(gpu, 'gather', splitting), computeProgram(gpu, 'gather', { entry: 'keep', constants }),
        computeProgram(gpu, 'gather', { entry: 'recall', constants: { ...constants, RECALLED: MOST_FAMILIES * 9 } }),
        computeProgram(gpu, 'emit', { entry: 'cells', constants }), computeProgram(gpu, 'emit', { entry: 'splats' }), computeProgram(gpu, 'emit', { entry: 'page' }),
        step('init'), step('skyline_out'), step('choose'), step('govern'), step('retire'), step('accept'), step('resolve'), step('order'), step('commit'),
        computeProgram(gpu, 'show', { constants }),
    ]);
    making.catch(() => undefined);      // heard below, unless the store does not fit
    if (await lacking) {
        for (const buffer of Object.values(b)) buffer.destroy();
        throw new NoGpu(`The graphics card has no room for the ground store (${(bytes / 2 ** 30).toFixed(1)} GB). A smaller store holds less ground at full detail.`, true);
    }
    const lowest = device.createBuffer({ label: 'lowest', size: b.skyline.size, usage: GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
    new Int32Array(lowest.getMappedRange()).fill(-(2 ** 30));
    lowest.unmap();
    // The chunks to fill in a frame, behind the size of the dispatch that fills them: `Queue`, emit.wgsl. Not part of the store.
    const queue = device.createBuffer({ label: 'chunks to fill', size: 16 + MOST_FAMILIES * 64 * 8, usage: GPUBufferUsage.STORAGE | INDIRECT | COPY_DST, mappedAtCreation: true });
    new Uint32Array(queue.getMappedRange(0, 16)).set([0, 1, 1, 0]);
    queue.unmap();

    const [refine, refineSplits, refineAgain, gather, gatherSplits, keep, recall, cells, splatter, page, init, skyline, choose, govern, retire, accept, resolve, order, commit, show] = await making;

    let groups: { choose: GPUBindGroup; gather: GPUBindGroup; gatherSplits: GPUBindGroup; keep: GPUBindGroup; recall: GPUBindGroup; again: GPUBindGroup; splits: GPUBindGroup; kids: GPUBindGroup; cells: GPUBindGroup; splatter: GPUBindGroup; page: GPUBindGroup } | null = null;
    let started = false;
    const wide = Math.ceil(nodeCount / 64);

    const ground: Ground = {
        pageCount: nodeCount, unit: STEP, splatCount: splats, chunkCount: chunks, room, bytes, spare,
        pages: b.pages, place: b.place, look: b.look, table: b.table,
        ground: { nodes: b.nodes, field: b.field, stock: b.stock, lists: b.lists, plans: b.plans },
        stats: { waiting: 1, made: 0, full: 0, bricks: 0, strain: 1, keep: 0 },
        attach(desk) {
            groups = {
                choose: device.createBindGroup({
                    layout: shared,
                    entries: [desk.uniform, b.nodes, b.plans, b.control, b.pages, b.table, b.lists, b.skyline, desk.sight]
                        .map((buffer, binding) => ({ binding, resource: { buffer } })),
                }),
                gather: bind(gpu, gather, b.lists, b.nodes, b.field, desk.uniform, b.stock, gis.maskView, gis.sampler),
                gatherSplits: bind(gpu, gatherSplits, b.lists, b.nodes, b.field, desk.uniform, b.stock, gis.maskView, gis.sampler),
                keep: bind(gpu, keep, b.lists, b.nodes, b.field, desk.uniform, b.stock, gis.maskView, gis.sampler),
                recall: bind(gpu, recall, b.lists, b.nodes, null, null, b.stock),
                again: bind(gpu, refineAgain, b.lists, b.field, desk.uniform, b.made, null, gis.demView, gis.maskView, gis.sampler, gis.lidarView, gis.earthDemView),
                splits: bind(gpu, refineSplits, b.lists, b.field, desk.uniform, b.made, null, gis.demView, gis.maskView, gis.sampler, gis.lidarView, gis.earthDemView),
                kids: bind(gpu, refine, b.lists, b.field, desk.uniform, b.made, null, gis.demView, gis.maskView, gis.sampler, gis.lidarView, gis.earthDemView),
                cells: bind(gpu, cells, b.lists, b.field, null, b.place, null, b.table, b.nodes, b.control, desk.uniform, b.made, queue),
                splatter: bind(gpu, splatter, b.lists, b.field, null, b.place, b.look, null, null, null, desk.uniform, b.made, queue, gis.maskView, gis.sampler),
                page: bind(gpu, page, b.lists, null, b.pages, null, b.look, null, null, null, null, b.made),
            };
            return {
                program: show,
                group: bind(gpu, show, desk.uniform, b.pages, desk.drawing, desk.blocks, b.nodes, b.table, b.control, desk.inPicture, b.skyline),
            };
        },
        prepare(encoder, describe) {
            if (!groups) throw new Error('attach the ground before drawing it');
            const p = encoder.beginComputePass(describe('choose'));
            p.setBindGroup(0, groups.choose);
            const run = (program: GPUComputePipeline, x: number): void => { p.setPipeline(program); p.dispatchWorkgroups(x); };
            if (started) {
                run(skyline, WAYS);     // which `show` has raised in the last frame
                run(choose, wide);
                run(govern, 1);
                run(retire, wide);
                run(accept, wide);
                run(resolve, Math.ceil(MOST_FAMILIES / 64));
            } else {
                run(init, Math.ceil(Math.max(families, fields, chunks) / 64));
                started = true;
            }
            run(order, 1);
            p.end();

            encoder.clearBuffer(queue, 0, 4);
            encoder.clearBuffer(queue, 12, 4);
            const made = encoder.beginComputePass(describe('build'));
            // First the fields let go that are needed again: from here on they are as if they had always been there.
            made.setPipeline(recall);
            made.setBindGroup(0, groups.recall);
            made.dispatchWorkgroupsIndirect(b.plans, 48);
            made.setPipeline(refineAgain);
            made.setBindGroup(0, groups.again);
            made.dispatchWorkgroupsIndirect(b.plans, 72);
            made.setPipeline(gatherSplits);
            made.setBindGroup(0, groups.gatherSplits);
            made.dispatchWorkgroupsIndirect(b.plans, 36);
            made.setPipeline(refineSplits);
            made.setBindGroup(0, groups.splits);
            made.dispatchWorkgroupsIndirect(b.plans, 60);
            // Every brick beside them takes the stones that stand on the fields just made from what is kept here.
            made.setPipeline(keep);
            made.setBindGroup(0, groups.keep);
            made.dispatchWorkgroupsIndirect(b.plans, 0);
            made.setPipeline(gather);
            made.setBindGroup(0, groups.gather);
            made.dispatchWorkgroupsIndirect(b.plans, 0);
            made.setPipeline(refine);
            made.setBindGroup(0, groups.kids);
            made.dispatchWorkgroupsIndirect(b.plans, 12);
            made.setPipeline(cells);
            made.setBindGroup(0, groups.cells);
            made.dispatchWorkgroupsIndirect(b.plans, 24);
            made.setPipeline(splatter);
            made.setBindGroup(0, groups.splatter);
            made.dispatchWorkgroupsIndirect(queue, 0);
            made.setPipeline(page);
            made.setBindGroup(0, groups.page);
            made.dispatchWorkgroupsIndirect(b.plans, 24);
            made.end();

            const last = encoder.beginComputePass(describe('choose'));
            last.setPipeline(commit);
            last.setBindGroup(0, groups.choose);
            last.dispatchWorkgroups(Math.ceil(families / 64));
            last.end();
            // Nothing is as low as this: 32-bit whole numbers below zero. `show` raises it again.
            encoder.copyBufferToBuffer(lowest, 0, b.skyline, 0, b.skyline.size);
        },
        // Whether anybody looks at them or not: the governor and the charts go by them. Read only while the readouts were shown, they
        // stood still with the panel hidden, and the shadows of new stones came late.
        counts: { buffer: b.control, bytes: 48 },
        hear(counts, at) {
            const i = new Int32Array(counts, at, 12), f = new Float32Array(counts, at, 12);
            ground.stats = {
                waiting: i[7]!, keep: f[8]!, strain: f[9]!, made: i[10]!,
                bricks: (families - i[0]!) * 8,
                full: 1 - Math.min(i[0]! / families, i[1]! / fields, i[2]! / chunks),
            };
        },
        destroy() {
            ownedGis?.destroy();
            for (const buffer of [...Object.values(b), lowest, queue]) buffer.destroy();
        },
    };
    if (ROOT_COUNT > nodeCount) throw new Error('room for too few bricks');
    return ground;
}
