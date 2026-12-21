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
const CONTROL_BYTES = 48 + 64 * 4;  // Control before its stacks, forest.wgsl
const ORDERS_BYTES = 48;            // the orders before the plans, choose.wgsl
const STATS = 5;
const WAYS = 512;                   // of the skyline, choose.wgsl

/** Room on the card, in families of eight bricks, kept fields, and chunks of 64 splats. */
export interface Room { families: number; fields: number; chunks: number }
export const ROOM: Readonly<Room> = { families: 57344, fields: 57344, chunks: 983040 };
/** Times `ROOM` the store holds unless asked otherwise (`?room=`): 3.8 GB. At 1.9 GB it was full with the ground in view
 * still too coarse, and all of it grew coarser after it had come in. */
export const ROOM_SHARE = 2;

/** `ROOM` times `share`. */
export function roomOf(share: number): Room {
    return { families: Math.round(ROOM.families * share), fields: Math.round(ROOM.fields * share), chunks: Math.round(ROOM.chunks * share) };
}

/** The largest share of `ROOM` this card's buffers hold. The kept fields are the largest buffer by far. */
export function largestRoom(limits: GPUSupportedLimits): number {
    const most = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
    const byFields = (most / FIELD_BYTES - MOST_FAMILIES * 8) / ROOM.fields;
    const bySplats = most / (CHUNK * 8) / ROOM.chunks;
    return Math.floor(Math.min(byFields, bySplats) * 10) / 10;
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
}

export async function buildGround(
    gpu: Gpu,
    room: Room = roomOf(Math.min(ROOM_SHARE, largestRoom(gpu.device.limits))),
    gisInput?: GisGpuResources,
): Promise<Ground> {
    const ownedGis = gisInput ? null : createEmptyGisResources(gpu);
    const gis = gisInput ?? ownedGis!;
    const { device } = gpu;
    const { families, fields, chunks } = room;
    const nodeCount = families * 8;
    const splats = chunks * CHUNK;
    const stones = shaderText('stones');
    const size = (file: string, name: string): number => structLayout(file === 'common' ? COMMON : shaderText(file), name).size;
    let bytes = 0;
    const own = (label: string, length: number, usage = 0): GPUBuffer => {
        bytes += length;
        return device.createBuffer({ label, size: length, usage: GPUBufferUsage.STORAGE | usage });
    };
    const { COPY_SRC, COPY_DST, INDIRECT, MAP_READ } = GPUBufferUsage;
    const list = size('forest', 'Job') + 16 + structLayout(stones, 'Stone').size * 80;      // List, stones.wgsl
    // A card without room for the store says so here, rather than as a lost device later.
    device.pushErrorScope('out-of-memory');
    const b = {
        nodes: own('nodes', nodeCount * size('forest', 'Node')),
        // The sizes of the dispatches that make bricks, read straight from here, then a plan for each brick.
        plans: own('plans', ORDERS_BYTES + nodeCount * 8, INDIRECT),
        // The counts, then the stacks of free families, fields and chunks.
        control: own('control', CONTROL_BYTES + (families + fields + chunks) * 4, COPY_SRC),
        pages: own('pages', nodeCount * size('common', 'Page')),
        // The page of each chunk, the chunks of each page (8 a page), and its solid blocks (8 bytes a page): common.wgsl.
        table: own('chunk table', chunks * 4 + nodeCount * 32 + nodeCount * 8),
        skyline: own('skyline', 2 * WAYS * 64 * 4, COPY_DST),
        // For each brick being made, and then each being split: its job, and the stones that touch it.
        lists: own('lists', MOST_FAMILIES * 9 * list),
        // Where each splat lies, then how its parent looked.
        place: own('place', splats * 8),
        look: own('look', splats * 8),
        // Behind the kept fields lies room for those of the bricks being made.
        field: own('field', (fields + MOST_FAMILIES * 8) * FIELD_BYTES),
    };
    if (await device.popErrorScope()) {
        for (const buffer of Object.values(b)) buffer.destroy();
        throw new NoGpu(`The graphics card has no room for the ground store (${(bytes / 2 ** 30).toFixed(1)} GB). A smaller store holds less ground at full detail.`, true);
    }
    const lowest = device.createBuffer({ label: 'lowest', size: b.skyline.size, usage: GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
    new Int32Array(lowest.getMappedRange()).fill(-(2 ** 30));
    lowest.unmap();
    const returns = Array.from({ length: STATS }, () => ({ buffer: device.createBuffer({ label: 'stats', size: 48, usage: MAP_READ | COPY_DST }), busy: false }));

    const constants = { FAMILIES: families, FIELDS: fields, CHUNKS: chunks, MOST_KIDS: MOST_FAMILIES * 8 };
    const shared = device.createBindGroupLayout({
        label: 'choose',
        entries: Array.from({ length: 9 }, (_, binding) => ({
            binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: binding === 0 ? 'uniform' as const : 'storage' as const },
        })),
    });
    const layout = device.createPipelineLayout({ label: 'choose', bindGroupLayouts: [shared] });
    const step = (entry: string): Promise<GPUComputePipeline> => computeProgram(gpu, 'choose', { entry, constants, layout });
    const splitting = { constants: { ...constants, FOR_SPLITS: 1 } };
    const [init, raise, skyline, choose, govern, retire, accept, order, commit, gather, gatherSplits, refine, refineSplits, emit, show] = await Promise.all([
        step('init'), step('raise'), step('skyline_out'), step('choose'), step('govern'), step('retire'), step('accept'), step('order'), step('commit'),
        computeProgram(gpu, 'gather', { constants }), computeProgram(gpu, 'gather', splitting), computeProgram(gpu, 'refine', { constants }), computeProgram(gpu, 'refine', { constants: { ...constants, LIST_BASE: MOST_FAMILIES * 8 } }),
        computeProgram(gpu, 'emit', { constants }), computeProgram(gpu, 'show', { constants }),
    ]);

    let groups: { choose: GPUBindGroup; gather: GPUBindGroup; gatherSplits: GPUBindGroup; splits: GPUBindGroup; kids: GPUBindGroup; emit: GPUBindGroup } | null = null;
    let started = false;
    let sent: typeof returns[number] | null = null;
    const wide = Math.ceil(nodeCount / 64);

    const ground: Ground = {
        pageCount: nodeCount, unit: STEP, splatCount: splats, chunkCount: chunks, room, bytes,
        pages: b.pages, place: b.place, look: b.look, table: b.table,
        ground: { nodes: b.nodes, field: b.field },
        stats: { waiting: 1, made: 0, full: 0, bricks: 0, strain: 1, keep: 0 },
        attach(desk) {
            groups = {
                choose: device.createBindGroup({
                    layout: shared,
                    entries: [desk.uniform, b.nodes, b.plans, b.control, b.pages, b.table, b.lists, b.skyline, desk.sight]
                        .map((buffer, binding) => ({ binding, resource: { buffer } })),
                }),
                gather: bind(gpu, gather, b.lists, b.nodes, b.field, desk.uniform, gis.maskView, gis.sampler),
                gatherSplits: bind(gpu, gatherSplits, b.lists, b.nodes, b.field, desk.uniform, gis.maskView, gis.sampler),
                splits: bind(gpu, refineSplits, b.lists, b.field, desk.uniform, gis.demView, gis.maskView, gis.sampler, gis.lidarView, gis.earthDemView),
                kids: bind(gpu, refine, b.lists, b.field, desk.uniform, gis.demView, gis.maskView, gis.sampler, gis.lidarView, gis.earthDemView),
                emit: bind(gpu, emit, b.lists, b.field, b.pages, b.place, b.look, b.table, b.nodes, b.control, desk.uniform, gis.maskView, gis.sampler),
            };
            return {
                program: show,
                group: bind(gpu, show, desk.uniform, b.pages, desk.drawing, desk.blocks, b.nodes, b.table, b.control),
            };
        },
        prepare(encoder, describe, watch) {
            if (!groups) throw new Error('attach the ground before drawing it');
            // Nothing is as low as this: 32-bit whole numbers below zero.
            encoder.copyBufferToBuffer(lowest, 0, b.skyline, 0, b.skyline.size);
            const p = encoder.beginComputePass(describe('choose'));
            p.setBindGroup(0, groups.choose);
            const run = (program: GPUComputePipeline, x: number): void => { p.setPipeline(program); p.dispatchWorkgroups(x); };
            if (started) {
                run(raise, wide);
                run(skyline, WAYS);
                run(choose, wide);
                run(govern, 1);
                run(retire, wide);
                run(accept, wide);
            } else {
                run(init, Math.ceil(Math.max(families, fields, chunks) / 64));
                started = true;
            }
            run(order, 1);
            p.end();

            const made = encoder.beginComputePass(describe('build'));
            made.setPipeline(gatherSplits);
            made.setBindGroup(0, groups.gatherSplits);
            made.dispatchWorkgroupsIndirect(b.plans, 36);
            made.setPipeline(refineSplits);
            made.setBindGroup(0, groups.splits);
            made.dispatchWorkgroupsIndirect(b.plans, 0);
            // The children's stones stand on the fields just made.
            made.setPipeline(gather);
            made.setBindGroup(0, groups.gather);
            made.dispatchWorkgroupsIndirect(b.plans, 24);
            made.setPipeline(refine);
            made.setBindGroup(0, groups.kids);
            made.dispatchWorkgroupsIndirect(b.plans, 12);
            made.setPipeline(emit);
            made.setBindGroup(0, groups.emit);
            made.dispatchWorkgroupsIndirect(b.plans, 24);
            made.end();

            const last = encoder.beginComputePass(describe('choose'));
            last.setPipeline(commit);
            last.setBindGroup(0, groups.choose);
            last.dispatchWorkgroups(wide);
            last.end();

            sent = watch ? returns.find((r) => !r.busy) ?? null : null;
            if (sent) encoder.copyBufferToBuffer(b.control, 0, sent.buffer, 0, 48);
        },
        submitted() {
            const back = sent;
            sent = null;
            if (!back) return;
            back.busy = true;
            back.buffer.mapAsync(GPUMapMode.READ).then(() => {
                const copy = back.buffer.getMappedRange().slice(0);
                back.buffer.unmap();
                back.busy = false;
                const i = new Int32Array(copy), f = new Float32Array(copy);
                ground.stats = {
                    waiting: i[7]!, keep: f[8]!, strain: f[9]!, made: i[10]!,
                    bricks: (families - i[0]!) * 8,
                    full: 1 - Math.min(i[0]! / families, i[1]! / fields, i[2]! / chunks),
                };
            }, () => undefined);
        },
        destroy() {
            ownedGis?.destroy();
            for (const buffer of [...Object.values(b), lowest, ...returns.map((r) => r.buffer)]) buffer.destroy();
        },
    };
    if (ROOT_COUNT > nodeCount) throw new Error('room for too few bricks');
    return ground;
}
