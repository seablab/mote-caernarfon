/**
 * WHY: a field that was let go must come back the same to the bit (check-again.wgsl). Makes every field again that the
 * store still holds and whose parent's it holds too, and counts what differs. And it makes those that were let go, for
 * the exact picture, which would otherwise see the ground coarser than it is drawn.
 */
import { createEmptyGisResources } from '../gis/terrainData.ts';
import type { Gpu } from '../gpu/device.ts';
import { structLayout } from '../gpu/layout.ts';
import { COMMON, bind, computeProgram, shaderText } from '../gpu/programs.ts';
import { FIELD_BYTES, MADE_BYTES, MOST_FAMILIES, type Ground } from '../world/ground.ts';

const PART = 2048;      // nodes at a time

const listSize = (): number => structLayout(shaderText('forest'), 'Job').size + 16 + structLayout(shaderText('stones'), 'Stone').size * 80;

/** The pass that refines, but the fields it makes go to a store of their own, binding 4. */
export const refineElsewhere = (gpu: Gpu, constants: Record<string, number> = {}): Promise<GPUComputePipeline> => computeProgram(gpu, 'refine', { constants, change: (text) => {
    const changed = text.replaceAll('field[job.target_', 'fresh[job.target_')
        .replace('\n@compute', '\n@group(0) @binding(4) var<storage, read_write> fresh : array<u32>;\n@compute');
    if (changed.split('fresh[job.target_').length < 3 || !changed.includes('> fresh :')) throw new Error('refine.wgsl changed: the checks cannot make fields elsewhere');
    return changed;
} });

export interface Again { bricks: number; words: number; wrong: number; lost: number; most: number; levels: number[] }

/** `bare`: leaves the stones out they were made with. Then many must differ, or this proves nothing. */
export async function makeAgain(gpu: Gpu, ground: Ground, bare = false): Promise<Again> {
    const { device } = gpu;
    const { nodes, field, stock } = ground.ground!;
    const listBytes = listSize();
    const { STORAGE, COPY_SRC, COPY_DST, INDIRECT, UNIFORM, MAP_READ } = GPUBufferUsage;
    const own = (size: number, usage: number): GPUBuffer => device.createBuffer({ size, usage });
    const which = own(16, UNIFORM | COPY_DST), found = own(4, STORAGE), tally = own(192, STORAGE | COPY_SRC | INDIRECT);
    const nobody = own(48, STORAGE);        // `whole` in the shader, which this does not use
    const made = own(MADE_BYTES, STORAGE);  // nor does `refine` here: it is for bricks that get splats
    const frame = own(structLayout(COMMON, 'Frame').size, UNIFORM);
    const gis = createEmptyGisResources(gpu);
    const lists = own(PART * listBytes, STORAGE), again = own(PART * FIELD_BYTES, STORAGE), order = own(12, INDIRECT | COPY_DST);
    const [main, count, compare, recall, refine] = await Promise.all([
        computeProgram(gpu, 'check-again'), computeProgram(gpu, 'check-again', { entry: 'order' }), computeProgram(gpu, 'check-again', { entry: 'compare' }),
        computeProgram(gpu, 'gather', { entry: 'recall' }), refineElsewhere(gpu),
    ]);
    for (let first = 0; first < ground.pageCount; first += PART) {
        device.queue.writeBuffer(which, 0, new Uint32Array([first, PART, 0, 0]));
        const encoder = device.createCommandEncoder();
        const run = (pass: GPUComputePassEncoder, program: GPUComputePipeline, group: GPUBindGroup, size: number | null): void => {
            pass.setPipeline(program);
            pass.setBindGroup(0, group);
            if (size === null) pass.dispatchWorkgroupsIndirect(order, 0); else pass.dispatchWorkgroups(size);
        };
        const list = encoder.beginComputePass();
        run(list, main, bind(gpu, main, which, nodes, lists, tally, null, null, found, stock, null, nobody), PART / 64);
        run(list, count, bind(gpu, count, null, null, null, tally, null, null, found), 1);
        list.end();
        encoder.copyBufferToBuffer(tally, 0, order, 0, 12);
        const make = encoder.beginComputePass();
        if (!bare) run(make, recall, bind(gpu, recall, lists, nodes, null, null, stock), null);
        run(make, refine, bind(gpu, refine, lists, field, frame, made, again, gis.demView, gis.maskView, gis.sampler, gis.lidarView, gis.earthDemView), null);
        run(make, compare, bind(gpu, compare, null, nodes, lists, tally, field, again), null);
        make.end();
        device.queue.submit([encoder.finish()]);
        if (first % (PART * 32) === 0) await device.queue.onSubmittedWorkDone();
    }
    const back = own(192, MAP_READ | COPY_DST);
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(tally, 0, back, 0, 192);
    device.queue.submit([encoder.finish()]);
    await back.mapAsync(GPUMapMode.READ);
    const w = new Uint32Array(back.getMappedRange().slice(0));
    gis.destroy();
    for (const buffer of [which, found, tally, lists, again, order, back, nobody, made, frame]) buffer.destroy();
    return { bricks: w[3]!, words: w[4]!, wrong: w[5]!, lost: w[7]!, most: w[6]!, levels: [...w.subarray(8, 40)] };
}

/** Asked after each frame, counts the fields that were made into one place at once: `twins`, check-again.wgsl. */
export async function openTwins(gpu: Gpu, ground: Ground): Promise<{ look(): void; count(): Promise<{ fields: number; twins: number }> }> {
    const { device } = gpu;
    const { lists, plans } = ground.ground!;
    const { STORAGE, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
    const tally = device.createBuffer({ size: 192, usage: STORAGE | COPY_SRC }), back = device.createBuffer({ size: 192, usage: MAP_READ | COPY_DST });
    const constants = { FIELDS: ground.room.fields, MOST_KIDS: MOST_FAMILIES * 8, MOST_SPLITS: MOST_FAMILIES };
    const program = await computeProgram(gpu, 'check-again', { entry: 'twins', constants });
    const group = bind(gpu, program, null, null, lists, tally, null, null, null, null, null, null, plans);
    return {
        look() {
            const encoder = device.createCommandEncoder();
            const pass = encoder.beginComputePass();
            pass.setPipeline(program);
            pass.setBindGroup(0, group);
            pass.dispatchWorkgroups(1);
            pass.end();
            device.queue.submit([encoder.finish()]);
        },
        async count() {
            const encoder = device.createCommandEncoder();
            encoder.copyBufferToBuffer(tally, 0, back, 0, 192);
            device.queue.submit([encoder.finish()]);
            await back.mapAsync(GPUMapMode.READ);
            const w = new Uint32Array(back.getMappedRange().slice(0));
            for (const buffer of [tally, back]) buffer.destroy();
            return { fields: w[3]!, twins: w[5]! };
        },
    };
}

const AT_ONCE = 16384;  // nodes

/** The nodes as they are, but each brick with children has its field. Those let go are made in the ground's `spare` room. */
export async function wholeNodes(gpu: Gpu, ground: Ground): Promise<GPUBuffer> {
    const { device } = gpu;
    const { nodes, field, stock } = ground.ground!;
    const { STORAGE, COPY_SRC, COPY_DST, INDIRECT, UNIFORM, MAP_READ } = GPUBufferUsage;
    const own = (size: number, usage: number): GPUBuffer => device.createBuffer({ size, usage });
    const parts = Math.ceil(ground.pageCount / AT_ONCE);
    const whole = own(nodes.size, STORAGE | COPY_DST), found = own(4, STORAGE), tally = own(192, STORAGE | COPY_SRC | INDIRECT);
    const unused = own(MADE_BYTES, STORAGE);        // `made` in refine.wgsl: for bricks that get splats
    const frame = own(structLayout(COMMON, 'Frame').size, UNIFORM);
    const gis = createEmptyGisResources(gpu);
    const lists = own(AT_ONCE * listSize(), STORAGE), which = own(parts * 256, UNIFORM | COPY_DST), back = own(192, MAP_READ | COPY_DST);
    const [main, count, recall, refine] = await Promise.all([
        computeProgram(gpu, 'check-again', { constants: { MISSING: 1 } }), computeProgram(gpu, 'check-again', { entry: 'order' }),
        computeProgram(gpu, 'gather', { entry: 'recall' }), computeProgram(gpu, 'refine'),
    ]);
    const { from, places } = ground.spare;
    for (let k = 0; k < parts; k++) device.queue.writeBuffer(which, k * 256, new Uint32Array([k * AT_ONCE, AT_ONCE, from, places]));
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(nodes, 0, whole, 0, nodes.size);
    const pass = encoder.beginComputePass();
    const run = (program: GPUComputePipeline, group: GPUBindGroup, size: number | null): void => {
        pass.setPipeline(program);
        pass.setBindGroup(0, group);
        if (size === null) pass.dispatchWorkgroupsIndirect(tally, 0); else pass.dispatchWorkgroups(size);
    };
    const counted = bind(gpu, count, null, null, null, tally, null, null, found);
    const recalled = bind(gpu, recall, lists, nodes, null, null, stock);
    const made = bind(gpu, refine, lists, field, frame, unused, null, gis.demView, gis.maskView, gis.sampler, gis.lidarView, gis.earthDemView);
    for (let k = 0; k < parts; k++) {
        run(main, bind(gpu, main, { buffer: which, offset: k * 256, size: 16 }, nodes, lists, tally, null, null, found, stock, null, whole), AT_ONCE / 64);
        run(count, counted, 1);
        run(recall, recalled, null);
        run(refine, made, null);
    }
    pass.end();
    encoder.copyBufferToBuffer(tally, 0, back, 0, 192);
    device.queue.submit([encoder.finish()]);
    await back.mapAsync(GPUMapMode.READ);
    const [, , , missing, , , , lost] = new Uint32Array(back.getMappedRange().slice(0));
    gis.destroy();
    for (const buffer of [found, tally, lists, which, back, unused, frame]) buffer.destroy();
    if (lost! > 0 || missing! > places) throw new Error(`${lost} fields could not be made again, as their parents had none; ${missing} were let go, and the checks have room for ${places}`);
    return whole;
}
