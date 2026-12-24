/**
 * WHY: the scene of step 1, a field of marbles. They are lit, they overlap, they can be seen from far
 * and from close, and their number follows from how many splats are wanted.
 */
import type { Gpu } from '../gpu/device.ts';
import { Records, structLayout } from '../gpu/layout.ts';
import { COMMON, bind, computeProgram, shaderText } from '../gpu/programs.ts';
import type { Scene } from './scene.ts';

export const PAGE_SPLATS = 256;
const SPREAD = 3.15;            // metres between neighbours in the field
const GOLDEN = Math.PI * (3 - Math.sqrt(5));

/** Base colour, vein colour (linear light), roughness. */
const KINDS: readonly (readonly [readonly number[], readonly number[], number])[] = [
    [[0.015, 0.060, 0.190], [0.820, 0.560, 0.170], 0.16],   // lapis and gold
    [[0.780, 0.740, 0.660], [0.200, 0.080, 0.050], 0.24],   // ivory and rust
    [[0.010, 0.140, 0.105], [0.640, 0.820, 0.560], 0.14],   // malachite
    [[0.240, 0.012, 0.018], [0.860, 0.700, 0.600], 0.20],   // red jasper
    [[0.030, 0.030, 0.036], [0.560, 0.570, 0.600], 0.12],   // black marble
    [[0.360, 0.200, 0.420], [0.900, 0.860, 0.800], 0.28],   // amethyst
];

export interface Marbles extends Scene {
    /** Metres from the middle to the outermost marble. */
    readonly extent: number;
    /** Centre and radius of each marble, for the checks. */
    readonly spheres: readonly (readonly [number, number, number, number])[];
}

export interface MarbleSpec { readonly centre: readonly [number, number, number]; readonly radius: number; readonly edge: number; readonly kind: number }

/** A disc of marbles in a golden spiral, on a slow swell. Each has 6 x edge x edge pages. */
export function marbleField(splats: number): MarbleSpec[] {
    const wanted = Math.max(1, Math.round(splats / PAGE_SPLATS));
    const field: MarbleSpec[] = [{ centre: [0, 3.2, 0], radius: 4.2, edge: Math.min(16, Math.max(1, Math.floor(Math.sqrt(wanted / 24)))), kind: 0 }];
    let pages = 6 * field[0]!.edge ** 2;
    for (let i = 1; pages < wanted; i++) {
        const pick = Math.abs(Math.sin(i * 12.9898) * 43758.5453) % 1;
        const edge = Math.min(pick > 0.93 ? 6 : pick > 0.72 ? 5 : pick > 0.34 ? 4 : 3, Math.max(1, Math.floor(Math.sqrt((wanted - pages) / 6))));
        const away = SPREAD * Math.sqrt(i + 2.4);
        const turn = i * GOLDEN;
        const radius = 0.26 * edge;
        const swell = 1.7 * Math.sin(away * 0.21) * Math.cos(turn * 0.5 + away * 0.04);
        field.push({ centre: [Math.cos(turn) * away, swell + radius, Math.sin(turn) * away], radius, edge, kind: i % KINDS.length });
        pages += 6 * edge ** 2;
    }
    return field;
}

export async function buildMarbles(gpu: Gpu, specs: readonly MarbleSpec[]): Promise<Marbles> {
    const { device } = gpu;
    const marbles = new Records(structLayout(shaderText('marbles'), 'Marble'), specs.length);
    const patches: number[] = [];
    specs.forEach((m, i) => {
        const [base, vein, rough] = KINDS[m.kind % KINDS.length]!;
        marbles.set('centre', m.centre, i);
        marbles.set('radius', m.radius, i);
        marbles.set('base', base, i);
        marbles.set('vein', vein, i);
        marbles.set('rough', rough, i);
        marbles.set('seed', (i * 0.61803398875) % 1, i);
        for (let face = 0; face < 6; face++) {
            for (let y = 0; y < m.edge; y++) {
                for (let x = 0; x < m.edge; x++) patches.push(i, face | (x << 4) | (y << 12) | (m.edge << 20));
            }
        }
    });
    const pageCount = patches.length / 2;
    const splatCount = pageCount * PAGE_SPLATS;

    const own = (label: string, size: number): GPUBuffer =>
        device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const filled = (label: string, data: ArrayBuffer | Uint32Array<ArrayBuffer>): GPUBuffer => {
        const buffer = device.createBuffer({ label, size: data.byteLength, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
        new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data instanceof ArrayBuffer ? data : data.buffer));
        buffer.unmap();
        return buffer;
    };
    const marbleBuffer = filled('marbles', marbles.bytes);
    const patchBuffer = filled('patches', new Uint32Array(patches));
    const pages = own('pages', pageCount * structLayout(COMMON, 'Page').size);
    // Marbles never slide from a parent, so nothing lies behind the places. Shade still reads there once a pixel,
    // scaled by zero: past the end that reads some word of the buffer (WebGPU's bounds rule), and any word is safe.
    const place = own('place', splatCount * 4);
    const look = own('look', splatCount * 8);
    // The four chunks of each page lie side by side. First the page of each, then the chunks of each page, with room for eight.
    const owners = filled('owners', Uint32Array.from({ length: pageCount * 12 }, (_, i) => {
        const at = i - pageCount * 4;
        return at < 0 ? i >> 2 : (at >> 3) * 4 + (at & 3);
    }));

    const program = await computeProgram(gpu, 'marbles');
    const encoder = device.createCommandEncoder({ label: 'make marbles' });
    const pass = encoder.beginComputePass({ label: 'make marbles' });
    pass.setPipeline(program);
    pass.setBindGroup(0, bind(gpu, program, marbleBuffer, patchBuffer, pages, place, look));
    pass.dispatchWorkgroups(256, Math.ceil(pageCount / 256));
    pass.end();
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    marbleBuffer.destroy();
    patchBuffer.destroy();

    return {
        pageCount, unit: 1 / 65536, splatCount, pages, place, look, table: owners, chunkCount: pageCount * 4,
        extent: Math.max(...specs.map((m) => Math.hypot(m.centre[0], m.centre[2]) + m.radius)),
        spheres: specs.map((m) => [...m.centre, m.radius] as const),
        destroy: () => { for (const b of [pages, place, look, owners]) b.destroy(); },
    };
}
