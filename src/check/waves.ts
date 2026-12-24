/**
 * WHY: is every wave of the ground's colour in the splats, once, at every level? See check-waves.wgsl. How light a splat is follows from
 * all its waves together, so the share of each comes from a fit over thousands of splats: the least squares, solved here.
 */
import type { Gpu } from '../gpu/device.ts';
import { bind, computeProgram } from '../gpu/programs.ts';
import type { Ground } from '../world/ground.ts';

const FIRST = 22, LEVELS = 8, MOST = 65536, WAVES = 10, WORDS = WAVES + 1;

/** `shares`: of each wave from 4 mm up. Null where it cannot be told: too short to show there, or too long for the little ground of a fine level. */
export interface LevelWaves { level: number; splats: number; shares: (number | null)[] }

/** Solves a x = b, with a as rows. */
function solve(a: number[][], b: number[]): number[] {
    const n = b.length;
    for (let i = 0; i < n; i++) {
        let p = i;
        for (let k = i + 1; k < n; k++) if (Math.abs(a[k]![i]!) > Math.abs(a[p]![i]!)) p = k;
        [a[i], a[p]] = [a[p]!, a[i]!];
        [b[i], b[p]] = [b[p]!, b[i]!];
        for (let k = i + 1; k < n; k++) {
            const f = a[k]![i]! / a[i]![i]!;
            for (let j = i; j < n; j++) a[k]![j]! -= f * a[i]![j]!;
            b[k]! -= f * b[i]!;
        }
    }
    for (let i = n - 1; i >= 0; i--) {
        for (let j = i + 1; j < n; j++) b[i]! -= a[i]![j]! * b[j]!;
        b[i]! /= a[i]![i]!;
    }
    return b;
}

export async function wavesOf(gpu: Gpu, frame: GPUBuffer, ground: Ground): Promise<LevelWaves[]> {
    const { device } = gpu;
    const { STORAGE, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
    const counts = device.createBuffer({ size: LEVELS * 4, usage: STORAGE | COPY_SRC });
    const samples = device.createBuffer({ size: LEVELS * MOST * WORDS * 4, usage: STORAGE | COPY_SRC });
    const back = device.createBuffer({ size: counts.size + samples.size, usage: COPY_DST | MAP_READ });
    const program = await computeProgram(gpu, 'check-waves');
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(program);
    pass.setBindGroup(0, bind(gpu, program, frame, ground.ground!.nodes, ground.pages, ground.place, ground.look, ground.table, counts, samples));
    pass.dispatchWorkgroups(1024, Math.ceil(ground.pageCount / 1024));
    pass.end();
    encoder.copyBufferToBuffer(counts, 0, back, 0, counts.size);
    encoder.copyBufferToBuffer(samples, 0, back, counts.size, samples.size);
    device.queue.submit([encoder.finish()]);
    await back.mapAsync(GPUMapMode.READ);
    const all = back.getMappedRange().slice(0);
    const found = new Uint32Array(all, 0, LEVELS), f = new Float32Array(all, counts.size);
    for (const buffer of [counts, samples, back]) buffer.destroy();
    return Array.from({ length: LEVELS }, (_, k) => {
        const splats = Math.min(found[k]!, MOST);
        const row = (i: number): Float32Array => f.subarray((k * MOST + i) * WORDS, (k * MOST + i + 1) * WORDS);
        // Those whose waves all of the level's splats have: the shortest fade out over two levels.
        const cells = (bits: number): number => 2 ** (bits - (26 - FIRST - k));
        const shown = Array.from({ length: WAVES }, (_, bits) => bits).filter((bits) => cells(bits) >= 8);
        const n = shown.length + 1;
        const a = Array.from({ length: n }, () => new Array<number>(n).fill(0)), b = new Array<number>(n).fill(0);
        const x = new Array<number>(n).fill(1);
        for (let i = 0; i < splats; i++) {
            const s = row(i);
            shown.forEach((bits, j) => { x[j] = s[1 + bits]!; });
            for (let r = 0; r < n; r++) {
                b[r]! += x[r]! * s[0]!;
                for (let c = 0; c < n; c++) a[r]![c]! += x[r]! * x[c]!;
            }
        }
        const share = splats > 1000 ? solve(a, b) : null;
        // The sums at the corners take over at 64 cells, on every level.
        const told = (bits: number): boolean => share !== null && shown.includes(bits) && cells(bits) <= 128;
        return { level: FIRST + k, splats, shares: Array.from({ length: WAVES }, (_, bits) => (told(bits) ? share![shown.indexOf(bits)]! : null)) };
    });
}
