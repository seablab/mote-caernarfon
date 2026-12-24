/**
 * WHY: proves the passes against answers worked out another way. The marbles are exact spheres, so for
 * every pixel the true surface, owner and depth are known, and a hole cannot hide in a nice picture.
 */
import { Camera, type Vec3 } from '../camera.ts';
import { createEmptyGisResources } from '../gis/terrainData.ts';
import { openGpu, slowCardHint, type Gpu } from '../gpu/device.ts';
import { Governor } from '../gpu/governor.ts';
import { DEFAULT_LOOK, Renderer, type Pops } from '../gpu/frame.ts';
import { Records, structLayout } from '../gpu/layout.ts';
import { COMMON, bind, computeProgram, shaderText } from '../gpu/programs.ts';
import { makeAgain, openTwins, refineElsewhere, wholeNodes } from './again.ts';
import { hullHoldsTight } from './hull.ts';
import { chartChecks } from './charts.ts';
import { lightChecks } from './light.ts';
import { upscaleChecks } from './upscale.ts';
import { wavesOf } from './waves.ts';
import { PAGE_SPLATS, buildMarbles, marbleField, type MarbleSpec, type Marbles } from '../scene/marbles.ts';
import { FIELD_BYTES, MADE_BYTES, RADIUS, buildGround, type Ground } from '../world/ground.ts';
import { Walker, lookingSoon } from '../world/walker.ts';

interface Outcome { name: string; pass: boolean; detail: string }
const outcomes: Outcome[] = [];

/** `npm run check -- flight` runs only the checks with that word in their name. */
const only = new URLSearchParams(location.search).get('only')?.toLowerCase();

async function check(name: string, run: () => Promise<string>): Promise<void> {
    if (only && !only.split('|').some((w) => name.toLowerCase().includes(w))) return;
    let outcome: Outcome;
    const began = performance.now();
    try {
        outcome = { name, pass: true, detail: await run() };
    } catch (error) {
        outcome = { name, pass: false, detail: error instanceof Error ? error.message : String(error) };
    }
    outcome.detail += ` (${((performance.now() - began) / 1000).toFixed(0)} s)`;
    outcomes.push(outcome);
    const line = document.createElement('li');
    line.textContent = `${outcome.pass ? 'pass' : 'FAIL'}  ${name}: ${outcome.detail}`;
    document.getElementById('list')?.append(line);
}

function must(ok: boolean, otherwise: string): void {
    if (!ok) throw new Error(otherwise);
}

async function read(gpu: Gpu, buffer: GPUBuffer, bytes = buffer.size): Promise<ArrayBuffer> {
    const back = gpu.device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = gpu.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, back, 0, bytes);
    gpu.device.queue.submit([encoder.finish()]);
    await back.mapAsync(GPUMapMode.READ);
    const copy = back.getMappedRange().slice(0);
    back.destroy();
    return copy;
}

/** A repeatable random number, so a failure can be run again. */
function dice(seed: number): () => number {
    let s = seed >>> 0;
    return () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 4294967296;
    };
}

/** Every field of a struct, written by the host, must reach the shader in its own place. */
async function recordArrives(gpu: Gpu, name: string): Promise<string> {
    const layout = structLayout(COMMON, name);
    const record = new Records(layout);
    const expected: number[] = [];
    const reads: string[] = [];
    let slot = 0;
    for (const [field, f] of Object.entries(layout.fields)) {
        const values = Array.from({ length: f.words }, () => 3 + expected.push(0));
        values.forEach((v, i) => {
            expected[slot + i] = v;
            const part = f.words === 1 ? `R.${field}` : `R.${field}[${i}]`;
            reads.push(`out[${slot + i}] = ${f.whole ? `f32(${part})` : part};`);
        });
        record.set(field, f.words === 1 ? values[0]! : values);
        slot += f.words;
    }
    const { device } = gpu;
    const source = device.createBuffer({ size: layout.size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(source, 0, record.bytes);
    const out = device.createBuffer({ size: slot * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const module = device.createShaderModule({
        code: `${COMMON}\n@group(0) @binding(0) var<storage, read> R : ${name};\n@group(0) @binding(1) var<storage, read_write> out : array<f32>;\n`
            + `@compute @workgroup_size(1) fn main() { ${reads.join(' ')} }`,
    });
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: source } }, { binding: 1, resource: { buffer: out } }],
    }));
    pass.dispatchWorkgroups(1);
    pass.end();
    device.queue.submit([encoder.finish()]);
    const got = new Float32Array(await read(gpu, out));
    const wrong = expected.findIndex((v, i) => got[i] !== v);
    must(wrong < 0, `number ${wrong} of ${name} arrived as ${got[wrong]}, not ${expected[wrong]}`);
    return `${Object.keys(layout.fields).length} fields, ${layout.size} bytes`;
}

/**
 * The fields are halves, two to a word, on every card, rounded by `nearest_half` (field.wgsl) before they are packed. They
 * must round as a cast to f16 does, to the nearest and ties to even, or the world is not the one made with f16: it was not,
 * with the card's own packing alone. Against Math.f16round, for every half up to the largest weight, the points halfway
 * between two and the floats just either side of those.
 */
async function halvesRound(gpu: Gpu): Promise<string> {
    const own = (Math as unknown as { f16round?: (x: number) => number }).f16round;
    must(typeof own === 'function', 'this browser has no Math.f16round to check against');
    const f16round = own!;
    const half = (bits: number): number => {
        const e = (bits >> 10) & 31, f = bits & 1023;
        return e === 0 ? f * 2 ** -24 : (1 + f / 1024) * 2 ** (e - 15);
    };
    const asked: number[] = [];
    for (let bits = 0; half(bits + 1) <= 64; bits++) {
        const a = half(bits), b = half(bits + 1), mid = (a + b) / 2;
        for (const v of [a, mid, Math.fround(mid * (1 - 2 ** -20)), Math.fround(mid * (1 + 2 ** -20))]) asked.push(v, -v);
    }
    const count_ = asked.length;
    const values = new Float32Array(asked);
    const { device } = gpu;
    const input = device.createBuffer({ size: values.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(input, 0, values);
    const out = device.createBuffer({ size: values.byteLength * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const module = device.createShaderModule({
        code: `${COMMON}\n${shaderText('field')}\n@group(0) @binding(0) var<storage, read> asked : array<f32>;\n`
            + '@group(0) @binding(1) var<storage, read_write> got : array<vec2f>;\n'
            + '@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {\n'
            + '    if (id.x >= arrayLength(&asked)) { return; }\n'
            + '    let v = asked[id.x];\n'
            + '    got[id.x] = vec2f(unpack2x16float(pack2x16float(vec2f(nearest_half(v), 0.0))).x, unpack2x16float(pack2x16float(vec2f(v, 0.0))).x);\n'
            + '}',
    });
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: input } }, { binding: 1, resource: { buffer: out } }],
    }));
    pass.dispatchWorkgroups(Math.ceil(count_ / 256));
    pass.end();
    device.queue.submit([encoder.finish()]);
    const got = new Float32Array(await read(gpu, out));
    input.destroy();
    out.destroy();
    let wrong = -1, alone = 0;
    for (let i = 0; i < count_; i++) {
        const want = f16round(values[i]!);
        if (got[2 * i] !== want && wrong < 0) wrong = i;
        if (got[2 * i + 1] !== want) alone++;
    }
    must(wrong < 0, `${values[wrong]} was kept as ${got[2 * wrong]}, not ${f16round(values[wrong]!)}`);
    return `${count_} values round as f16 does; the card's packing alone rounds ${alone} of them otherwise`;
}

/**
 * The coarsest bricks hold the round world, in cells of 262 km. A weight rounded the other way there moves the ground by metres, and
 * every place the checks know is then another. So each weight near the surface must be the half nearest to the truth, on any card.
 */
async function worldIsRound(gpu: Gpu): Promise<string> {
    const { device } = gpu;
    const f16round = (Math as unknown as { f16round: (x: number) => number }).f16round;
    const side = 19, halves = FIELD_BYTES / 2, roots = 64, cell = 262144;
    const { STORAGE, COPY_DST, COPY_SRC } = GPUBufferUsage;
    const own = (size: number): GPUBuffer => device.createBuffer({ size, usage: STORAGE | COPY_DST | COPY_SRC });
    const field = own(FIELD_BYTES), fresh = own(roots * FIELD_BYTES), lists = own(roots * LIST_BYTES), made = own(MADE_BYTES);
    const frame = device.createBuffer({ size: structLayout(COMMON, 'Frame').size, usage: GPUBufferUsage.UNIFORM });
    const emptyGis = createEmptyGisResources(gpu);
    const job = new Records(structLayout(shaderText('forest'), 'Job'));
    const place = (k: number): Vec3 => [(k & 3) - 2, (k >> 2 & 3) - 2, (k >> 4) - 2];
    for (let k = 0; k < roots; k++) {
        job.set('target_', k);
        job.set('source', 0xffffffff);
        job.set('at', place(k));
        device.queue.writeBuffer(lists, k * LIST_BYTES, job.bytes);
    }
    const program = await refineElsewhere(gpu);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(program);
    pass.setBindGroup(0, bind(gpu, program, lists, field, frame, made, fresh, emptyGis.demView, emptyGis.maskView, emptyGis.sampler, emptyGis.lidarView, emptyGis.earthDemView));
    pass.dispatchWorkgroups(roots);
    pass.end();
    device.queue.submit([encoder.finish()]);
    const got = new Float16Array(await read(gpu, fresh));
    emptyGis.destroy();
    for (const buffer of [field, fresh, lists, made, frame]) buffer.destroy();
    let asked = 0, wrong = 0, worst = 0;
    for (let k = 0; k < roots; k++) {
        for (let i = 0; i < side ** 3; i++) {
            const [x, y, z] = [i % side, Math.floor(i / side) % side, Math.floor(i / side ** 2)].map((u, axis) => place(k)[axis]! * 16 + u - 1) as Vec3;
            const around = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]].reduce((sum, [a, b, c]) => sum + Math.hypot(x + a!, y + b!, z + c!), 0);
            const want = f16round(2 * Math.hypot(x, y, z) - around / 6 - RADIUS / cell);
            if (Math.abs(want) >= 4) continue;
            asked++;
            const off = Math.abs(got[k * halves + i]! - want);
            if (off > 0) wrong++;
            worst = Math.max(worst, off * cell);
        }
    }
    must(asked > 50_000, `only ${asked} weights near the surface, the check proves nothing`);
    must(wrong === 0, `${wrong} of ${asked.toLocaleString('en-GB')} weights near the surface are rounded wrong, by up to ${worst.toFixed(0)} m`);
    return `${asked.toLocaleString('en-GB')} weights near the surface, each the nearest there is`;
}

/**
 * Far from the surface a brick gets no detail, so there refine.wgsl must give back its parent's surface and nothing else: a sum over
 * 3 x 3 x 3 of the parent's weights, worked out here the plain way. For weights kept as halves these sums need no rounding before
 * the last, so they must be the same to the bit, in whatever order the pass adds them up. By both its programs.
 */
async function refinesExactly(gpu: Gpu): Promise<string> {
    const { device } = gpu;
    const f16round = (Math as unknown as { f16round: (x: number) => number }).f16round;
    const side = 19, words = FIELD_BYTES / 4, parents = 4, kids = parents * 8;
    const half = (bits: number): number => (bits & 1023 | 1024) * 2 ** ((bits >> 10 & 31) - 25) * (bits >> 15 ? -1 : 1);
    const roll = dice(19);
    const halves = new Uint16Array(parents * words * 2);
    // From 4.25 to 29 or 60 cells away, in the air for two of them, in the ground for the others.
    for (let i = 0; i < halves.length; i++) {
        const parent = Math.floor(i / (words * 2)), most = parent & 1 ? 0x4f40 : 0x5380;
        halves[i] = 0x4440 + Math.floor(roll() * (most - 0x4440)) | (parent & 2 ? 0x8000 : 0);
    }
    const { STORAGE, COPY_DST, COPY_SRC } = GPUBufferUsage;
    const own = (size: number): GPUBuffer => device.createBuffer({ size, usage: STORAGE | COPY_DST | COPY_SRC });
    const field = own(halves.byteLength), fresh = own(2 * kids * FIELD_BYTES), lists = own(2 * kids * LIST_BYTES), made = own(MADE_BYTES);
    const frame = device.createBuffer({ size: structLayout(COMMON, 'Frame').size, usage: GPUBufferUsage.UNIFORM });
    const emptyGis = createEmptyGisResources(gpu);
    device.queue.writeBuffer(field, 0, halves);
    const job = new Records(structLayout(shaderText('forest'), 'Job'));
    for (let k = 0; k < 2 * kids; k++) {
        const octant = k & 7, up = 2 * Math.floor(RADIUS / 8);     // bricks of level 20 are 4 m wide
        job.set('target_', k);
        job.set('source', k % kids >> 3);
        job.set('octant', octant);
        job.set('level', 20);
        job.set('at', [octant & 1, up + (octant >> 1 & 1), octant >> 2]);
        device.queue.writeBuffer(lists, k * LIST_BYTES, job.bytes);
    }
    const programs = await Promise.all([refineElsewhere(gpu), refineElsewhere(gpu, { LIST_BASE: kids, HALVES: 1 })]);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    programs.forEach((program, k) => {
        pass.setPipeline(program);
        pass.setBindGroup(0, bind(gpu, program, lists, field, frame, made, fresh, emptyGis.demView, emptyGis.maskView, emptyGis.sampler, emptyGis.lidarView, emptyGis.earthDemView));
        pass.dispatchWorkgroups(kids * (k + 1));
    });
    pass.end();
    device.queue.submit([encoder.finish()]);
    const got = new Uint16Array(await read(gpu, fresh));
    emptyGis.destroy();
    for (const buffer of [field, fresh, lists, made, frame]) buffer.destroy();
    // Of each weight along an axis: the first of the parent's it is made from, and their shares.
    const from = Array.from({ length: side }, (_, u) => (u - 1 >> 1) + (u - 1 & 1)), shares = [[1 / 8, 6 / 8, 1 / 8], [1 / 2, 1 / 2]];
    let wrong = 0, first = '';
    for (let k = 0; k < kids; k++) {
        const start = (k >> 3) * words * 2, half_ = [k & 1, k >> 1 & 1, k >> 2 & 1].map((v) => v * 8);
        for (let i = 0; i < side ** 3; i++) {
            const u = [i % side, Math.floor(i / side) % side, Math.floor(i / side ** 2)];
            const [ax, ay, az] = u.map((v) => shares[v - 1 & 1]!) as [number[], number[], number[]];
            const at = u.map((v, axis) => half_[axis]! + from[v]!);
            let sum = 0;
            for (let z = 0; z < az.length; z++) for (let y = 0; y < ay.length; y++) for (let x = 0; x < ax.length; x++) {
                sum += ax[x]! * ay[y]! * az[z]! * half(halves[start + at[0]! + x + side * (at[1]! + y + side * (at[2]! + z))]!);
            }
            const want = f16round(Math.max(-60, Math.min(60, 2 * sum)));
            for (const by of [0, 1]) {
                const have = half(got[(by * kids + k) * words * 2 + i]!);
                if (have !== want && wrong++ === 0) first = `${have}, not ${want}, at ${u} of octant ${k & 7}, by program ${by}`;
            }
        }
    }
    must(wrong === 0, `${wrong} weights are wrong, the first of them ${first}`);
    return `${(kids * side ** 3).toLocaleString('en-GB')} weights in all 8 octants, by both programs`;
}

/** On a laptop with two cards the browser may draw on the slow one: the panel says so for Intel and AMD without 64-bit atomics. */
function slowCardIsNamed(): string {
    for (const vendor of ['intel', 'amd']) {
        const text = slowCardHint(vendor, true, false);
        must(text.includes('built-in one') && text.includes('High performance'), `${vendor} without 64-bit atomics, on Windows: "${text}"`);
        const elsewhere = slowCardHint(vendor, false, false);
        must(elsewhere.includes('built-in one') && !elsewhere.includes('Windows'), `${vendor} without 64-bit atomics, elsewhere: "${elsewhere}"`);
        must(slowCardHint(vendor, true, true) === '', `${vendor} with 64-bit atomics is called slow`);
    }
    for (const vendor of ['apple', 'nvidia', 'qualcomm', '']) must(slowCardHint(vendor, true, false) === '', `"${vendor}" is taken for a built-in card`);
    return 'Intel and AMD without 64-bit atomics, with the way to change it on Windows; not Apple, not NVIDIA';
}

/**
 * nearest32.wgsl and ties.wgsl, as they are, must leave in every pixel what a 64-bit maximum would: the nearest splat, and of
 * equally near ones the largest number. A million writers at once on few pixels, from a loop as in splat.wgsl and from
 * triangles as in wide.wgsl. Runs on every card, so a card with 64-bit atomics watches over those without.
 */
async function nearestInTwoWords(gpu: Gpu): Promise<string> {
    const { device } = gpu;
    const { STORAGE, UNIFORM, COPY_SRC, COPY_DST } = GPUBufferUsage;
    const side = 64, pixels = side * side, groups = 4096, each = 4, loops = groups * 64 * each, squares = 256, room = 1 << 16;
    const code = `
@group(0) @binding(0) var<storage, read_write> seen : array<Pixel>;
@group(0) @binding(1) var<uniform> job : vec4u;      // seed, how many depths, how many pixels are fought over
${shaderText('nearest32')}
fn hash(x: u32) -> u32 { let v = (x ^ (x >> 16u)) * 0x45d9f3bu; let w = (v ^ (v >> 16u)) * 0x45d9f3bu; return w ^ (w >> 16u); }
// Number 0 is the nearest of all: a pixel that holds it must not look like an empty one.
fn near(id: u32) -> f32 { return bitcast<f32>(0x3f000000u + select(hash(id ^ job.x) % job.y, job.y, id == 0u)); }
@compute @workgroup_size(64) fn loops(@builtin(global_invocation_id) g: vec3u) {
    for (var k = 0u; k < ${each}u; k++) { let id = g.x * ${each}u + k; offer(hash(id + job.x) % job.z, id, near(id)); }
}
struct Square { @builtin(position) at : vec4f, @location(0) @interpolate(flat) id : u32 }
@vertex fn corner(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Square {
    let q = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0))[v];
    return Square(vec4f(q, 0.5, 1.0), ${loops}u + i);
}
@fragment fn show(in: Square, @builtin(sample_mask) covered: u32) {
    if (covered == 0u) { return; }
    let p = vec2u(in.at.xy);
    offer(p.y * ${side}u + p.x, in.id, near(in.id));
}`;
    const module = device.createShaderModule({ code });
    const [byLoop, bySquare, even] = await Promise.all([
        device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'loops' } }),
        device.createRenderPipelineAsync({
            layout: 'auto', vertex: { module, entryPoint: 'corner' },
            fragment: { module, entryPoint: 'show', targets: [{ format: 'r8unorm', writeMask: 0 }] },
        }),
        computeProgram(gpu, 'ties'),
    ]);
    const own = (size: number, usage: number): GPUBuffer => device.createBuffer({ size, usage });
    const seen = own(pixels * 8, STORAGE | COPY_SRC | COPY_DST), job = own(16, UNIFORM | COPY_DST), ties = own(4 + room * 12, STORAGE | COPY_SRC | COPY_DST);
    const target = device.createTexture({ size: [side, side], format: 'r8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const none = Array.from({ length: 7 }, () => null);
    const loopGroup = bind(gpu, byLoop, seen, job, ...none, ties), squareGroup = bind(gpu, bySquare, seen, job, ...none, ties), evenGroup = bind(gpu, even, seen, ties);

    const hash = (x: number): number => {
        const v = Math.imul(x ^ (x >>> 16), 0x45d9f3b), w = Math.imul(v ^ (v >>> 16), 0x45d9f3b);
        return (w ^ (w >>> 16)) >>> 0;
    };
    const roll = dice(64);
    let further = 0, other = 0, listed = 0;
    const cases = [...Array.from({ length: 40 }, () => [1 << 24, 1]), [1 << 24, 16], [1 << 24, pixels], [1 << 12, pixels], [1 << 12, pixels]] as [number, number][];
    for (const [depths, fought] of cases) {
        const seed = Math.floor(roll() * 2 ** 32);
        device.queue.writeBuffer(job, 0, new Uint32Array([seed, depths, fought, 0]));
        const encoder = device.createCommandEncoder();
        encoder.clearBuffer(seen);
        encoder.clearBuffer(ties);
        const loop = encoder.beginComputePass();
        loop.setPipeline(byLoop);
        loop.setBindGroup(0, loopGroup);
        loop.dispatchWorkgroups(groups);
        loop.end();
        const draw = encoder.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'discard' }] });
        draw.setPipeline(bySquare);
        draw.setBindGroup(0, squareGroup);
        draw.draw(6, squares);
        draw.end();
        const last = encoder.beginComputePass();
        last.setPipeline(even);
        last.setBindGroup(0, evenGroup);
        last.dispatchWorkgroups(room / 64);
        last.end();
        device.queue.submit([encoder.finish()]);

        const near = new Uint32Array(pixels), number = new Uint32Array(pixels);
        const offer = (pixel: number, id: number): void => {
            const key = 0x3f000000 + (id === 0 ? depths : hash(id ^ seed) % depths);
            if (key > near[pixel]! || (key === near[pixel] && id > number[pixel]!)) { near[pixel] = key; number[pixel] = id; }
        };
        for (let id = 0; id < loops; id++) offer(hash(id + seed) % fought, id);
        for (let i = 0; i < squares; i++) for (let p = 0; p < pixels; p++) offer(p, loops + i);
        const got = new Uint32Array(await read(gpu, seen));
        for (let p = 0; p < pixels; p++) {
            if (got[p * 2 + 1] !== near[p]) further++;
            else if ((got[p * 2]! & 0x7fffffff) !== number[p]) other++;
        }
        const [count_] = new Uint32Array(await read(gpu, ties, 4));
        must(count_! <= room, `${count_} ties do not fit the check's list of ${room}`);
        listed += count_!;
    }
    for (const b of [seen, job, ties, target]) b.destroy();
    const report = `${further} pixels with the wrong depth, ${other} with the wrong splat, ${listed.toLocaleString('en-GB')} ties, in ${cases.length} rounds of ${(loops + squares * pixels).toLocaleString('en-GB')} writes`;
    must(further === 0 && other === 0 && listed > 0, report);
    return report;
}

/** Places, and heights above the sea, at the true distance from the world's middle, against sums in 64 bits. */
async function placesHold(gpu: Gpu): Promise<string> {
    const roll = dice(5), count_ = 40000, step = 1 / 256;
    const layout = structLayout(shaderText('check-places'), 'Case');
    const cases = new Records(layout, count_);
    const truth: { rel: number[]; high: number; away: number; rest: number }[] = [];
    for (let i = 0; i < count_; i++) {
        const up = unit([roll() - 0.5, roll() - 0.5, roll() - 0.5]);
        const eye = along(up, RADIUS + 0.3 * 10 ** (roll() * 5.5));
        const away = 0.1 * 10 ** (roll() * 8);
        const way = along(unit([roll() - 0.5, roll() - 0.5, roll() - 0.5]), away);
        const eyeAt = eye.map((v) => Math.floor(v / step)), at = eye.map((v, k) => Math.floor((v + way[k]!) / step));
        if (at.some((v) => Math.abs(v) > 2 ** 31 - 2)) { at.splice(0, 3, ...eyeAt); }
        const eyeRest = eye.map((v, k) => Math.fround(v - eyeAt[k]! * step)), rest = [0, 1, 2].map(() => Math.fround(roll() * (i % 4 === 0 ? 2 * 10 ** (roll() * 6) : 3)));
        cases.set('eye_at', eyeAt, i);
        cases.set('at', at, i);
        cases.set('rest', rest, i);
        (['eye_x', 'eye_y', 'eye_z'] as const).forEach((name, k) => cases.set(name, eyeRest[k]!, i));
        const p = at.map((v, k) => v * step + rest[k]!);
        const rel = p.map((v, k) => v - eyeAt[k]! * step - eyeRest[k]!);
        truth.push({ rel, high: Math.hypot(...p) - RADIUS, away: Math.hypot(...rel), rest: Math.hypot(...rest) });
    }
    const program = await computeProgram(gpu, 'check-places');
    const source = gpu.device.createBuffer({ size: cases.bytes.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    gpu.device.queue.writeBuffer(source, 0, cases.bytes);
    const answers = gpu.device.createBuffer({ size: count_ * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const encoder = gpu.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(program);
    pass.setBindGroup(0, bind(gpu, program, source, answers));
    pass.dispatchWorkgroups(Math.ceil(count_ / 64));
    pass.end();
    gpu.device.queue.submit([encoder.finish()]);
    const got = new Float32Array(await read(gpu, answers));
    // How far off a thing looks, in pixels of a 1440-line picture.
    const pixels = truth.map((t, i) => Math.hypot(...t.rel.map((v, k) => v - got[i * 4 + k]!)) / t.away * 1247);
    // In a brick of hundreds of kilometres a splat's own place is good to a tenth of a metre, and so is its height.
    const heights = truth.flatMap((t, i) => (Math.abs(t.high) < 20000 ? [{ off: Math.abs(t.high - got[i * 4 + 3]!), rest: t.rest }] : []));
    const worst = Math.max(...pixels), tall = Math.max(...heights.filter((h) => h.rest < 10).map((h) => h.off));
    const wide = heights.filter((h) => h.rest > 1e5);
    const tallWide = Math.max(...wide.map((h) => h.off));
    // The same the plain way: 32-bit metres from the middle.
    const plain = Math.max(...truth.slice(0, 2000).map((t) => (t.away < 10 ? 0.5 / t.away * 1247 : 0)));
    const report = `at most ${worst.toFixed(4)} pixels off in ${count_.toLocaleString('en-GB')} places (in plain 32-bit metres it would be ${plain.toFixed(0)}), heights at most ${(tall * 1000).toFixed(1)} mm off, and ${tallWide.toFixed(2)} m in bricks of hundreds of kilometres`;
    must(heights.length > 10000 && wide.length > 50 && worst < 0.01 && tall < 0.005 && tallWide < 1, report);
    return report;
}

/** The governor on cards of every kind, simulated: what a frame takes, and whether ground still arrives. */
async function governorHolds(): Promise<string> {
    const cards: [string, number, number, number][] = [      // name, ms to draw, ms to make 100 families, ms between pictures
        ['RTX 3080', 6, 0.55, 6.9], ['fast', 3, 1.2, 8.3], ['half as fast', 6, 2.4, 8.3], ['slow, 60 Hz', 9, 4, 16.7], ['fast but shared', 9, 3.5, 8.3], ['4K, 120 Hz', 15, 1.4, 8.3], ['too slow', 22, 6, 16.7],
    ];
    const said: string[] = [];
    for (const [name, draw, make, beat] of cards) {
        const g = new Governor(384);
        // `late`: a share of the bricks on screen still too coarse. The news is a few frames old, and the making pass is
        // timed as a running mean, as the timer does it.
        const run = (frames: number, late: number, noise: () => number): { ms: number[]; making: number[] } => {
            const ms: number[] = [], making: number[] = [];
            let mean = 0;
            for (let i = 0; i < frames; i++) {
                g.tick(beat);
                const m = make * g.families / 100;
                mean += (m - mean) * 0.06;
                ms.push(draw * noise() + m);
                making.push(m);
                if (ms.length > 4) g.hear(ms[ms.length - 4]!, 384, true, late, mean);
            }
            return { ms, making };
        };
        const calm = (): number => 1;
        // Ground on screen is too coarse: making gets its share even where the frame is over the beat already.
        const seen = run(600, 0.05, calm);
        const making = seen.making.slice(-300).reduce((a, b) => a + b, 0) / 300;
        // Only ground out of view: it fits what time is left, and the ground still arrives.
        const out = run(1500, 0, calm);
        const settled = out.ms.slice(-300).reduce((a, b) => a + b, 0) / 300;
        const families = out.making.slice(300).reduce((a, b) => a + b, 0) / 1200 / make * 100;
        const longest = Math.max(15, draw + make * 32 / 100 + 0.5);
        const over = out.ms.slice(300).filter((m) => m > longest).length;
        said.push(`${name}: making ${making.toFixed(1)} ms while ground on screen is late; ${settled.toFixed(1)} ms and ${Math.round(families)} families with only ground out of view`);
        // On a fast card all a frame may make takes less than that.
        must(making >= Math.min(2.4, make * 384 / 100 * 0.95), `${said.join('; ')}: ground on screen waits`);
        must(over < 12, `${said.join('; ')}: ${over} of 1200 frames took more than ${longest.toFixed(1)} ms`);
        must(families >= 31, `${said.join('; ')}: too little ground is made`);
        // A card shared with something that comes and goes: the making follows, and never stops.
        const roll = dice(9);
        const shared = run(2000, 0, () => 1 + 0.8 * roll() * 0.5);
        must(shared.making.every((m) => m >= make * 31 / 100), `${said.join('; ')}: making stopped on a shared card`);
    }
    return said.join('; ');
}

/** No splat of rough ground may shine, from wherever it is seen. */
async function noGlare(gpu: Gpu, renderer: Renderer): Promise<string> {
    const program = await computeProgram(gpu, 'check-light');
    renderer.frame(new Camera().view(), null);          // puts the sun in the frame's record
    const tally = gpu.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const encoder = gpu.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(program);
    pass.setBindGroup(0, bind(gpu, program, renderer.uniform, tally));
    pass.dispatchWorkgroups(1024, 16);
    pass.end();
    gpu.device.queue.submit([encoder.finish()]);
    const back = await read(gpu, tally);
    tally.destroy();
    const [tried, broken, glaring] = new Uint32Array(back);
    const brightest = new Float32Array(back)[3]!;
    const report = `${(tried! / 1e6).toFixed(0)} million tried, ${broken} broken, ${glaring} far too bright, brightest ${brightest.toFixed(2)}`;
    must(brightest > 0.8, `${report}: there was no sun`);
    must(tried! > 1e7 && broken === 0 && glaring === 0, report);
    return report;
}

interface Splats {
    readonly at: Float32Array;          // x, y, z in metres
    readonly owner: Uint32Array;        // marble of each page
    readonly spacing: Float32Array;     // of each page
}

async function unpack(gpu: Gpu, scene: Marbles): Promise<Splats> {
    const layout = structLayout(COMMON, 'Page');
    const words = layout.size / 4;
    const bytes = await read(gpu, scene.pages);
    const f = new Float32Array(bytes);
    const u = new Uint32Array(bytes);
    const whole = new Int32Array(bytes);
    const field = (name: string): number => layout.fields[name]!.offset / 4;
    const place = new Uint32Array(await read(gpu, scene.place));
    const at = new Float32Array(scene.splatCount * 3);
    const owner = new Uint32Array(scene.pageCount);
    const spacing = new Float32Array(scene.pageCount);
    for (let page = 0; page < scene.pageCount; page++) {
        const o = page * words;
        owner[page] = u[o + field('owner')]!;
        spacing[page] = f[o + field('spacing')]!;
        for (let i = 0; i < PAGE_SPLATS; i++) {
            const w = place[page * PAGE_SPLATS + i]!;
            for (let k = 0; k < 3; k++) {
                at[(page * PAGE_SPLATS + i) * 3 + k] = whole[o + field('origin') + k]! * scene.unit + f[o + field('size')]! * ((((w >>> (8 * k)) & 255) + 0.5) / 256);
            }
        }
    }
    return { at, owner, spacing };
}

/** The largest share of a page left bare when only its first splats are drawn, over several lengths. */
function barest(scene: Marbles, splats: Splats, radius: number): { worst: number; worstAt: number } {
    const roll = dice(11);
    let worst = 0;
    let worstAt = 256;
    for (const length of [8, 16, 23, 40, 64, 101, 160, 256]) {
        let bare = 0;
        let tried = 0;
        for (let t = 0; t < 60; t++) {
            const page = Math.floor(roll() * scene.pageCount);
            const reach = radius * splats.spacing[page]! * Math.sqrt(PAGE_SPLATS / length);
            const base = page * PAGE_SPLATS * 3;
            for (let s = 0; s < 40; s++) {
                // A point between four splats of the page, so it always lies inside the patch.
                const weights = [roll(), roll(), roll(), roll()];
                const sum = weights.reduce((a, b) => a + b);
                const p = [0, 0, 0];
                for (const w of weights) {
                    const i = base + Math.floor(roll() * PAGE_SPLATS) * 3;
                    for (let k = 0; k < 3; k++) p[k]! += splats.at[i + k]! * w / sum;
                }
                // Lift it back onto the sphere: the mean of four points lies a little inside.
                const c = scene.spheres[splats.owner[page]!]!;
                const d = [p[0]! - c[0], p[1]! - c[1], p[2]! - c[2]];
                const l = Math.hypot(...d);
                const q = d.map((v, k) => c[k]! + v / l * c[3]);
                let near = Infinity;
                for (let i = 0; i < length; i++) {
                    near = Math.min(near, Math.hypot(splats.at[base + i * 3]! - q[0]!, splats.at[base + i * 3 + 1]! - q[1]!, splats.at[base + i * 3 + 2]! - q[2]!));
                }
                tried++;
                if (near > reach) bare++;
            }
        }
        const share = 100 * bare / tried;
        if (share > worst) { worst = share; worstAt = length; }
    }
    return { worst, worstAt };
}

/** Drawn at any length, a page must still cover its patch. */
function evenOrder(scene: Marbles, splats: Splats): string {
    const drawn = barest(scene, splats, 1.1);
    must(drawn.worst < 2, `with the first ${drawn.worstAt} splats ${drawn.worst.toFixed(1)} % of a page is bare`);
    // The same measure must see gaps where there are some, or a good answer means nothing.
    const small = barest(scene, splats, 0.6);
    must(small.worst > 5, `splats too small to cover still read as ${small.worst.toFixed(2)} % bare, so this test is blind`);
    return `at most ${drawn.worst.toFixed(2)} % bare at the radius in use; ${small.worst.toFixed(0)} % when splats are made too small on purpose`;
}

function onTheSphere(scene: Marbles, splats: Splats): string {
    let worst = 0;
    for (let page = 0; page < scene.pageCount; page++) {
        const c = scene.spheres[splats.owner[page]!]!;
        for (let i = 0; i < PAGE_SPLATS; i++) {
            const o = (page * PAGE_SPLATS + i) * 3;
            const off = Math.abs(Math.hypot(splats.at[o]! - c[0], splats.at[o + 1]! - c[1], splats.at[o + 2]! - c[2]) - c[3]);
            worst = Math.max(worst, off / splats.spacing[page]!);
        }
    }
    must(worst < 0.2, `a splat lies ${worst.toFixed(2)} spacings off its sphere`);
    return `all ${scene.splatCount.toLocaleString('en-GB')} splats within ${worst.toFixed(2)} of a spacing`;
}

interface Truth { owner: Int32Array; depth: Float32Array }

/** The exact picture: the nearest sphere along each pixel's ray. */
function trace(scene: Marbles, camera: Camera, width: number, height: number): Truth {
    const { eye, right, up, ahead, fov } = camera.view();
    const focal = 0.5 * height / Math.tan(fov / 2);
    const owner = new Int32Array(width * height).fill(-1);
    const depth = new Float32Array(width * height).fill(Infinity);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const a = (x + 0.5 - 0.5 * width) / focal;
            const b = (0.5 * height - y - 0.5) / focal;
            const r = [0, 1, 2].map((k) => ahead[k]! + right[k]! * a + up[k]! * b) as Vec3;
            const rr = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
            const o = y * width + x;
            scene.spheres.forEach(([cx, cy, cz, radius], i) => {
                const dx = cx - eye[0], dy = cy - eye[1], dz = cz - eye[2];
                const half = dx * r[0] + dy * r[1] + dz * r[2];
                const inside = half * half - rr * (dx * dx + dy * dy + dz * dz - radius * radius);
                if (inside < 0) return;
                const t = (half - Math.sqrt(inside)) / rr;
                if (t > 0.02 && t < depth[o]!) { depth[o] = t; owner[o] = i; }
            });
        }
    }
    return { owner, depth };
}

async function matchesSpheres(gpu: Gpu, renderer: Renderer, scene: Marbles, splats: Splats, camera: Camera): Promise<string> {
    const { width, height } = renderer;
    renderer.frame(camera.view(), null);
    const seen = await read(gpu, renderer.seen!);
    const words = new Uint32Array(seen);
    const floats = new Float32Array(seen);
    const truth = trace(scene, camera, width, height);
    let solid = 0, holes = 0, wrong = 0, spilled = 0, empty = 0;
    const errors: number[] = [];
    for (let y = 2; y < height - 2; y++) {
        for (let x = 2; x < width - 2; x++) {
            const o = y * width + x;
            const owner = truth.owner[o]!;
            let inner = owner >= 0;
            let clear = owner < 0;
            for (let v = -2; v <= 2; v++) {
                for (let u = -2; u <= 2; u++) {
                    const n = truth.owner[o + v * width + u]!;
                    if (n !== owner) inner = false;
                    if (n >= 0) clear = false;
                }
            }
            const hit = words[o * 2 + 1]! !== 0;
            if (inner) {
                solid++;
                if (!hit) { holes++; continue; }
                const number = words[o * 2]! & 0x7fffffff;      // without the mark of the 32-bit path (`NUMBER`)
                if (splats.owner[Math.floor(number / PAGE_SPLATS)] !== owner) { wrong++; continue; }
                errors.push(Math.abs(1 / floats[o * 2 + 1]! - truth.depth[o]!) / truth.depth[o]!);
            } else if (clear) {
                empty++;
                if (hit) spilled++;
            }
        }
    }
    errors.sort((a, b) => a - b);
    const p99 = errors[Math.floor(errors.length * 0.99)] ?? 1;
    const report = `${holes} holes and ${wrong} wrong marbles in ${solid.toLocaleString('en-GB')} solid pixels, `
        + `${spilled} spilled of ${empty.toLocaleString('en-GB')} empty, depth within ${(100 * p99).toFixed(2)} %`;
    must(solid > 2000, `only ${solid} solid pixels in view, the check proves nothing`);
    must(holes + wrong <= solid * 2e-4, report);
    must(spilled === 0, report);
    must(p99 < 0.02, report);
    return report;
}

/**
 * A marble must grow smoothly as the eye comes closer. The outline is compared with the exact circle at many
 * distances: what matters is not a small constant excess but that it never jumps from one distance to the next.
 */
async function keepsItsSize(gpu: Gpu, renderer: Renderer): Promise<string> {
    const scene = await buildMarbles(gpu, [{ centre: [0, 0, 0], radius: 1.04, edge: 4, kind: 1 }]);
    await renderer.setScene(scene);
    const { width, height } = renderer;
    const camera = new Camera();
    const excess: { away: number; px: number }[] = [];
    for (let away = 24; away > 2.2; away /= 1.04) {
        camera.look([away * 0.36, away * 0.48, -away * 0.8], [0, 0, 0]);
        renderer.frame(camera.view(), null);
        const words = new Uint32Array(await read(gpu, renderer.seen!));
        let drawn = 0;
        for (let o = 1; o < words.length; o += 2) if (words[o] !== 0) drawn++;
        const focal = 0.5 * height / Math.tan(camera.fov / 2);
        const exact = focal * Math.tan(Math.asin(1.04 / away));
        if (exact > height * 0.49) break;
        excess.push({ away, px: Math.sqrt(drawn / Math.PI) - exact });
    }
    must(width > 0 && excess.length > 20, `only ${excess.length} distances measured`);
    let jump = 0;
    let at = 0;
    for (let i = 1; i < excess.length; i++) {
        const step = Math.abs(excess[i]!.px - excess[i - 1]!.px);
        if (step > jump) { jump = step; at = excess[i]!.away; }
    }
    const all = excess.map((e) => e.px);
    const report = `outline ${Math.min(...all).toFixed(2)} to ${Math.max(...all).toFixed(2)} px larger than exact, biggest jump ${jump.toFixed(2)} px at ${at.toFixed(1)} m`;
    scene.destroy();
    must(jump < 0.2, report);
    return report;
}

interface Seen { readonly light: Float32Array; readonly width: number; readonly height: number }

async function picture(gpu: Gpu, texture: GPUTexture): Promise<Seen> {
    const { width, height } = texture;
    const row = Math.ceil(width * 8 / 256) * 256;
    const back = gpu.device.createBuffer({ size: row * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = gpu.device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer: back, bytesPerRow: row }, [width, height]);
    gpu.device.queue.submit([encoder.finish()]);
    await back.mapAsync(GPUMapMode.READ);
    const half = new Float16Array(back.getMappedRange());
    const light = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) light.set(half.subarray(y * row / 2, y * row / 2 + width * 4), y * width * 4);
    back.destroy();
    return { light, width, height };
}

const idle = (gpu: Gpu): Promise<undefined> => gpu.device.queue.onSubmittedWorkDone();
const pause = (ms: number): Promise<void> => new Promise((done) => { setTimeout(done, ms); });

/** Draws until every brick this view asks for is there and has finished sliding in. */
async function settle(gpu: Gpu, renderer: Renderer, ground: Ground, camera: Camera): Promise<void> {
    const { moving } = renderer;
    renderer.moving = false;          // the eye stands still here
    let quiet = 0;
    let made = -1;
    for (let i = 0; i < 900 && quiet < 24; i++) {
        renderer.frame(camera.view(), null);
        await idle(gpu);
        quiet = ground.stats.waiting === 0 && ground.stats.made === made && renderer.drawn.late === 0 ? quiet + 1 : 0;
        made = ground.stats.made;
    }
    must(quiet >= 24, `the ground never settled: ${ground.stats.waiting} families waiting, ${renderer.drawn.late} bricks late`);
    await pause(200);           // the slowest slide of a late brick
    renderer.frame(camera.view(), null);
    await idle(gpu);
    renderer.moving = moving;
}

const count = (n: number): string => n.toLocaleString('en-GB');
const bright = (s: Seen, o: number): number => {
    const l = s.light[o * 4]! * 0.2126 + s.light[o * 4 + 1]! * 0.7152 + s.light[o * 4 + 2]! * 0.0722;
    return 255 * Math.pow(l / (1 + l), 1 / 2.2);
};

/**
 * A stone must show while it is still small: about two cells in radius. Whatever stands out further than that from
 * the same view with cells twice as large has appeared too late, and the eye sees it pop.
 */
function lateShapes(fine: Seen, coarse: Seen, detail: number, fov: number, deep: number): { pixels: number; text: string; marks: Uint8Array } {
    const { width, height } = fine;
    const marks = new Uint8Array(width * height);
    const reach = Math.ceil(detail * 1.5);
    let pixels = 0, most = 0;
    for (let y = reach; y < height - reach; y++) {
        for (let x = reach; x < width - reach; x++) {
            const o = y * width + x;
            const f = deep / fine.light[o * 4 + 3]!;
            let nearest = Infinity, furthest = 0;
            for (let v = -reach; v <= reach; v += Math.max(1, reach >> 2)) for (let u = -reach; u <= reach; u += Math.max(1, reach >> 2)) {
                const d = deep / coarse.light[(o + v * width + u) * 4 + 3]!;
                nearest = Math.min(nearest, d);
                furthest = Math.max(furthest, d);
            }
            if (!Number.isFinite(f) || !Number.isFinite(furthest)) continue;
            const cell = detail * f * 2 * Math.tan(fov / 2) / height;
            const out = Math.max(nearest - f, f - furthest) / cell;
            if (out > 2.5) { pixels++; marks[o] = 1; most = Math.max(most, out); }
        }
    }
    return { pixels, marks, text: `up to ${most.toFixed(1)} cells high` };
}

/** Blocks of a few cells whose colour differs between two pictures of one view. Marks them blue. */
function blocksApart(a: Seen, b: Seen, size: number, marks: Uint8Array): { count: number; worst: number } {
    let count = 0, worst = 0;
    const shown = (v: number): number => 255 * Math.pow(v / (1 + v), 1 / 2.2);
    for (let y = 0; y + size <= a.height; y += size) {
        for (let x = 0; x + size <= a.width; x += size) {
            const sum = [0, 0, 0];
            let sky = false;
            for (let v = 0; v < size; v++) for (let u = 0; u < size; u++) {
                const o = ((y + v) * a.width + x + u) * 4;
                if (a.light[o + 3] === 0 || b.light[o + 3] === 0) sky = true;
                for (let k = 0; k < 3; k++) sum[k]! += shown(a.light[o + k]!) - shown(b.light[o + k]!);
            }
            if (sky) continue;
            const apart = Math.max(...sum.map(Math.abs)) / (size * size);
            worst = Math.max(worst, apart);
            if (apart <= 25) continue;
            count++;
            for (let v = 0; v < size; v++) for (let u = 0; u < size; u++) marks[(y + v) * a.width + x + u] = 3;
        }
    }
    return { count, worst };
}

interface Tones { mean: number[]; patches: (number[] | null)[] }

/** Mean colour as the screen shows it, of all ground and of each of 12 x 7 patches. */
function tonesOf(s: Seen): Tones {
    const sums = Array.from({ length: 12 * 7 + 1 }, () => [0, 0, 0, 0]);
    for (let y = 0; y < s.height; y++) {
        for (let x = 0; x < s.width; x++) {
            const o = (y * s.width + x) * 4;
            if (s.light[o + 3] === 0) continue;
            const patch = sums[Math.floor(x * 12 / s.width) + 12 * Math.floor(y * 7 / s.height)]!;
            for (let k = 0; k < 3; k++) {
                const v = s.light[o + k]!;
                const shown = 255 * Math.pow(v / (1 + v), 1 / 2.2);
                patch[k]! += shown;
                sums.at(-1)![k]! += shown;
            }
            patch[3]!++;
            sums.at(-1)![3]!++;
        }
    }
    const means = sums.map((m) => (m[3]! > 500 ? [m[0]! / m[3]!, m[1]! / m[3]!, m[2]! / m[3]!] : null));
    return { mean: means.at(-1) ?? [0, 0, 0], patches: means.slice(0, -1) };
}

interface Rays {
    collect: GPUComputePipeline; order: GPUComputePipeline; gather: GPUComputePipeline; refine: GPUComputePipeline; rays: GPUComputePipeline; missed: GPUComputePipeline;
    points: GPUComputePipeline; hanging: GPUComputePipeline; lifted: GPUComputePipeline;
    found: GPUBuffer; orders: GPUBuffer; fresh: GPUBuffer; lists: GPUBuffer; made: GPUBuffer;
}
let byRay: Rays | null = null;
/** Of the last exact picture: bricks without splats, those of them that a surface crosses after all, by how many cells, and lists of stones that ran over. */
let missed = { empty: 0, cut: 0, deepest: 0, lost: 0 };
/** Of the last exact picture: stones with a shape of their own, wholly in a brick on screen; those that hang in the air, and the widest gap, cells. */
let hung = { stones: 0, hanging: 0, widest: 0 };
/** Lifts every stone off the ground before they are counted: the count must see them hang. */
let liftStones = false;
const PART = 65520;                         // as in check-collect.wgsl
const MOST_ON_SCREEN = PART * 3 / 2;
const LIST_BYTES = 5168;                    // List, stones.wgsl: the job, then the stones

async function openRays(gpu: Gpu): Promise<Rays> {
    const own = (label: string, size: number, usage = 0): GPUBuffer => gpu.device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE | usage });
    const { maxBufferSize, maxStorageBufferBindingSize } = gpu.device.limits;
    const bytes = FIELD_BYTES;
    const capacity = Math.min(MOST_ON_SCREEN, Math.floor(Math.min(maxBufferSize, maxStorageBufferBindingSize) / bytes));
    const [collect, order, gather, refine, rays, missed, points, hanging, lifted] = await Promise.all([
        computeProgram(gpu, 'check-collect'), computeProgram(gpu, 'check-collect', { entry: 'order' }),
        computeProgram(gpu, 'gather', { constants: { ONE: 1, MOST_KIDS: 0 } }), refineElsewhere(gpu), computeProgram(gpu, 'check-exact'),
        computeProgram(gpu, 'check-missed'), computeProgram(gpu, 'check-exact', { entry: 'points' }),
        computeProgram(gpu, 'check-missed', { entry: 'hanging' }),
        computeProgram(gpu, 'check-missed', { entry: 'hanging', constants: { LIFT: 1 } }),
    ]);
    return {
        collect, order, gather, refine, rays, missed, points, hanging, lifted,
        found: own('check found', 32, GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC),
        orders: own('check orders', 48, GPUBufferUsage.INDIRECT), fresh: own('check fields', capacity * bytes), lists: own('check lists', capacity * LIST_BYTES),
        made: own('nobody reads this', MADE_BYTES),
    };
}

interface Remade { slots: GPUBuffer; nodes: GPUBuffer; destroy(): void }

/**
 * The finest bricks keep no field. This makes the field of every brick in view again, by the passes that made its
 * splats, and says for each node where its field went (from 1; 0 for none). They are made from their parents', and most of
 * those were let go too: `nodes` has every one of them.
 */
async function remake(gpu: Gpu, renderer: Renderer, ground: Ground): Promise<Remade> {
    const r = byRay ??= await openRays(gpu);
    const { device } = gpu;
    const { field, stock } = ground.ground!;
    const nodes = await wholeNodes(gpu, ground);
    const slots = device.createBuffer({ label: 'check slots', size: ground.pageCount * 4, usage: GPUBufferUsage.STORAGE });
    const encoder = device.createCommandEncoder();
    encoder.clearBuffer(r.found);
    const make = encoder.beginComputePass();
    const run = (program: GPUComputePipeline, group: GPUBindGroup, size: number | null, offset = 0): void => {
        make.setPipeline(program);
        make.setBindGroup(0, group);
        if (size === null) make.dispatchWorkgroupsIndirect(r.orders, offset); else make.dispatchWorkgroups(size);
    };
    run(r.collect, bind(gpu, r.collect, renderer.uniform, nodes, r.lists, r.found, slots, null, ground.pages), Math.ceil(ground.pageCount / 64));
    run(r.order, bind(gpu, r.order, null, null, r.lists, r.found, null, r.orders), 1);
    // Each part sees its own lists from 0, each with its job; the fields go where each job's own number says.
    const tally = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const hanging = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const emptyGis = createEmptyGisResources(gpu);
    for (let part = 0; part * PART * LIST_BYTES < r.lists.size; part++) {
        const lists = { buffer: r.lists, offset: part * PART * LIST_BYTES };
        run(r.gather, bind(gpu, r.gather, lists, nodes, field, renderer.uniform, stock, emptyGis.maskView, emptyGis.sampler), null, part * 24);
        run(r.refine, bind(gpu, r.refine, lists, field, renderer.uniform, r.made, r.fresh, emptyGis.demView, emptyGis.maskView, emptyGis.sampler, emptyGis.lidarView, emptyGis.earthDemView), null, part * 24 + 12);
        run(r.missed, bind(gpu, r.missed, lists, ground.pages, r.fresh, null, tally), null, part * 24);
        const count_ = liftStones ? r.lifted : r.hanging;
        run(count_, bind(gpu, count_, lists, null, r.fresh, null, null, null, hanging), null, part * 24);
    }
    make.end();
    device.queue.submit([encoder.finish()]);
    const [empty, cut, deepest, lost] = new Uint32Array(await read(gpu, tally));
    tally.destroy();
    missed = { empty: empty!, cut: cut!, deepest: deepest! / 1000, lost: lost! };
    const [stones, hangs, widest] = new Uint32Array(await read(gpu, hanging));
    hanging.destroy();
    hung = { stones: stones!, hanging: hangs!, widest: widest! / 1000 };
    const [found] = new Uint32Array(await read(gpu, r.found)).subarray(4);
    must(found! <= r.lists.size / LIST_BYTES, `${found} bricks on screen are too many for the exact picture`);
    return { slots, nodes, destroy() { slots.destroy(); nodes.destroy(); emptyGis.destroy(); } };
}

/** How far each place (as seen from the eye) lies from the ground as drawn, in the frame just drawn; below zero inside it. */
async function truthAt(gpu: Gpu, renderer: Renderer, ground: Ground, places: Vec3[]): Promise<{ metres: number; known: boolean; level: number }[]> {
    const remade = await remake(gpu, renderer, ground);
    const r = byRay!;
    const { slots, nodes } = remade;
    const { field } = ground.ground!;
    const out = gpu.device.createBuffer({ size: places.length * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    gpu.device.queue.writeBuffer(out, 0, new Float32Array(places.flatMap((p) => [...p, 0])));
    const encoder = gpu.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(r.points);
    pass.setBindGroup(0, bind(gpu, r.points, renderer.uniform, nodes, field, null, slots, r.fresh, r.lists, null, out));
    pass.dispatchWorkgroups(Math.ceil(places.length / 64));
    pass.end();
    gpu.device.queue.submit([encoder.finish()]);
    const all = new Float32Array(await read(gpu, out));
    out.destroy();
    remade.destroy();
    return places.map((_, i) => ({ metres: all[i * 4]!, known: all[i * 4 + 1]! > 0, level: all[i * 4 + 2]! }));
}

/** The same moment by rays. It uses the frame's own record, so camera, light and bricks are those just drawn. */
async function byRays(gpu: Gpu, renderer: Renderer, ground: Ground): Promise<Seen> {
    const remade = await remake(gpu, renderer, ground);
    const r = byRay!;
    const { device } = gpu;
    const { width, height } = renderer;
    const { slots, nodes } = remade;
    const { field } = ground.ground!;
    const target = device.createTexture({ size: [width, height], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
    // In strips: one long pass would hold up the whole computer.
    const top = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const group = bind(gpu, r.rays, renderer.uniform, nodes, field, target.createView(), slots, r.fresh, r.lists, top);
    const rows = Math.ceil(height / 8), strip = Math.max(1, Math.floor(100_000 / (width * 8)));
    for (let y = 0; y < rows; y += strip) {
        device.queue.writeBuffer(top, 0, new Uint32Array([y * 8, 0, 0, 0]));
        const part = device.createCommandEncoder();
        const pass = part.beginComputePass();
        pass.setPipeline(r.rays);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(width / 8), Math.min(strip, rows - y));
        pass.end();
        device.queue.submit([part.finish()]);
        await device.queue.onSubmittedWorkDone();
    }
    const seen = await picture(gpu, target);
    target.destroy();
    remade.destroy();
    top.destroy();
    return seen;
}

/** Of checks that fail: the splats, the exact picture, and where they differ, side by side. The script saves them. */
const pictures: { name: string; url: string }[] = [];
function keepPicture(name: string, drawn: Seen, exact: Seen, marks: Uint8Array): void {
    const { width, height } = drawn;
    const canvas = document.createElement('canvas');
    canvas.width = width * 3;
    canvas.height = height;
    const context = canvas.getContext('2d')!;
    const colours = [[0, 0, 0], [255, 0, 0], [255, 255, 0], [0, 160, 255]];
    [drawn, exact].forEach((s, i) => {
        const image = context.createImageData(width, height);
        const marked = context.createImageData(width, height);
        for (let o = 0; o < width * height; o++) {
            for (let k = 0; k < 3; k++) {
                const v = s.light[o * 4 + k]!;
                image.data[o * 4 + k] = 255 * Math.pow(v / (1 + v), 1 / 2.2);
                marked.data[o * 4 + k] = marks[o] ? colours[marks[o]!]![k]! : image.data[o * 4 + k]! / 3;
            }
            image.data[o * 4 + 3] = marked.data[o * 4 + 3] = 255;
        }
        context.putImageData(image, i * width, 0);
        if (i === 1) context.putImageData(marked, 2 * width, 0);
    });
    pictures.push({ name, url: canvas.toDataURL('image/png') });
}

interface Match { solid: number; holes: number; through: number; spilled: number; wrongDepth: number; colour: number; sharp: number; text: string; keep(name: string): void }

/** Splats against rays through the same bricks. Holes: ground in truth, but sky (through) or something far behind it in the picture. */
async function compare(gpu: Gpu, renderer: Renderer, ground: Ground, camera: Camera): Promise<Match> {
    renderer.frame(camera.view(), null);
    const drawn = await picture(gpu, renderer.smoothed!);
    const exact = await byRays(gpu, renderer, ground);
    const { width, height } = drawn;
    const near = (s: Seen, o: number): number => s.light[o * 4 + 3]!;
    const marks = new Uint8Array(width * height);     // red: hole. yellow: over the sky. blue: too near
    let solid = 0, holes = 0, through = 0, spilled = 0, off = 0, difference = 0, edgesDrawn = 0, edgesExact = 0;
    for (let y = 2; y < height - 2; y++) {
        for (let x = 2; x < width - 2; x++) {
            const o = y * width + x;
            const t = near(exact, o);
            let least = Infinity, most = 0;
            for (let v = -2; v <= 2; v++) for (let u = -2; u <= 2; u++) {
                const n = near(exact, o + v * width + u);
                least = Math.min(least, n);
                most = Math.max(most, n);
            }
            const d = near(drawn, o);
            if (most === 0) { if (d > 0) { spilled++; marks[o] = 2; } continue; }
            if (least === 0) continue;                      // the rim of a hill, where a pixel may go either way
            solid++;
            if (d < least * 0.94) { holes++; marks[o] = 1; if (d === 0) through++; continue; }
            if (d > most * 1.06) { off++; marks[o] = 3; }
            if (most / least > 1.1) continue;
            difference += Math.abs(bright(drawn, o) - bright(exact, o));
            edgesDrawn += Math.abs(bright(drawn, o + 1) - bright(drawn, o - 1)) + Math.abs(bright(drawn, o + width) - bright(drawn, o - width));
            edgesExact += Math.abs(bright(exact, o + 1) - bright(exact, o - 1)) + Math.abs(bright(exact, o + width) - bright(exact, o - width));
            void t;
        }
    }
    const colour = difference / Math.max(1, solid);
    const sharp = edgesDrawn / Math.max(1, edgesExact);
    return {
        keep: (name) => keepPicture(name, drawn, exact, marks),
        solid, holes, through, spilled, wrongDepth: off, colour, sharp,
        text: `${holes} holes in ${solid.toLocaleString('en-GB')} ground pixels, ${spilled} spilled into the sky, ${off} too near, `
            + `brightness off by ${colour.toFixed(1)} of 255, ${(100 * sharp).toFixed(0)} % as sharp as the exact picture`,
    };
}

const along = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const unit = (a: Vec3): Vec3 => along(a, 1 / Math.hypot(...a));

/** Every brick and its children must know each other, whatever was made and let go before. */
async function treeHolds(gpu: Gpu, ground: Ground): Promise<string> {
    const program = await computeProgram(gpu, 'check-tree');
    const { STORAGE, COPY_SRC } = GPUBufferUsage;
    const tally = gpu.device.createBuffer({ size: 32, usage: STORAGE | COPY_SRC });
    const held = gpu.device.createBuffer({ size: ground.pageCount / 2, usage: STORAGE });
    const encoder = gpu.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(program);
    pass.setBindGroup(0, bind(gpu, program, ground.ground!.nodes, tally, held));
    pass.dispatchWorkgroups(Math.ceil(ground.pageCount / 64));
    pass.end();
    gpu.device.queue.submit([encoder.finish()]);
    const [families, strangers, lost, twice, misled] = new Uint32Array(await read(gpu, tally));
    for (const b of [tally, held]) b.destroy();
    const report = `${count(families!)} families; ${strangers} children that are another's, ${lost} bricks unknown to their parent, ${twice} families held twice, ${misled} parents that think wrongly of their children`;
    must(families! > 1000 && strangers === 0 && lost === 0 && twice === 0 && misled === 0, report);
    return report;
}

async function groundChecks(gpu: Gpu, renderer: Renderer): Promise<void> {
    const ground = await buildGround(gpu, undefined, true);
    await renderer.setScene(ground);
    const camera = new Camera();
    camera.round = true;
    renderer.round = true;
    /** Stands the camera over a place on the world and turns its gaze: to the side, and up or down. */
    const stand = async (place: Vec3, above: number, side: number, pitch: number): Promise<void> => {
        const up = unit(place);
        let depth = NaN;
        renderer.onFeet = (_, h) => { depth = h[12]!; };
        // From far up the ground is known to a few metres only. So down in steps.
        let high = RADIUS + 15000;
        for (const next of [2000, 150, 12, above]) {
            renderer.feet = { at: along(up, high), down: along(up, -1) };
            camera.look(along(up, high), [0, 0, 0]);
            renderer.deep = next;
            await settle(gpu, renderer, ground, camera);
            await pause(60);
            must(Number.isFinite(depth) && depth > -1e8, 'no ground found under this place');
            if (next < high - RADIUS || next === above) high += depth + next;
        }
        renderer.feet = null;
        renderer.onFeet = null;
        renderer.deep = Math.max(0.1, above);
        camera.look(along(up, high), [0, 0, 0]);
        camera.pitch = pitch;
        camera.turn(side);
    };
    const views: [string, Vec3, number, number, number][] = [       // name, place, metres up, side, pitch
        ['standing on sand', [0.1, 0.5, -0.85], 1.7, 0.4, -0.05],
        ['looking at your feet', [0.2, 0.6, -0.8], 1.7, 1.0, -1.1],
        ['ground at a shallow angle', [0.2, 0.6, -0.8], 0.5, 2.5, -0.04],
        ['in the hills', [-0.2, 0.35, -0.9], 1.7, 4.0, 0.05],
        ['from 60 m up', [0.25, 0.4, -0.9], 60, 1.2, -0.5],
        ['from orbit', [0.1, 0.5, -0.85], 9e6, 0, -1.57],
        ['mountains from 2 km up', [0.2, 0.6, -0.8], 2000, 0.5, -0.2],
    ];
    for (const [name, place, above, side, pitch] of views) {
        await check(`Ground against the exact picture, ${name}`, async () => {
            await stand(place, above, side, pitch);
            await settle(gpu, renderer, ground, camera);
            const m = await compare(gpu, renderer, ground, camera);
            must(m.solid > 50_000, `only ${m.solid} ground pixels, the check proves nothing`);
            // Flat discs may stick out by a few pixels where a ridge meets the sky.
            // Between two stones a sliver of the ground behind may go either way; the sky never.
            const good = m.through === 0 && m.holes <= m.solid * 3e-5 && m.spilled <= m.solid * 1e-4;
            const text = `${m.text}; surface left out in ${missed.cut} of ${count(missed.empty)} empty bricks, at most ${missed.deepest.toFixed(2)} cells`;
            if (!good) m.keep(name);
            // A stone made while the ground beside it was not yet there stands on an estimate. Once that ground has come,
            // it may reach half a cell into a brick that was left empty.
            const whole = missed.cut === 0 || (missed.cut <= missed.empty * 1e-4 && missed.deepest < 0.5);
            must(good && whole && missed.lost === 0, `${text}, ${missed.lost} lists of stones ran over`);
            return text;
        });
    }
    await check('The hull leaves out only faces that nobody can see', async () => {
        const said: string[] = [];
        for (const [name, place, above, side, pitch] of [views[0]!, views[3]!, views[4]!]) {
            await stand(place, above, side, pitch);
            await settle(gpu, renderer, ground, camera);
            const t = await hullHoldsTight(renderer, ground, camera.view(), (buffer, bytes) => read(gpu, buffer, bytes));
            const text = `${name}: ${count(t.cubes)} cubes of ${count(t.bricks)} bricks, ${count(t.drawn)} faces drawn, ${count(t.hidden)} left out, ${count(t.spare)} drawn for nothing`;
            must(t.cubes > 5000 && t.hidden > t.drawn, `${text}: the check proves nothing`);
            must(t.holes === 0 && t.loose === 0, `${text}; ${t.holes} faces neither drawn nor hidden, ${t.loose} blocks where the ground is not solid`);
            said.push(text);
        }
        return `${said.join('; ')}; none missing`;
    });
    // Where the owner saw the sky through a cliff, in streaks along its beds, and its edge against the sky ragged.
    await check('Ground against the exact picture, where beds cut holes', async () => {
        const said: string[] = [];
        let good = true;
        try {
            // Small, where bricks with no splats are searched too; and as large as the owner's screen.
            for (const [width, height, lift] of [[800, 450, false], [2560, 1440, false], [800, 450, true]] as const) {
                liftStones = lift;
                renderer.resize(width, height);
                const eye: Vec3 = [4837594.8848240785, -114622.19218561605, 4148094.9714992084];
                const heading: Vec3 = [-0.3571777036656082, -0.8472710713192588, 0.39313587944841466];
                camera.look(eye, eye.map((v, k) => v + heading[k]!) as Vec3);
                camera.pitch = 0.046293881714928334;
                renderer.deep = 2;
                await settle(gpu, renderer, ground, camera);
                const m = await compare(gpu, renderer, ground, camera);
                if (lift) {
                    said.push(`with every stone lifted off the ground ${hung.hanging} of ${count(hung.stones)} hang`);
                    good &&= hung.hanging > hung.stones * 0.5;
                    continue;
                }
                // Two pixels of sky may show at the tip of a thin spire, where a bit of ground a cell or two wide hangs
                // free of the rest in the exact picture too: those detached bits are a question of their own.
                const ok = m.through <= 2 && m.holes <= m.solid * 3e-5 && missed.cut <= missed.empty * 1e-4;
                if (!ok) m.keep(`beds cut holes ${width}`);
                good &&= ok;
                said.push(`${width} wide: ${m.text}, ${m.through} with sky through; surface left out in ${missed.cut} of ${count(missed.empty)} empty bricks, at most ${missed.deepest.toFixed(2)} cells; `
                    + `${hung.hanging} of ${count(hung.stones)} stones hang in the air, by up to ${hung.widest.toFixed(1)} cells; `
                    + `late ${renderer.drawn.late} of ${renderer.drawn.pages} pages (worst ${renderer.drawn.worst}), waiting ${ground.stats.waiting}, store ${(100 * ground.stats.full).toFixed(0)} % full, ${JSON.stringify(ground.stats)}`);
            }
        } finally { renderer.resize(800, 450); liftStones = false; }
        must(good, said.join('; '));
        return said.join('; ');
    });
    await check('While the eye is still the picture is still', async () => {
        renderer.resize(2560, 1440);
        const said: string[] = [];
        try {
            for (const above of [1.7, 40]) {
                await stand([0.2, 0.6, -0.8], above, 0.5, -0.2);
                await settle(gpu, renderer, ground, camera);
                renderer.moving = false;
                const seen = new Set<number>(), made = ground.stats.made;
                for (let i = 0; i < 400; i++) {
                    renderer.frame(camera.view(), null);
                    if (i % 2 === 1) await idle(gpu);
                    if (i > 60) seen.add(renderer.drawn.splats);
                }
                said.push(`${above} m up: ${seen.size} different numbers of splats in 340 frames, ${ground.stats.made - made} families made, store ${(100 * ground.stats.full).toFixed(0)} % full`);
                must(seen.size === 1, said.join('; '));
            }
        } finally {
            renderer.moving = true;
            renderer.resize(800, 450);
        }
        return said.join('; ');
    });
    /** Of the ground on screen: how much was taken for hidden, and how much is too coarse because of it. */
    const takenForHidden = async (): Promise<{ hidden: number; coarse: number }> => {
        const program = await computeProgram(gpu, 'check-hidden');
        const tally = gpu.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const encoder = gpu.device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(program);
        pass.setBindGroup(0, bind(gpu, program, renderer.uniform, ground.ground!.nodes, ground.pages, renderer.seen!, ground.table, tally));
        pass.dispatchWorkgroups(Math.ceil(renderer.width / 8), Math.ceil(renderer.height / 8));
        pass.end();
        gpu.device.queue.submit([encoder.finish()]);
        const [all, hidden, coarse] = new Uint32Array(await read(gpu, tally));
        tally.destroy();
        return { hidden: hidden! / all!, coarse: coarse! / all! };
    };
    await check('The skyline hides nothing that can be seen', async () => {
        renderer.resize(2560, 1440);
        const said: string[] = [];
        try {
            for (const [above, side, pitch] of [[1.7, 0.5, -0.1], [1.7, 3, 0], [100, 0.5, -0.15], [2000, 0.5, -0.2], [2000, 1.6, -0.15], [2000, 1.6, -0.15], [2000, 1.6, -0.15], [400, 1, -0.1]] as const) {
                await stand([0.2, 0.6, -0.8], above, side, pitch);
                await settle(gpu, renderer, ground, camera);
                const { hidden, coarse } = await takenForHidden();
                said.push(`${above} m up: ${(100 * hidden).toFixed(2)} % of the ground seen was taken for hidden, ${(100 * coarse).toFixed(2)} % is too coarse for it, store ${(100 * ground.stats.full).toFixed(0)} % full`);
                must(hidden < 0.01 && coarse < 0.001, said.join('; '));
            }
        } finally { renderer.resize(800, 450); }
        return said.join('; ');
    });
    // A rock of a hundred metres that leans out over the snow, 4,566 m up. The ground under it can be seen though
    // rock stands higher in the same direction, and an eye that flies under it has ground above and below.
    // From the start towards the snowy range.
    const MOUNTAINS: Vec3 = [-0.62, 0.45, 0.18];
    const LEANING: Vec3 = [1230440.8, 3758763.2, -5000556.1];
    const under = (turn: number, away: number, lower: number): Vec3 => {
        const up = unit(LEANING);
        const e1 = unit([0, 0, 1].map((v, k) => v - up[k]! * up[2]) as Vec3);
        const e2: Vec3 = [up[1] * e1[2] - up[2] * e1[1], up[2] * e1[0] - up[0] * e1[2], up[0] * e1[1] - up[1] * e1[0]];
        return LEANING.map((v, k) => v + (e1[k]! * Math.cos(turn) + e2[k]! * Math.sin(turn)) * away - up[k]! * lower) as Vec3;
    };
    await check('Ground under an overhang is as sharp as any', async () => {
        renderer.resize(2560, 1440);
        const said: string[] = [];
        try {
            for (const [turn, away, lower] of [[0, 170, 30], [0, 70, 45], [4.7, 170, 30], [5.5, 60, 50]] as const) {
                renderer.deep = 20;
                camera.look(under(turn, away, lower), LEANING);
                await settle(gpu, renderer, ground, camera);
                const { hidden, coarse } = await takenForHidden();
                said.push(`${away} m away: ${(100 * hidden).toFixed(2)} % taken for hidden, ${(100 * coarse).toFixed(2)} % too coarse for it`);
            }
            must(said.every((t) => Number(/away: ([\d.]+)/.exec(t)![1]) < 1 && Number(/hidden, ([\d.]+)/.exec(t)![1]) < 0.1), said.join('; '));
        } finally { renderer.resize(800, 450); }
        return said.join('; ');
    });
    // Stones are set on the ground one level before their own, and the ground may change under them after that.
    await check('No stone hangs in the air', async () => {
        renderer.resize(1600, 900);
        const said: string[] = [];
        let all = 0, hanging = 0;
        try {
            const roll = dice(11);
            const places: [string, Vec3, number, number, number][] = views.filter(([, , above]) => above < 100);
            for (let n = 0; n < 16; n++) {
                const p: Vec3 = [0.9 * (roll() - 0.5), 0.3 + 0.5 * roll(), -0.5 - 0.5 * roll()];
                places.push([`rocky place ${n}`, p, 1.7 + 30 * roll() ** 2, roll() * 6.3, -0.1 - 0.5 * roll()]);
            }
            for (const [name, place, above, side, pitch] of places) {
                await stand(place, above, side, pitch);
                await settle(gpu, renderer, ground, camera);
                (await remake(gpu, renderer, ground)).destroy();
                all += hung.stones;
                hanging += hung.hanging;
                if (hung.hanging > 0) said.push(`${name}: ${hung.hanging} of ${count(hung.stones)}, by up to ${hung.widest.toFixed(1)} cells`);
            }
            for (const [turn, away, lower] of [[0, 120, 50], [2, 60, 70], [4, 90, 40]] as const) {
                camera.look(under(turn, away, lower), LEANING);
                renderer.deep = 20;
                await settle(gpu, renderer, ground, camera);
                (await remake(gpu, renderer, ground)).destroy();
                all += hung.stones;
                hanging += hung.hanging;
                if (hung.hanging > 0) said.push(`under the leaning rock ${turn}: ${hung.hanging} of ${count(hung.stones)}, by up to ${hung.widest.toFixed(1)} cells`);
            }
        } finally { renderer.resize(800, 450); }
        const text = `${hanging} of ${count(all)} stones hang in the air${said.length ? `: ${said.join('; ')}` : ''}`;
        must(all > 10_000 && hanging === 0, text);
        return text;
    });
    await check('The hole test can see holes', async () => {
        renderer.look.radius = 0.5;
        renderer.look.closing = false;
        try {
            const m = await compare(gpu, renderer, ground, camera);
            must(m.holes > 100, `splats half as wide, gaps left open, and still only ${m.holes} holes`);
            return `${m.holes} found when splats are half as wide and gaps stay open`;
        } finally {
            renderer.look.radius = 1.1;
            renderer.look.closing = true;
        }
    });
    await check('Turning right round and back finds the ground ready', async () => {
        renderer.resize(2560, 1440);         // the real size: in a small picture everything fits in the store
        await stand([0.2, 0.6, -0.8], 1.7, 0, -0.1);
        await settle(gpu, renderer, ground, camera);
        let worst = 0, late = 0, drawn = 0, open = 0;
        // Frames of a 120 Hz screen, and the gaze's speed smoothed as the camera smooths it: the app looks a quarter
        // of a second ahead of a turning head, and so does this.
        const swing: Vec3 = [0, 0, 0];
        for (let i = 0; i < 240; i++) {                   // half a turn in 60 frames, back, and again
            const before = camera.view().ahead;
            camera.turn((Math.floor(i / 60) % 2 === 0 ? 1 : -1) * Math.PI / 60);
            const ahead = camera.view().ahead;
            for (let k = 0; k < 3; k++) swing[k]! += ((ahead[k]! - before[k]!) * 120 - swing[k]!) / 6;
            renderer.soon = { eye: camera.eye, ahead: lookingSoon(ahead, swing) };
            renderer.frame(camera.view(), null);
            await idle(gpu);
            worst = Math.max(worst, renderer.drawn.worst);
            late += renderer.drawn.late;
            drawn += renderer.drawn.pages;
            open += renderer.meter.open;
        }
        renderer.soon = null;
        renderer.resize(800, 450);
        const report = `at most ${worst.toFixed(2)} times too coarse, ${(100 * late / drawn).toFixed(2)} % of bricks late, ${open} gaps left open, store ${(100 * ground.stats.full).toFixed(0)} % full, cells ${ground.stats.strain.toFixed(2)} times larger, keep ${ground.stats.keep.toFixed(2)}`;
        // A few bricks behind a hill may be found wanting when the skyline moves.
        must((worst < 2.2 || late < drawn * 0.001) && late < drawn * 0.06 && open === 0, report);
        return report;
    });
    // Cells n times larger are what an eye n times further away gets. So one view, made with ever larger cells,
    // shows what a place looks like on the way to orbit, and its pixels can be compared one to one.
    await check('Rocks on rocks come early and keep their colour', async () => {
        // On top of a boulder with rocks on it, where both faults the owner found would show. They begin when a rock is
        // about twenty cells in radius, so the eye must be close and the picture large.
        await stand([0.1961130632, 0.5883476772, -0.7844658547], 0.8, 0, -1);
        renderer.resize(2560, 1440);
        let finer: Seen | null = null;
        let late = 0, turned = 0, worst = 0;
        try {
            for (const times of [1, 2, 4]) {
                renderer.look.detail = DEFAULT_LOOK.detail * times;
                await settle(gpu, renderer, ground, camera);
                const seen = await picture(gpu, renderer.smoothed!);
                if (finer) {
                    const shapes = lateShapes(finer, seen, DEFAULT_LOOK.detail * times, camera.fov, renderer.deep);
                    late += shapes.pixels;
                    const blocks = blocksApart(finer, seen, 8 * times, shapes.marks);
                    turned += blocks.count;
                    worst = Math.max(worst, blocks.worst);
                    if (shapes.pixels > 20 || blocks.count > 0) keepPicture(`rocks on rocks x${times}`, finer, seen, shapes.marks);
                }
                finer = seen;
            }
        } finally {
            renderer.look.detail = DEFAULT_LOOK.detail;
            renderer.resize(800, 450);
        }
        const report = `${late} pixels of stones came late, ${turned} blocks changed colour by more than 25 of 255, at most ${worst.toFixed(0)}`;
        must(late <= 20 && turned === 0, report);
        return report;
    });
    const heights: [string, Vec3, number][] = [
        ['moss and rock', [0.2, 0.6, -0.8], 0.5], ['moss and rock', [0.2, 0.6, -0.8], 6], ['moss and rock', [0.2, 0.6, -0.8], 70],
        ['sand', [0.1, 0.5, -0.85], 0.5], ['sand', [0.1, 0.5, -0.85], 6], ['hills', [-0.2, 0.35, -0.9], 70], ['hills', [-0.2, 0.35, -0.9], 1500], ['mountains', [0.2, 0.6, -0.8], 40000], ['mountains', [0.2, 0.6, -0.8], 600000], ['half the world', [0.2, 0.6, -0.8], 5e6],
    ];
    for (const [name, place, above] of heights) {
        await check(`Colour holds on the way to orbit, ${name} from ${above} m`, async () => {
            await stand(place, above, 0.7, -1.25);
            const tones: Tones[] = [];
            let finer: Seen | null = null;
            let late = 0, lateAt = '';
            try {
                for (const times of above > 1e6 ? [1, 2, 4] : [1, 2, 4, 8, 16, 32]) {
                    renderer.look.detail = DEFAULT_LOOK.detail * times;
                    await settle(gpu, renderer, ground, camera);
                    const seen = await picture(gpu, renderer.smoothed!);
                    tones.push(tonesOf(seen));
                    if (finer) {
                        const { pixels, text, marks } = lateShapes(finer, seen, DEFAULT_LOOK.detail * times, camera.fov, renderer.deep);
                        late += pixels;
                        if (pixels > 0) lateAt = text;
                        if (pixels > 20) keepPicture(`late ${name} ${above} x${times}`, finer, seen, marks);
                    }
                    finer = seen;
                }
            } finally { renderer.look.detail = DEFAULT_LOOK.detail; }
            const first = tones[0]!;
            const off = tones.slice(1).map((t) => t.mean.map((v, k) => v - first.mean[k]!));
            // A twelfth of the picture's width on a side: a patch of hillside, not a stone.
            const patch = tones.slice(1).map((t) => {
                const d = [...t.patches.entries()].filter(([i, p]) => p && first.patches[i]).map(([i, p]) => Math.abs(p![1] - first.patches[i]![1])).sort((a, b) => a - b);
                return d[Math.floor(d.length * 0.9)] ?? 0;
            });
            const worst = Math.max(...off.flat().map(Math.abs));
            const report = `mean ${first.mean.map((v) => v.toFixed(0)).join(' ')}; moves by at most ${worst.toFixed(1)} of 255; with cells 2, 4, 8, 16, 32 times larger: `
                + off.map((o, i) => `${o.map((v) => v.toFixed(1)).join(' ')} (patches ${patch[i]!.toFixed(1)})`).join(', ');
            must(late <= 20, `${late} pixels show something that was missing with cells twice as large, though it was large enough: ${lateAt}`);
            must(worst <= 2, report);
            return `${report}; ${late} pixels came late`;
        });
    }
    await check('Coarse ground at your feet is covered', async () => {
        await stand([0.2, 0.6, -0.8], 150, 0.7, -1.2);
        await settle(gpu, renderer, ground, camera);
        renderer.look.build = 0;                // nothing finer comes, as when you arrive too fast
        renderer.resize(2560, 1440);
        const reports: string[] = [];
        try {
            for (const [above, pitch] of [[0.5, -0.1], [0.5, -1.2], [1.7, -0.6]] as const) {
                camera.eye = along(camera.up, Math.hypot(...camera.eye) - 150 + above);
                camera.pitch = pitch;
                for (let i = 0; i < 8; i++) { renderer.frame(camera.view(), null); await idle(gpu); }
                const m = await compare(gpu, renderer, ground, camera);
                // Gap closing would hide a lost splat, so it is judged without as well.
                renderer.look.closing = false;
                const bare = await compare(gpu, renderer, ground, camera);
                renderer.look.closing = true;
                await pause(60);
                const { wide } = renderer.drawn;
                reports.push(`${above} m up: ${m.holes} holes (${m.through} to the sky), ${bare.holes} before closing, in ${m.solid.toLocaleString('en-GB')} pixels, ${m.wrongDepth} too near, ${wide} wide splats`);
                camera.eye = along(camera.up, Math.hypot(...camera.eye) + 150 - above);
                // Half a metre above ground made for 150 m, some stones are a few splats. Without wide.wgsl it is 0.5 %.
                // At a sharp ledge such a splat, as wide as a hand, rounds off the rim by a few pixels.
                must(m.through < m.solid * 3e-5 && m.holes < m.solid * 5e-4 && bare.holes < m.solid * 1e-3 && (wide > 20 || above > 1), reports.join('; '));
            }
        } finally {
            renderer.look.build = DEFAULT_LOOK.build;
            renderer.look.closing = true;
            renderer.resize(800, 450);
        }
        return reports.join('; ');
    });
    // Kneeling, with every line of a large screen: the only place where the two finest levels are drawn. This store cannot hold all
    // that so many lines ask for out of view as well, so it never settles: what is in view has to be there.
    await check('Every wave of the ground\'s colour is there at every level', async () => {
        await stand([0.2, 0.6, -0.8], 0.35, 0.7, -0.8);
        renderer.resize(3840, 2160);
        renderer.moving = false;
        try {
            let there = 0;
            for (let i = 0; i < 600 && there < 24; i++) {
                renderer.frame(camera.view(), null);
                await idle(gpu);
                there = i > 24 && renderer.drawn.late === 0 ? there + 1 : 0;
            }
            must(there >= 24, `${renderer.drawn.late} bricks in view are still late`);
            const levels = (await wavesOf(gpu, renderer.uniform, ground)).filter((l) => l.splats > 4000);
            const all = levels.flatMap((l) => l.shares).filter((v): v is number => v !== null).sort((a, b) => a - b);
            const middle = all[all.length >> 1]!;
            const report = `${levels.length} levels up to ${levels.at(-1)!.level}, share of each wave against the middle one, from 4 mm up: `
                + levels.map((l) => `${l.level}: ${l.shares.map((v) => (v === null ? '-' : (v / middle).toFixed(2))).join(' ')}`).join('; ');
            must(levels.at(-1)!.level === 29 && all.every((v) => v > 0.5 * middle && v < 1.6 * middle), report);
            return report;
        } finally {
            renderer.moving = true;
            renderer.resize(800, 450);
        }
    });
    // The whole way the page does it: keys, camera, walker. The answers about the ground come five frames late,
    // as they do on a busy card, and a few pictures are compared with the exact ones.
    const flights: [string, string[], number, number, number, number][] = [     // name, keys, metres up, wheel, pitch, frames
        ['falling from orbit at full speed', ['KeyW', 'ShiftLeft'], 2e6, 2000, -1.5, 390],
        ['100 m up at 1 km/s and then a hard stop', ['KeyW'], 100, 1000, 0, 300],
        ['low over the ground at full speed', ['KeyW', 'ShiftLeft'], 12, 2000, -0.3, 240],
        ['low over the ground at 60 m/s', ['KeyW'], 3, 60, -0.3, 240],
        ['running', ['KeyW', 'ShiftLeft'], 1.7, 3, -0.4, 180],
    ];
    for (const [name, keys, above, wheel, pitch, frames] of flights) {
        await check(`Fast flight, ${name}`, async () => {
            await stand([0.2, 0.6, -0.8], above, 0.7, pitch);
            renderer.resize(2560, 1440);        // in a small picture nothing ever has to wait
            await settle(gpu, renderer, ground, camera);
            const walker = new Walker();
            const post: Parameters<Walker['hear']>[] = [];
            let lowest = Infinity, fastest = 0, holes = 0, solid = 0, most = 0, at = 0, pictures = 0, late = 0, drawn = 0, worst = 0;
            renderer.onFeet = (from, heights, probes) => {
                post.push([from, heights, probes]);
                lowest = Math.min(lowest, probes[3]!);       // the first probe is where the eye was: how far from any rock
                if (post.length > 5) walker.hear(...post.shift()!);
            };
            camera.guide = (_, wish) => walker.guide(camera, wish);
                camera.halt = () => walker.halt(camera);
            camera.walking = name === 'running';
            camera.speed = wheel;
            for (const key of keys) camera.held.add(key);
            try {
                for (let i = 0; i < frames; i++) {
                    if (name.includes('hard stop') && i === 200) camera.held.clear();
                    camera.step(1 / 60);
                    walker.step(camera, renderer, 1 / 60);
                    fastest = Math.max(fastest, Math.hypot(...camera.motion));
                    renderer.frame(camera.view(), null);
                    await idle(gpu);
                    late += renderer.drawn.late;
                    drawn += renderer.drawn.pages;
                    worst = Math.max(worst, renderer.drawn.worst);
                    if (i % 30 !== 12) continue;
                    const m = await compare(gpu, renderer, ground, camera);
                    if (m.holes > m.solid * 0.002) m.keep(`${name} frame ${i}`);
                    if (m.holes / Math.max(1, m.solid) > most) { most = m.holes / m.solid; at = i; }
                    holes += m.holes;
                    solid += m.solid;
                    pictures++;
                }
            } finally {
                camera.held.clear();
                camera.guide = camera.halt = null;
                camera.walking = false;
                camera.look(camera.eye, [0, 0, 0]);
                renderer.feet = null;
                renderer.onFeet = null;
                renderer.soon = null;
                renderer.speed = [0, 0, 0];
                renderer.resize(800, 450);
            }
            const report = `${holes} holes in ${solid.toLocaleString('en-GB')} ground pixels of ${pictures} pictures (most in one: ${(100 * most).toFixed(2)} %, frame ${at}), `
                + `up to ${Math.round(fastest)} m/s, never closer to rock than ${lowest.toFixed(2)} m, ${(100 * late / drawn).toFixed(1)} % of bricks late, the worst ${worst.toFixed(1)} times too coarse`;
            must(lowest > 0, report);
            must(solid > pictures * 500_000, report);
            must(!name.startsWith('falling') || lowest < 30, `${report}: it never came down`);
            must(holes <= solid * 1e-4 && most < 0.002, report);
            return report;
        });
    }
    // With the same keys held the speed must not swing with the land below, nor depend on how long frames take.
    await check('Fast flight, as smooth as it is fast', async () => {
        const said: string[] = [];
        const roll = dice(3);
        for (const [name, above, wheel] of [['60 m up', 60, 60], ['400 m up', 400, 120], ['low', 12, 40]] as const) {
            const went: number[] = [];
            let swing = 0, jerk = 0;
            for (const beat of ['60 a second', '120 a second', 'uneven'] as const) {
                await stand([0.2, 0.6, -0.8], above, 0.5, 0);
                camera.look(camera.eye, camera.eye.map((v, k) => v + MOUNTAINS[k]!) as Vec3);
                const walker = new Walker();
                const post: Parameters<Walker['hear']>[] = [];
                renderer.onFeet = (from, heights, probes) => {
                    post.push([from, heights, probes]);
                    if (post.length > 5) walker.hear(...post.shift()!);
                };
                camera.walking = false;
                camera.speed = wheel;
                camera.guide = (_, wish) => walker.guide(camera, wish);
                camera.halt = () => walker.halt(camera);
                for (let i = 0; i < 12; i++) { walker.step(camera, renderer, 1 / 60); renderer.frame(camera.view(), null); await idle(gpu); }
                camera.held.add('KeyW');
                const speeds: number[] = [];
                let time = 0, way = 0;
                while (time < 9) {
                    const seconds = beat === '60 a second' ? 1 / 60 : beat === '120 a second' ? 1 / 120 : (1 + Math.floor(roll() * 3)) / 120;
                    const was = [...camera.eye] as Vec3;
                    camera.step(seconds);
                    walker.step(camera, renderer, seconds);
                    time += seconds;
                    const metres = Math.hypot(...camera.eye.map((v, k) => v - was[k]!));
                    way += metres;
                    if (time > 1) speeds.push(metres / seconds);
                    renderer.frame(camera.view(), null);
                    await idle(gpu);
                }
                camera.held.clear();
                camera.guide = camera.halt = null;
                renderer.soon = null;
                renderer.speed = [0, 0, 0];
                went.push(way);
                const sorted = [...speeds].sort((a, b) => a - b);
                const middle = sorted[sorted.length >> 1]!;
                swing = Math.max(swing, (sorted.at(-1)! - sorted[0]!) / middle);
                for (let i = 12; i < speeds.length; i++) jerk = Math.max(jerk, Math.abs(speeds[i]! - speeds[i - 12]!) / middle);
            }
            const apart = (Math.max(...went) - Math.min(...went)) / Math.min(...went);
            said.push(`${name}: ${(went[0]! / 9).toFixed(0)} m/s, swings by ${(100 * swing).toFixed(0)} %, at most ${(100 * jerk).toFixed(0)} % within 12 frames, way apart by ${(100 * apart).toFixed(1)} % between frame rates`);
        }
        renderer.feet = null;
        renderer.onFeet = null;
        must(said.every((t) => Number(/swings by (\d+)/.exec(t)![1]) <= 25 && Number(/most (\d+)/.exec(t)![1]) <= 12 && Number(/apart by ([\d.]+)/.exec(t)![1]) <= 3), said.join('; '));
        return said.join('; ');
    });
    // Under the rock that leans out, from all sides and at three speeds. An eye that takes the ground to be always
    // below is thrown on top of it: that is a jump, further in one frame than its speed allows.
    await check('Fast flight, under an overhang from all sides', async () => {
        const up = unit(LEANING);
        const aim = LEANING.map((v, k) => v - up[k]! * 62) as Vec3;
        let flights_ = 0, ceiling = 0, closest = Infinity, jump = 0, jumpAt = '', beneath = 0, frames = 0;
        for (let side = 0; side < 8; side++) {
            for (const speed of [8, 40, 150].filter((_, i) => i !== side % 3)) {
                const walker = new Walker();
                const post: Parameters<Walker['hear']>[] = [];
                renderer.onFeet = (from, heights, probes) => {
                    post.push([from, heights, probes]);
                    closest = Math.min(closest, frames > 0 ? probes[3]! : Infinity);
                    if (post.length > 5) walker.hear(...post.shift()!);
                };
                frames = 0;
                camera.walking = false;
                camera.look(under(side * Math.PI / 4, Math.min(190, 30 + speed * 2.5), 50), aim);
                renderer.deep = 20;
                await settle(gpu, renderer, ground, camera);
                // Some of the sides are hillside. Start where there is air: higher, as often as it takes.
                for (let tries = 0; tries < 9; tries++) {
                    for (let i = 0; i < 12; i++) { walker.step(camera, renderer, 1 / 60); renderer.frame(camera.view(), null); await idle(gpu); }
                    if (walker.nearest > 4) break;
                    camera.eye = camera.eye.map((v, k) => v + up[k]! * 12) as Vec3;
                    walker.forget();
                    post.length = 0;
                }
                await settle(gpu, renderer, ground, camera);
                camera.look(camera.eye, aim);
                camera.guide = (_, wish) => walker.guide(camera, wish);
                camera.halt = () => walker.halt(camera);
                camera.held.add('KeyW');
                flights_++;
                for (let i = 0; i < 460; i++) {
                    camera.speed = speed / Math.max(1, camera.pace);
                    const was = [...camera.eye] as Vec3;
                    camera.step(1 / 60);
                    const allowed = Math.hypot(...camera.motion) / 60;
                    walker.step(camera, renderer, 1 / 60);
                    frames++;
                    const went = Math.hypot(...camera.eye.map((v, k) => v - was[k]!)) - allowed;
                    if (went > jump) { jump = went; jumpAt = `side ${side}, ${speed} m/s, frame ${i}`; }
                    const rel = camera.eye.map((v, k) => v - LEANING[k]!) as Vec3;
                    const high = rel[0] * up[0] + rel[1] * up[1] + rel[2] * up[2];
                    if (high < 0 && Math.hypot(...rel) < 90) beneath++;
                    // Once below it, up against the ceiling: the old fault began two metres under it.
                    if (high < -5 && Math.hypot(...along(up, -high).map((v, k) => v + rel[k]!)) < 35) {
                        camera.held.add('Space');
                        camera.held.delete('KeyW');
                    }
                    ceiling = Math.max(ceiling, camera.held.has('Space') && high < 0 ? 1 / Math.max(0.01, walker.nearest) : 0);
                    renderer.frame(camera.view(), null);
                    await idle(gpu);
                }
                camera.held.clear();
                camera.guide = camera.halt = null;
                renderer.soon = null;
                renderer.speed = [0, 0, 0];
            }
        }
        renderer.feet = null;
        renderer.onFeet = null;
        renderer.soon = null;
        renderer.speed = [0, 0, 0];
        const report = `${flights_} flights, ${beneath} frames under the rock, up to ${(1 / ceiling).toFixed(2)} m from its ceiling, never closer to rock than ${closest.toFixed(2)} m, `
            + `largest jump beyond its speed ${jump.toFixed(2)} m${jump > 0.2 ? ` (${jumpAt})` : ''}`;
        must(beneath > 300 && ceiling > 0.6 && closest > 0 && jump < 0.3, report);
        return report;
    });
    // Fast into the rock, measured against the ground as it is drawn: the walker's own answers come from the parent's
    // field, a guess at the distance, so they cannot tell whether the eye went in. Every frame near rock asks the
    // bricks as drawn, made again with their stones, how far the eye is from them. Five minutes, so it runs only
    // when named: `npm run check -- "fast flight"`.
    if (only?.includes('fast flight')) await check('Fast flight into the rock never goes in', async () => {
        const up = unit(LEANING);
        const roll = dice(7);
        let flights_ = 0, asked = 0, inside = 0, unknown = 0, least = Infinity, leastAt = '', stuck = 0, stuckAt = '', frames = 0;
        const said: string[] = [];
        try {
            for (let n = 0; n < 24; n++) {
                const turn = roll() * 2 * Math.PI, away = 20 + roll() * 120, high = -40 + roll() * 80;
                const speed = [30, 120, 500][n % 3]!;
                const target = LEANING.map((v, k) => v - up[k]! * (20 + roll() * 60)) as Vec3;
                const walker = new Walker();
                const post: Parameters<Walker['hear']>[] = [];
                renderer.onFeet = (from, heights, probes) => {
                    post.push([from, heights, probes]);
                    if (post.length > 5) walker.hear(...post.shift()!);
                };
                camera.walking = false;
                camera.look(under(turn, away, -high), target);
                renderer.deep = 20;
                await settle(gpu, renderer, ground, camera);
                for (let tries = 0; tries < 9; tries++) {
                    for (let i = 0; i < 12; i++) { walker.step(camera, renderer, 1 / 60); renderer.frame(camera.view(), null); await idle(gpu); }
                    if (walker.nearest > 4) break;
                    camera.eye = camera.eye.map((v, k) => v + up[k]! * 12) as Vec3;
                    walker.forget();
                    post.length = 0;
                }
                await settle(gpu, renderer, ground, camera);
                camera.look(camera.eye, target);
                camera.guide = (_, wish) => walker.guide(camera, wish);
                camera.halt = () => walker.halt(camera);
                camera.held.add('KeyW');
                // Some flights slide along the rock as well, and some turn while they go.
                const side = n % 4 === 1 ? 'KeyA' : n % 4 === 2 ? 'KeyD' : null;
                if (side) camera.held.add(side);
                const swing = n % 4 === 3 ? (roll() - 0.5) * 0.06 : 0;
                flights_++;
                let still = 0;
                for (let i = 0; i < 300; i++) {
                    camera.speed = speed / Math.max(1, camera.pace);
                    if (swing) camera.turn(swing);
                    const was = [...camera.eye] as Vec3;
                    camera.step(1 / 60);
                    walker.step(camera, renderer, 1 / 60);
                    frames++;
                    renderer.frame(camera.view(), null);
                    await idle(gpu);
                    // Held against rock the eye may stop; it is stuck if it cannot go back the way it came either.
                    const went = Math.hypot(...camera.eye.map((v, k) => v - was[k]!));
                    still = went < 0.001 ? still + 1 : 0;
                    if (still === 60) {
                        camera.held.clear();
                        camera.held.add('KeyS');
                        let back = 0;
                        for (let j = 0; j < 60; j++) {
                            const from = [...camera.eye] as Vec3;
                            camera.step(1 / 60);
                            walker.step(camera, renderer, 1 / 60);
                            renderer.frame(camera.view(), null);
                            await idle(gpu);
                            back += Math.hypot(...camera.eye.map((v, k) => v - from[k]!));
                        }
                        if (back < 0.5) { stuck++; stuckAt = `flight ${n}, frame ${i}`; }
                        break;
                    }
                    if (!(walker.nearest < 8)) continue;
                    const [t] = await truthAt(gpu, renderer, ground, [[0, 0, 0]]);
                    asked++;
                    if (!t!.known) { unknown++; continue; }
                    if (t!.metres < least) { least = t!.metres; leastAt = `flight ${n} (${speed} m/s), frame ${i}`; }
                    if (t!.metres < 0.03) inside++;
                }
                camera.held.clear();
                camera.guide = camera.halt = null;
                renderer.soon = null;
                renderer.speed = [0, 0, 0];
            }
        } finally {
            camera.held.clear();
            camera.guide = camera.halt = null;
            renderer.feet = null;
            renderer.onFeet = null;
            renderer.soon = null;
            renderer.speed = [0, 0, 0];
        }
        said.push(`${flights_} flights, ${frames} frames, ${asked} of them near rock asked against the ground as drawn (${unknown} where its brick was not made again)`,
            `the eye went in or within 3 cm of it in ${inside}`, `the nearest it came: ${least.toFixed(3)} m (${leastAt})`, `stuck ${stuck} times${stuck ? ` (${stuckAt})` : ''}`);
        must(asked > 300 && inside === 0 && stuck === 0 && unknown < asked * 0.05, said.join('; '));
        return said.join('; ');
    });
    // On foot into the same rock, from all sides, until it is against the head or in the way. Then some of the rays
    // down start in rock and know nothing. One of those, a twentieth part of the mix for the ground under the eye,
    // once put that ground fifty thousand kilometres up, and the eye went with it.
    await check('Walking into the rock that leans out, from all sides', async () => {
        const up = unit(LEANING);
        const aim = LEANING.map((v, k) => v - up[k]! * 62) as Vec3;
        let walks = 0, blind = 0, rise = 0, riseAt = '';
        try {
            for (let side = 0; side < 8; side++) {
                const walker = new Walker();
                const post: Parameters<Walker['hear']>[] = [];
                let walking = false;
                renderer.onFeet = (from, heights, probes) => {
                    post.push([from, heights, probes]);
                    const lost = heights.filter((h) => h > 1e8).length;
                    if (walking && lost > 0 && lost < heights.length) blind++;
                    if (post.length > 5) walker.hear(...post.shift()!);
                };
                camera.walking = false;
                camera.look(under(side * Math.PI / 4, 45, 50), aim);
                renderer.deep = 20;
                await settle(gpu, renderer, ground, camera);
                // Some of the sides are hillside. Start where there is air, then come down onto the ground.
                for (let tries = 0; tries < 9; tries++) {
                    for (let i = 0; i < 12; i++) { walker.step(camera, renderer, 1 / 60); renderer.frame(camera.view(), null); await idle(gpu); }
                    if (walker.nearest > 4) break;
                    camera.eye = camera.eye.map((v, k) => v + up[k]! * 12) as Vec3;
                    walker.forget();
                    post.length = 0;
                }
                camera.walking = true;
                camera.speed = 4;
                camera.guide = (_, wish) => walker.guide(camera, wish);
                camera.halt = () => walker.halt(camera);
                for (let i = 0; i < 30; i++) { camera.step(1 / 60); walker.step(camera, renderer, 1 / 60); renderer.frame(camera.view(), null); await idle(gpu); }
                await settle(gpu, renderer, ground, camera);
                camera.look(camera.eye, aim);
                camera.held.add('KeyW');
                walking = true;
                walks++;
                for (let i = 0; i < 720; i++) {
                    const was = Math.hypot(...camera.eye);
                    camera.step(1 / 60);
                    walker.step(camera, renderer, 1 / 60);
                    const went = Math.hypot(...camera.eye) - was;
                    if (went > rise) { rise = went; riseAt = `side ${side}, frame ${i}`; }
                    renderer.frame(camera.view(), null);
                    await idle(gpu);
                }
                camera.held.clear();
            }
        } finally {
            camera.held.clear();
            camera.walking = false;
            camera.guide = camera.halt = null;
            renderer.feet = null;
            renderer.onFeet = null;
            renderer.soon = null;
            renderer.speed = [0, 0, 0];
        }
        const report = `${walks} walks, ${blind} answers with some rays down started in rock, the eye rose at most `
            + `${rise < 1000 ? rise.toFixed(2) : Math.round(rise).toLocaleString('en-GB')} m in a frame (${riseAt})`;
        // A walker climbs, but never a metre in a sixtieth of a second.
        must(blind > 30 && rise < 1, report);
        return report;
    });
    await check('After all that flying every brick still knows its family', () => treeHolds(gpu, ground));
    // A field is let go and made again, and what stands on the first one must fit what is made from the second.
    await check('Fields made again are the same to the bit', async () => {
        await stand(under(0, 6, 1.5), 1.7, 0.7, -0.4);       // among boulders
        await settle(gpu, renderer, ground, camera);
        const a = await makeAgain(gpu, ground), bare = await makeAgain(gpu, ground, true);
        // As a fast flight sets out, much is dropped and much asked for again in the same frames. Two fields were made into one place then,
        // and slabs of other ground stood in a meadow.
        const flown = { bricks: 0, wrong: 0 };
        const twins = await openTwins(gpu, ground);
        for (let side = 0; side < 4; side++) {
            await stand([0.2, 0.6, -0.8], 12, 0.7 + side * Math.PI / 2, -0.3);
            renderer.resize(2560, 1440);
            await settle(gpu, renderer, ground, camera);
            const walker = new Walker();
            const post: Parameters<Walker['hear']>[] = [];
            renderer.onFeet = (from, heights, probes) => {
                post.push([from, heights, probes]);
                if (post.length > 5) walker.hear(...post.shift()!);
            };
            camera.guide = (_, wish) => walker.guide(camera, wish);
            camera.halt = () => walker.halt(camera);
            camera.speed = 2000;
            for (const key of ['KeyW', 'ShiftLeft']) camera.held.add(key);
            try {
                for (let i = 0; i < 30; i++) {
                    camera.step(1 / 60);
                    walker.step(camera, renderer, 1 / 60);
                    renderer.frame(camera.view(), null);
                    twins.look();
                    await idle(gpu);
                }
            } finally {
                camera.held.clear();
                camera.guide = camera.halt = null;
                renderer.feet = null;
                renderer.onFeet = null;
                renderer.soon = null;
                renderer.speed = [0, 0, 0];
                renderer.resize(800, 450);
            }
            const after = await makeAgain(gpu, ground);
            flown.bricks += after.bricks;
            flown.wrong += after.wrong;
        }
        const sent = await twins.count();
        const report = `${count(a.bricks)} fields made again, ${count(a.wrong)} of them different, in ${count(a.words)} words (${count(bare.wrong)} with their stones left out); `
            + `${a.most} stones on one brick, ${a.lost} lost for want of room; as a fast flight sets out ${count(flown.wrong)} of ${count(flown.bricks)} different, `
            + `and of ${count(sent.fields)} made on the way ${count(sent.twins)} went into the place of another`;
        must(a.bricks > 1000 && a.words === 0 && bare.wrong > 20 && a.lost === 0 && flown.wrong === 0 && sent.fields > 1000 && sent.twins === 0, report);
        return report;
    });
    await check('Detail slides in without a pop', async () => {
        const fall = async (slide: boolean): Promise<{ middle: number; worst: number; single: number; largest: number }> => {
            renderer.look.slide = slide;
            await stand([0.2, 0.6, -0.8], 60, 0, -1.2);
            renderer.resize(2560, 1440);
            await settle(gpu, renderer, ground, camera);
            const seen: Pops[] = [];
            renderer.look.pops = true;
            renderer.onPops = (p) => { seen.push({ ...p }); };
            for (let i = 0; i < 300; i++) {              // 60 m down to 3 m, one per cent closer each frame
                const high = 60 * Math.pow(0.99, i + 1) - 60 * Math.pow(0.99, i);
                camera.eye = camera.eye.map((v, k) => v + camera.up[k]! * high) as Vec3;
                renderer.frame(camera.view(), null);
                await idle(gpu);
            }
            await pause(60);
            renderer.look.pops = false;
            renderer.look.slide = true;
            renderer.onPops = null;
            renderer.resize(800, 450);
            must(seen.length > 100, `only ${seen.length} frames measured`);
            const sorted = (of: (p: Pops) => number): number[] => seen.map(of).sort((a, b) => a - b);
            const patch = sorted((p) => p.patch), single = sorted((p) => p.p999), largest = sorted((p) => p.largest);
            return { middle: patch[patch.length >> 1]!, worst: patch.at(-1)!, single: single[single.length >> 1]!, largest: largest.at(-1)! };
        };
        const tell = (f: Awaited<ReturnType<typeof fall>>): string => `${f.middle} in the middle frame, ${f.worst} in the worst, the worst patch of all ${f.largest}, single pixels ${f.single}`;
        const slide = await fall(true);
        const step = await fall(false);
        const report = `99.9 % of patches change by at most ${tell(slide)}, of 255; switching at once ${tell(step)}`;
        // Bare ground reads 2 and 4. Stones two or three pixels wide still change more than the 3 that were aimed at:
        // see docs/log.md, step 4. This holds what is reached.
        must(slide.middle <= 5 && slide.worst <= 9, report);
        must(step.worst > 1.5 * slide.worst, `${report}: the meter cannot tell them apart`);
        return report;
    });
    const tools = {
        gpu, renderer, ground, camera, check, must, stand, under, leaning: LEANING, read: (buffer: GPUBuffer, bytes?: number) => read(gpu, buffer, bytes),
        settle: () => settle(gpu, renderer, ground, camera), idle: () => idle(gpu),
    };
    await lightChecks(tools);
    await chartChecks(tools);
    await upscaleChecks(tools);
    ground.destroy();

    // Walks and turns with room for far too little, so that bricks are let go and made again all the time.
    await check('Turning with a full store leaves no holes', async () => {
        const small = await buildGround(gpu, { families: 2500, fields: 1075, chunks: 40000 }, true);
        await renderer.setScene(small);
        let open = 0, full = 0, strain = 0;
        try {
            const up = unit([0.2, 0.6, -0.8]);
            camera.look(along(up, RADIUS + 2500), [0, 0, 0]);
            camera.pitch = -0.4;
            for (let i = 0; i < 600; i++) {
                camera.turn(0.045);
                camera.eye = along(unit(camera.eye.map((v, k) => v + camera.heading[k]! * 8) as Vec3), RADIUS + 2500 + 400 * Math.sin(i * 0.02));
                renderer.frame(camera.view(), null);
                if (i % 2 === 1) await idle(gpu);
                if (i > 100) { open += renderer.meter.open; full = Math.max(full, small.stats.full); strain = Math.max(strain, small.stats.strain); }
            }
            must(full > 0.85, `the store was only ${(100 * full).toFixed(0)} % full, so nothing was let go`);
            await settle(gpu, renderer, small, camera);
            const m = await compare(gpu, renderer, small, camera);
            // The same rule as the ground against the exact picture: the sky never shows through, and a sliver of the ground
            // behind a ridge may go either way. Held at full detail, this store once settled with one such pixel at a far
            // ridge, 6 % deeper than the truth, with nothing late and nothing waiting.
            const good = m.through === 0 && m.holes <= m.solid * 3e-5 && m.spilled === 0 && open === 0;
            if (!good) m.keep('full store at rest');
            const report = `${open} gaps left open while turning, store ${(100 * full).toFixed(1)} % full, cells up to ${strain.toFixed(2)} times larger, keep ${small.stats.keep.toFixed(2)}; at rest ${m.holes} holes (${m.through} through to the sky) in ${count(m.solid)} ground pixels`;
            must(good, report);
            return `${report}; ${await treeHolds(gpu, small)}`;
        } finally {
            small.destroy();
        }
    });
}

async function main(): Promise<void> {
    const gpu = await openGpu(() => undefined);
    const renderer = new Renderer(gpu, navigator.gpu.getPreferredCanvasFormat());
    renderer.resize(800, 450);
    // Shape and colour are checked in plain light. What real light does has checks of its own: light.ts.
    renderer.look.plain = true;

    await check('Frame record reaches the shader', () => recordArrives(gpu, 'Frame'));
    await check('Page record reaches the shader', () => recordArrives(gpu, 'Page'));
    await check('The ground is kept in halves that round as f16 does', () => halvesRound(gpu));
    await check('The world is as round on every card', () => worldIsRound(gpu));
    await check('A brick is its parent refined, to the bit', () => refinesExactly(gpu));
    await check('Nearest wins in two 32-bit words as it does in 64 bits', () => nearestInTwoWords(gpu));
    await check('A slow built-in card is pointed out, and no other', async () => slowCardIsNamed());

    await check('Places hold on a world as large as the Earth', () => placesHold(gpu));
    await check('The governor keeps frames short on every card', governorHolds);
    await check('A marble keeps its size as you come closer', () => keepsItsSize(gpu, renderer));
    const specs: MarbleSpec[] = marbleField(1e6);
    const scene = await buildMarbles(gpu, specs);
    const splats = await unpack(gpu, scene);
    await renderer.setScene(scene);
    await check('Splats lie on their sphere', async () => onTheSphere(scene, splats));
    await check('Any first part of a page covers it', async () => evenOrder(scene, splats));

    const camera = new Camera();
    const big = scene.spheres[0]!;
    const views: [string, Vec3, Vec3][] = [
        ['far, thinned', [6, 15, -34], [0, 1, 0]],
        ['middle distance', [3, 6, -16], [0, 2, 0]],
        ['close, splats many pixels wide', [0.4, 3.4, -big[3] - 1.1], [0, 3.1, 0]],
        ['across the field, low', [-14, 1.2, -9], [3, 1.5, 2]],
    ];
    for (const [name, from, to] of views) {
        camera.look(from, to);
        await check(`Picture against exact spheres, ${name}`, () => matchesSpheres(gpu, renderer, scene, splats, camera));
    }
    await check('Rough ground never shines', () => noGlare(gpu, renderer));
    await check('Drawing every splat changes no surface', async () => {
        renderer.look.everything = true;
        camera.look([3, 6, -16], [0, 2, 0]);
        try { return await matchesSpheres(gpu, renderer, scene, splats, camera); } finally { renderer.look.everything = false; }
    });
    await check('Thinning draws less from afar', async () => {
        const count = async (from: Vec3): Promise<number> => {
            camera.look(from, [0, 1, 0]);
            for (let i = 0; i < 24; i++) {
                renderer.frame(camera.view(), null);
                await gpu.device.queue.onSubmittedWorkDone();
            }
            await new Promise((done) => { setTimeout(done, 60); });
            return renderer.drawn.splats;
        };
        const near = await count([3, 8, -26]);
        const far = await count([12, 60, -160]);
        must(near > 0 && far > 0, `the counter read ${near} and ${far}`);
        must(far < near / 4, `${near} splats near but still ${far} from six times as far`);
        return `${near.toLocaleString('en-GB')} splats at 28 m, ${far.toLocaleString('en-GB')} at 171 m, of ${scene.splatCount.toLocaleString('en-GB')}`;
    });
    scene.destroy();
    await groundChecks(gpu, renderer);
    await check('No GPU errors', async () => {
        await gpu.device.queue.onSubmittedWorkDone();
        must(gpu.errors.length === 0, gpu.errors.slice(0, 3).join(' | '));
        return 'none reported';
    });
}

main().then(() => {
    Object.assign(window, { outcomes, pictures });
    document.documentElement.dataset.ready = 'true';
}, (error: unknown) => {
    document.getElementById('trouble')!.textContent = error instanceof Error ? error.stack ?? error.message : String(error);
    document.documentElement.dataset.ready = 'failed';
});
