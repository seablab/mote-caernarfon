/**
 * WHY: the checks of step 6. Shadows must fall where a ray to the sun says, and must neither lag behind the sun nor
 * swim or crawl while the eye moves. Points on the ground are remembered and the light on them is followed.
 */
import type { Camera, Vec3 } from '../camera.ts';
import type { Gpu } from '../gpu/device.ts';
import type { Renderer } from '../gpu/frame.ts';
import { bind, computeProgram } from '../gpu/programs.ts';
import { Day } from '../world/day.ts';
import type { Ground } from '../world/ground.ts';
import { wholeNodes } from './again.ts';

export interface Tools {
    gpu: Gpu; renderer: Renderer; ground: Ground; camera: Camera;
    check(name: string, run: () => Promise<string>): Promise<void>;
    must(ok: boolean, otherwise: string): void;
    read(buffer: GPUBuffer, bytes?: number): Promise<ArrayBuffer>;
    settle(): Promise<void>;
    stand(place: Vec3, above: number, side: number, pitch: number): Promise<void>;
    idle(): Promise<unknown>;
    /** The rock that leans out, and a place below it, by direction, metres away and metres lower. */
    leaning: Vec3;
    under(turn: number, away: number, lower: number): Vec3;
}

const APART = 8;        // check-shade.wgsl
export const PLACE: Vec3 = [0.2, 0.6, -0.8];

/** Points on the ground, and what they see of the sun and the sky. */
export class Followed {
    private readonly t: Tools;
    private readonly points: GPUBuffer;
    private readonly answers: GPUBuffer;
    private readonly programs: Record<'remember' | 'ask' | 'march_there' | 'march_all' | 'buried' | 'lit_at' | 'specks', GPUComputePipeline>;

    private constructor(t: Tools, programs: Followed['programs']) {
        this.t = t;
        this.programs = programs;
        const count = Math.floor(t.renderer.width / APART) * Math.floor(t.renderer.height / APART);
        const { STORAGE, COPY_SRC, COPY_DST } = GPUBufferUsage;
        this.points = t.gpu.device.createBuffer({ size: count * 48, usage: STORAGE | COPY_SRC });
        this.answers = t.gpu.device.createBuffer({ size: count * 16, usage: STORAGE | COPY_SRC | COPY_DST });
    }

    static async here(t: Tools): Promise<Followed> {
        const make = (entry: string): Promise<GPUComputePipeline> => computeProgram(t.gpu, 'check-shade', { entry });
        const [remember, ask, march_there, march_all, buried, lit_at, specks] = await Promise.all([
            make('remember'), make('ask'), make('march_there'), make('march_all'), make('buried'), make('lit_at'), make('specks'),
        ]);
        const f = new Followed(t, { remember, ask, march_there, march_all, buried, lit_at, specks });
        f.remember();
        return f;
    }

    /** Takes the points from the picture as it is now. */
    remember(): void {
        const { renderer } = this.t;
        this.run('remember', [renderer.uniform, ...Array<null>(9).fill(null), renderer.smoothed!.createView(), renderer.offsets!.createView(), this.points],
            Math.ceil(renderer.width / APART / 8), Math.ceil(renderer.height / APART / 8));
    }

    private run(name: keyof Followed['programs'], things: (GPUBuffer | GPUTextureView | GPUSampler | null)[], x: number, y = 1): void {
        const { gpu } = this.t;
        const encoder = gpu.device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.programs[name]);
        pass.setBindGroup(0, bind(gpu, this.programs[name], ...things));
        pass.dispatchWorkgroups(x, y);
        pass.end();
        gpu.device.queue.submit([encoder.finish()]);
    }

    /** Four numbers a point: how much of the sun is free, the same by a ray, the share of sky, the same by rays. -1: no ground. */
    async ask(ray = false): Promise<Float32Array> {
        const { gpu, renderer, ground, read } = this.t;
        const size = Math.ceil(this.points.size / 48 / 64);
        this.run('ask', [renderer.uniform, null, null, ...renderer.charts.looks, null, null, this.points, this.answers, null, renderer.charts.rows], size);
        if (ray) {
            const nodes = await wholeNodes(gpu, ground);
            this.run('march_there', [renderer.uniform, nodes, ground.ground!.field, ...Array<null>(9).fill(null), this.points, this.answers], size);
            nodes.destroy();
        }
        return new Float32Array(await read(this.answers));
    }

    /** Share of sky by charts and by rays, for one point in eight. */
    async sky(): Promise<[number, number][]> {
        const { gpu, renderer, ground, idle } = this.t;
        const nodes = await wholeNodes(gpu, ground), { field } = ground.ground!;
        const part = gpu.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        for (let k = 0; k < 6; k++) {       // in parts, or the whole computer would wait for one long pass
            gpu.device.queue.writeBuffer(part, 0, new Uint32Array([k, 0, 0, 0]));
            this.run('march_all', [renderer.uniform, nodes, field, ...Array<null>(9).fill(null), this.points, this.answers, part], Math.ceil(this.points.size / 48 / 512));
            await idle();
        }
        nodes.destroy();
        const a = await this.ask();
        const pairs: [number, number][] = [];
        for (let i = 0; i < a.length; i += 32) if (a[i]! >= 0) pairs.push([a[i + 2]!, a[i + 3]!]);
        return pairs;
    }

    /** Four numbers a point: how buried the sky light took it to be, how many texels the chart's own top round it stands
     *  over it, how far the ground there faces up, the share of sky. -1: no ground. */
    async buried(): Promise<Float32Array> {
        const { renderer, read } = this.t;
        this.run('buried', [renderer.uniform, null, null, ...renderer.charts.looks, null, null, this.points, this.answers, null, renderer.charts.rows],
            Math.ceil(this.points.size / 48 / 64));
        return new Float32Array(await read(this.answers));
    }

    /** Four numbers a point: sun free, r + g + b, r, and b in the drawn picture. -1: no ground. */
    async litAt(): Promise<Float32Array> {
        const { renderer, read } = this.t;
        const [charts, depths, tiles, , , level, nearer] = renderer.charts.looks;
        this.run('lit_at', [renderer.uniform, null, null, charts!, depths!, tiles!, null, null, level!, nearer!, renderer.smoothed!.createView(), null, this.points, this.answers, null, renderer.charts.rows],
            Math.ceil(this.points.size / 48 / 64));
        return new Float32Array(await read(this.answers));
    }

    /** How many tiles of 4 x 4 pixels inside `box` (`x0, y0, x1, y1`) hold a speck of sun where a ray says none arrives. */
    async specks(box?: [number, number, number, number]): Promise<number> {
        const { gpu, renderer, ground, read } = this.t;
        const nodes = await wholeNodes(gpu, ground), { field } = ground.ground!;
        const rect = box ?? [20, 20, Math.floor(renderer.width * 0.88), renderer.height - 20];
        const part = gpu.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        gpu.device.queue.writeBuffer(part, 0, new Uint32Array(rect));
        const encoder = gpu.device.createCommandEncoder();
        encoder.clearBuffer(this.answers);
        gpu.device.queue.submit([encoder.finish()]);
        const [charts, depths, tiles, , , level, nearer] = renderer.charts.looks;
        this.run('specks', [renderer.uniform, nodes, field, charts!, depths!, tiles!, null, null, level!, nearer!, renderer.smoothed!.createView(), renderer.offsets!.createView(), null, this.answers, part, renderer.charts.rows],
            Math.ceil((rect[2]! - rect[0]!) / 8), Math.ceil((rect[3]! - rect[1]!) / 8));
        const a = new Float32Array(await read(this.answers));
        part.destroy();
        nodes.destroy();
        let count = 0;
        for (let i = 0; i < a.length; i += 4) if (a[i]! > 0.5) count++;
        return count;
    }

    /** How far each point faces the sun, or -1 where there is none. */
    async facing(sun: Vec3): Promise<Float32Array> {
        const raw = await this.t.read(this.points);
        const u32 = new Uint32Array(raw), f32 = new Float32Array(raw);
        const out = new Float32Array(raw.byteLength / 48);
        for (let k = 0; k < out.length; k++) {
            const b = k * 12;       // check-shade.wgsl `Point`: there at word 3, the normal at words 8 to 10
            out[k] = u32[b + 3] ? f32[b + 8]! * sun[0] + f32[b + 9]! * sun[1] + f32[b + 10]! * sun[2] : -1;
        }
        return out;
    }

    destroy(): void { this.points.destroy(); this.answers.destroy(); }
}

/** Differences of one of the numbers, sorted. */
function apart(a: Float32Array, b: Float32Array, k: number): number[] {
    const d: number[] = [];
    for (let i = 0; i < a.length; i += 4) if (a[i]! >= 0 && b[i]! >= 0) d.push(Math.abs(a[i + k]! - b[i + k]!));
    return d.sort((x, y) => x - y);
}
const at = (sorted: number[], share: number): number => sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * share))] ?? NaN;
const sum = (a: number[]): number => a.reduce((x, y) => x + y, 0);
export const percent = (v: number, digits = 1): string => `${(100 * v).toFixed(digits)} %`;

export async function lightChecks(t: Tools): Promise<void> {
    const { renderer, camera, check, must, settle, stand, idle } = t;
    const { look } = renderer;
    const before = { plain: look.plain, sun: look.sun };
    look.plain = false;
    const frames = async (n: number, each?: (i: number) => void): Promise<void> => {
        for (let i = 0; i < n; i++) { each?.(i); renderer.frame(camera.view(), null); await idle(); }
    };
    /** Every chart anew, for the sun and the eye as they are now. */
    const afresh = async (): Promise<void> => { renderer.charts.hurry = 99; await frames(8); renderer.charts.hurry = 0; };

    /** The same for `turns` ways the charts of the sun may lie, through a quarter turn. How a texel lies on the ground decides what light
     * finds its way past it. The charts keep the way they lie while the sun moves, so from one look alone the answer hung on
     * where the sun had been in the checks before. */
    const asChartsTurn = async <T>(turns: number, look_: (f: Followed) => Promise<T>): Promise<T[]> => {
        const found: T[] = [];
        for (let turn = 0; turn < turns; turn++) {
            lay(0.5 * Math.PI * turn / turns);
            await afresh();
            const f = await Followed.here(t);
            found.push(await look_(f));
            f.destroy();
        }
        return found;
    };
    /** Turns the sun's charts about the sun: at 0 one of their edges is level. */
    const lay = (turn: number): void => {
        const { sun } = look, far = Math.hypot(...camera.eye);
        const up = camera.eye.map((v) => v / far) as Vec3;
        const level: Vec3 = [up[1] * sun[2] - up[2] * sun[1], up[2] * sun[0] - up[0] * sun[2], up[0] * sun[1] - up[1] * sun[0]];
        const size = Math.hypot(...level);
        renderer.charts['north'] = level.map((v, k) => v / size * Math.cos(turn) + up[k]! * Math.sin(turn)) as Vec3;
    };

    for (const [name, above, hours, pitch] of [['mountains in the evening', 700, 17.6, -0.2], ['hills in the evening', 60, 17.7, -0.25], ['a range from far up', 12000, 17.5, -0.6]] as const) {
        await check(`Shadows fall where rays to the sun say, ${name}`, async () => {
            renderer.resize(1600, 900);
            await stand(PLACE, above, 0.5, pitch);
            look.sun = new Day(PLACE, hours).sun;
            await settle();
            await frames(30);
            const f = await Followed.here(t);
            const a = await f.ask(true);
            f.destroy();
            let all = 0, shade = 0, soft = 0, lit = 0, dark = 0;
            for (let i = 0; i < a.length; i += 4) {
                if (a[i]! < 0) continue;
                all++;
                if (a[i + 1] === 0) shade++;
                if (a[i]! > 0.05 && a[i]! < 0.95) { soft++; continue; }
                if (a[i]! >= 0.95 && a[i + 1] === 0) lit++;
                if (a[i]! <= 0.05 && a[i + 1] === 1) dark++;
            }
            const report = `${all} points, ${percent(shade / all)} in shade, ${percent(soft / all)} at an edge; lit though a ray is blocked ${percent(lit / all, 2)}, dark though it is free ${percent(dark / all, 2)}`;
            // The march knows no loose stones, and near the ground in the evening those throw long shadows.
            must(all > 5000 && shade > 0.08 * all && shade < 0.95 * all && lit < 0.01 * all && dark < (above < 100 ? 0.06 : 0.02) * all, report);
            return report;
        });
    }

    for (const [name, look_at] of [
        ['standing among stones', () => stand(PLACE, 1.7, 0.5, -0.3)], ['a valley from 300 m up', () => stand([0.2, 0.6, -0.8], 300, 2.5, -0.4)],
        ['under the leaning rock, looking down', async () => { renderer.deep = 20; camera.look(t.under(0, 70, 45), t.under(0, 20, 80)); }],
        ['under the leaning rock', async () => { renderer.deep = 20; camera.look(t.under(5.5, 60, 50), t.leaning); }],
    ] as const) {
        await check(`Sky light matches rays in all directions, ${name}`, async () => {
            renderer.resize(1600, 900);
            // Each way the eye looks shows other stones, and the charts miss more of some than of others: among stones
            // one way alone was 1.0 to 3.0 points off. So the place is judged from four, never from whichever way the
            // check before happened to leave the eye looking.
            const ways: Vec3[] = name === 'standing among stones' ? [[0, 0, 1], [1, 0, 0], [0, 0, -1], [-1, 0, 0]] : [[0, 0, 1]];
            const pairs: [number, number][] = [];
            for (const way of ways) {
                camera.heading = way;
                await look_at();
                await settle();
                await frames(60);
                const f = await Followed.here(t);
                pairs.push(...await f.sky());
                f.destroy();
            }
            const off = pairs.map(([a, b]) => Math.abs(a - b)).sort((x, y) => x - y);
            const mean = (k: 0 | 1): number => pairs.reduce((s, p) => s + p[k], 0) / pairs.length;
            const report = `${pairs.length} points; share of sky ${percent(mean(0))}, by rays ${percent(mean(1))}; off by ${percent(at(off, 0.5))} for the middle point, ${percent(at(off, 0.9))} for all but a tenth`;
            // Among stones at step 6 the charts matched the rays within half a point from all four ways. The quality pass after
            // it (coarse charts keep the upper surface across a rim, roofs are passed down, charts overlap less) ended light
            // bleeding into shade and cost about two points of sky among stones: 2.0 from the four together.
            const most = name.startsWith('under') ? 0.08 : name === 'standing among stones' ? 0.03 : 0.02;
            must(pairs.length > 500 && Math.abs(mean(0) - mean(1)) < most && at(off, 0.5) < (name.startsWith('under') ? 0.12 : 0.04), report);
            return report;
        });
    }

    // The owner's view of 2026-12-19: a boulder on snow in the afternoon, a few metres off. Each chart from above keeps a
    // boulder's top across every texel the boulder touches. Passed down to the next smaller chart as a roof, that roofed the
    // open snow beside it in the larger chart's squares, the sky light took the place for buried under the rock, and its
    // shade had a band of other light that ended in steps.
    await check('The shade of a boulder has no steps', async () => {
        renderer.resize(1600, 900);
        const eye: Vec3 = [3351607.084441035, 3249949.6645677104, -4341352.98141288];
        const heading: Vec3 = [0.7886880880841857, 0.007829883252727547, 0.6147436804411741];
        const up = Math.hypot(...eye), pitch = -0.5135;
        camera.look(eye, eye.map((v, k) => v + heading[k]! * Math.cos(pitch) + eye[k]! / up * Math.sin(pitch)) as Vec3);
        renderer.deep = 0.8;
        look.sun = [0.984286778758981, 0.17364817766693033, -0.0320288550095511];
        await settle();
        // A roof comes down one chart a frame. Drawn at the page's pace, how far it had come depended on the check before.
        await afresh();
        await frames(10);
        const f = await Followed.here(t);
        const a = await f.buried();
        f.destroy();
        let all = 0, buried = 0, open = 0;
        for (let i = 0; i < a.length; i += 4) {
            if (a[i]! < 0) continue;
            all++;
            if (a[i]! < 0.5) continue;
            buried++;
            if (a[i + 1]! < 3) open++;
        }
        const report = `${all} points, ${buried} taken for buried under a rock, ${open} of them with nothing over them in the chart from above`;
        must(all > 5000 && buried > 20 && open <= 0.02 * buried, report);
        return report;
    });

    // Close to the same boulder's shadow on snow. Steep splats on the stone's side must leave no pinholes in the sun chart
    // that leak bright specks into the shade, and the rock's shaded back must not throw direct sun back onto the snow beside
    // or under it and make that snow brighter than the shade further out.
    await check('The shade of a boulder has no specks and darkens towards the rock', async () => {
        renderer.resize(1920, 1080);
        camera.look([3351607.225, 3249949.979, -4341352.3], [3351606.58, 3249949.064, -4341351.573]);
        renderer.deep = 0.26;
        look.sun = [0.984286778758981, 0.17364817766693033, -0.0320288550095511];
        await settle();
        await afresh();
        await afresh();
        await frames(10);
        const f = await Followed.here(t);
        await f.sky();
        const sky = await f.ask();
        const lit = await f.litAt();
        f.destroy();
        const specks = await asChartsTurn(12, (f) => f.specks());
        let nearN = 0, nearSum = 0, nearRed = 0, farN = 0, farSum = 0, farRed = 0;
        for (let i = 0; i < sky.length; i += 32) {
            if (sky[i]! < 0 || lit[i]! > 0.01 || lit[i + 3]! < 0.032) continue;
            const raySky = sky[i + 3]!;
            if (raySky >= 0.42 && raySky <= 0.62) {
                nearN++; nearSum += lit[i + 1]!; nearRed += lit[i + 2]!;
            } else if (raySky >= 0.72 && raySky <= 0.88) {
                farN++; farSum += lit[i + 1]!; farRed += lit[i + 2]!;
            }
        }
        const nearMean = nearSum / Math.max(nearN, 1), farMean = farSum / Math.max(farN, 1);
        const nearR = nearRed / Math.max(nearN, 1), farR = farRed / Math.max(farN, 1);

        // High above a layered cliff butte at 1440 lines (`charts_from = 9`, `half_ = 256..512 m`), where fine cliff bricks
        // are thinned onto mid-range sun charts: neither steep rock beds nor thinned splats may leak sun pinholes.
        renderer.resize(2560, 1440);
        const eEye: Vec3 = [1245647.9383769166, 3807066.022520222, -4958518.714782269];
        const eHeading: Vec3 = [-0.9804039580355407, 0.09881716735723306, -0.17042079246306321];
        const eUp = Math.hypot(...eEye), ePitch = -0.49760611828507506;
        camera.look(eEye, eEye.map((v, k) => v + eHeading[k]! * Math.cos(ePitch) + eEye[k]! / eUp * Math.sin(ePitch)) as Vec3);
        renderer.deep = 143;
        look.sun = [-0.5113078386358879, 0.17364817766693033, -0.8416713162169962];
        await settle();
        const cliffSpecks = await asChartsTurn(12, (f) => f.specks([920, 840, 1600, 1020]));

        const report = `speck tiles at the boulder ${specks.join(' ')}, at the cliff ${cliffSpecks.join(' ')}; shaded snow near the rock (${nearN} points) light ${nearMean.toFixed(4)} (red ${nearR.toFixed(4)}), further out (${farN} points) ${farMean.toFixed(4)} (red ${farR.toFixed(4)})`;
        must(sum(specks) <= 3 && sum(cliffSpecks) <= 3 && nearN > 15 && farN > 40 && nearMean <= farMean * 1.02 && nearR <= farR * 1.15, report);
        return report;
    });

    // Under a boulder's overhang and under a flying mote in the evening, the chart chosen for the overhang's rim and the
    // valley beyond must come from the world-space roof height rather than camera distance, and a higher coarse top must not
    // turn the horizon beside a flying mote into a dark wall.
    await check('Sky light under a rock and a flying mote stays put while the eye moves', async () => {
        renderer.resize(1600, 900);
        const p1Eye: Vec3 = [3351607.084441035, 3249949.6645677104, -4341352.98141288];
        const p1Heading: Vec3 = [0.7886880880841857, 0.007829883252727547, 0.6147436804411741];
        const lookFrom = (eye: Vec3, heading: Vec3, pitch: number): void => {
            const up = Math.hypot(...eye);
            camera.look(eye, eye.map((v, k) => v + heading[k]! * Math.cos(pitch) + eye[k]! / up * Math.sin(pitch)) as Vec3);
        };
        lookFrom(p1Eye, p1Heading, -0.5135);
        renderer.deep = 0.6;
        look.sun = [0.984286778758981, 0.17364817766693033, -0.0320288550095511];
        await settle();
        await afresh();
        await afresh();
        await frames(10);
        const fb = await Followed.here(t);
        const bFirst = await fb.ask();
        let bLast = bFirst, bStep = 0;
        const { prepare } = t.ground;
        t.ground.prepare = undefined;
        const bAhead = camera.view().ahead;
        for (let i = 0; i < 40; i++) {
            camera.eye = camera.eye.map((v, k) => v + bAhead[k]! * 0.015) as Vec3;
            await frames(1);
            const now = await fb.ask();
            bStep = Math.max(bStep, at(apart(bLast, now, 2), 0.999));
            bLast = now;
        }
        t.ground.prepare = prepare;
        const bWhole = at(apart(bFirst, bLast, 2), 0.995);
        fb.destroy();

        const p4Eye: Vec3 = [2969647.6632263158, 3434286.980505652, -4474184.366682757];
        const p4Heading: Vec3 = [0.12333682758302116, -0.8250529780951563, -0.5514305126650768];
        lookFrom(p4Eye, p4Heading, -0.20990611828507394);
        renderer.deep = 100;
        look.sun = [0.6575835469514006, 0.17364817766693033, 0.7330963027950484];
        await settle();
        await afresh();
        await afresh();
        await frames(12);
        const fm = await Followed.here(t);
        const pairs = await fm.sky();
        const off = pairs.map(([a, b]) => Math.abs(a - b)).sort((x, y) => x - y);
        const mFirst = await fm.ask();
        // Follow the valley and hillock ground below the flying mote (rows below the top third, which holds the mote itself).
        const groundFrom = Math.floor(renderer.height * 0.35 / APART) * Math.floor(renderer.width / APART) * 4;
        let mLast = mFirst, mStep = 0;
        const mPath = new Float32Array(mFirst.length);
        t.ground.prepare = undefined;
        const mAhead = camera.view().ahead;
        for (let i = 0; i < 60; i++) {
            camera.eye = camera.eye.map((v, k) => v + mAhead[k]! * (40 / 60)) as Vec3;
            await frames(1);
            const now = await fm.ask();
            const step: number[] = [];
            for (let k = groundFrom; k < now.length; k += 4) {
                if (mLast[k]! >= 0 && now[k]! >= 0) {
                    const dv = Math.abs(now[k + 2]! - mLast[k + 2]!);
                    step.push(dv);
                    mPath[k + 2]! += dv;
                }
            }
            step.sort((x, y) => x - y);
            mStep = Math.max(mStep, at(step, 0.99));
            mLast = now;
        }
        t.ground.prepare = prepare;
        const mBack: number[] = [];
        for (let k = groundFrom; k < mPath.length; k += 4) {
            if (mFirst[k]! >= 0 && mLast[k]! >= 0) mBack.push(mPath[k + 2]! - Math.abs(mLast[k + 2]! - mFirst[k + 2]!));
        }
        mBack.sort((x, y) => x - y);
        fm.destroy();
        const report = `boulder step ${percent(bStep)} (whole 99.5 % ${percent(bWhole)}); flying mote vs rays 95 % under ${percent(at(off, 0.95))}, ground step 99 % ${percent(mStep)} (tremble 99 % ${percent(at(mBack, 0.99))})`;
        must(pairs.length > 500 && bStep < 0.04 && bWhole < 0.08 && at(off, 0.95) < 0.22 && mStep < 0.035 && at(mBack, 0.99) < 0.08, report);
        return report;
    });

    // Flying fast into a large shaded mountain face: lagging top charts and bricks still coarse for small top charts must
    // hand over smoothly to larger ones rather than showing empty skylines in jagged bands or ringing square blocks.
    await check('Sky light holds across a shaded slope while flying fast', async () => {
        renderer.resize(1600, 900);
        const sEye: Vec3 = [3351565.0, 3249935.0, -4341385.0];
        const sHeading: Vec3 = [0.7886880880841857, 0.007829883252727547, 0.6147436804411741];
        const up = Math.hypot(...sEye), pitch = -0.32;
        const lookSlope = (eye: Vec3): void => {
            camera.look(eye, eye.map((v, k) => v + sHeading[k]! * Math.cos(pitch) + eye[k]! / up * Math.sin(pitch)) as Vec3);
        };
        lookSlope(sEye);
        look.sun = new Day(sEye, 18.15).sun;
        const ahead = camera.view().ahead;
        const endEye = sEye.map((v, k) => v + ahead[k]! * (36 * 5.5)) as Vec3;
        lookSlope(endEye);
        renderer.deep = 12;
        await settle();
        const { prepare } = t.ground;
        t.ground.prepare = undefined;
        lookSlope(sEye);
        renderer.deep = 110;
        await afresh();
        await frames(10);
        for (let i = 0; i < 36; i++) {
            camera.eye = camera.eye.map((v, k) => v + ahead[k]! * 5.5) as Vec3;
            renderer.deep = 110 - (98 * (i + 1)) / 36;
            await frames(1);
        }
        const f = await Followed.here(t);
        const now = await f.ask();
        await afresh();
        await frames(12);
        const truth = await f.ask();
        t.ground.prepare = prepare;
        f.destroy();
        const d: number[] = [];
        for (let i = 0; i < now.length; i += 4) if (now[i]! >= 0 && truth[i]! >= 0 && truth[i]! <= 0.02) d.push(Math.abs(now[i + 2]! - truth[i + 2]!));
        d.sort((x, y) => x - y);
        const mean = d.reduce((x, y) => x + y, 0) / Math.max(d.length, 1);
        const report = `${d.length} shaded points at 330 m/s; sky off settled charts by ${percent(mean, 2)} on the mean, 99.5 % under ${percent(at(d, 0.995))}`;
        must(d.length > 5000 && mean < 0.02 && at(d, 0.995) < 0.10, report);
        return report;
    });

    // Close to a boulder wall, across boulders on a steep shaded sunset slope, and flying towards a valley shadow edge:
    // vertical rock sides must not take small bumps above them for a roof, snow at a boulder's foot must not glow warmer
    // than open shaded snow or leak sunward sky through the rock, rock undersides must keep their horizon sky, and bricks
    // splitting across a sun chart's hole must not cycle distant shadow edges.
    await check('Rocks on a shaded slope have no bright rings, wall spikes, or cycling far shadows', async () => {
        renderer.resize(1600, 900);
        const lookFrom = (eye: Vec3, heading: Vec3, pitch: number): void => {
            const up = Math.hypot(...eye);
            camera.look(eye, eye.map((v, k) => v + heading[k]! * Math.cos(pitch) + eye[k]! / up * Math.sin(pitch)) as Vec3);
        };
        const sun: Vec3 = [0.984286778758981, 0.17364817766693033, -0.0320288550095511];
        look.sun = sun;

        // 1. Close vertical rock face and rock-to-snow crease.
        lookFrom([-572876.1762585228, 6076183.612344341, -1835910.863797801],
            [0.6834675501176679, 0.26942850122374534, 0.6784396735631543], -0.2825);
        renderer.deep = 0.33;
        await settle();
        await afresh();
        await frames(10);
        const fb = await Followed.here(t);
        await fb.sky();
        const skyB = await fb.ask();
        const burB = await fb.buried();
        fb.destroy();
        let wallSpikes = 0, creaseN = 0, creaseBias = 0;
        for (let i = 0; i < burB.length; i += 4) {
            if (burB[i]! < 0) continue;
            if (burB[i + 2]! < 0.04 && burB[i]! > 0.25) wallSpikes++;
            if (i % 32 === 0 && burB[i]! > 0.5 && burB[i + 2]! > 0.45) {
                creaseN++;
                creaseBias += skyB[i + 2]! - skyB[i + 3]!;
            }
        }
        const meanCrease = creaseBias / Math.max(creaseN, 1);

        // 2. Boulders on a shaded hillside at 5 deg sunset: undersides and snow collars.
        const aEye: Vec3 = [-618381.8792918472, 6081704.177479148, -1800263.9729855924];
        const aHeading: Vec3 = [0.9930907348952018, 0.11166055328942091, 0.03609311713344362];
        lookFrom(aEye, aHeading, -0.1187);
        renderer.deep = 6.9;
        await settle();
        await afresh();
        await frames(10);
        const fa = await Followed.here(t);
        await fa.sky();
        const skyA = await fa.ask();
        const burA = await fa.buried();
        const litA = await fa.litAt();
        fa.destroy();
        let bellyN = 0, bellyErr = 0, ringN = 0, ringRed = 0, openN = 0, openRed = 0;
        for (let i = 0; i < burA.length; i += 4) {
            if (burA[i]! < 0 || litA[i]! > 0.01) continue;
            const nUp = burA[i + 2]!;
            if (i % 32 === 0 && nUp < -0.25) {
                bellyN++;
                bellyErr += Math.abs(skyA[i + 2]! - skyA[i + 3]!);
            }
            if (nUp > 0.65 && litA[i + 3]! > 0.008) {
                if (burA[i]! > 0.35) { ringN++; ringRed += litA[i + 2]!; }
                else if (burA[i]! < 0.05) { openN++; openRed += litA[i + 2]!; }
            }
        }
        const meanBelly = bellyErr / Math.max(bellyN, 1);
        const rRing = ringRed / Math.max(ringN, 1), rOpen = openRed / Math.max(openN, 1);

        // 3. Far shadow edges while flying on, from charts drawn afresh, in three views of the slope that show many. A point
        // cycles if its light goes back and forth: by more, on the way, than from the first frame to the last.
        const up = Math.hypot(...aEye);
        const lookOver = async (above: number, turn: number): Promise<void> => {
            lookFrom(aEye.map((v) => v + (v / up) * above) as Vec3, aHeading, -0.1187);
            camera.turn(turn);
            renderer.deep = 8 + above;
            await settle();
            lay(0.4);
            await afresh();
            await frames(20);
        };
        let followed = 0, cycling = 0;
        for (const [above, turn] of [[100, 2.6], [300, 1.57], [300, 2.6]] as const) {
            await lookOver(above, turn);
            const fs = await Followed.here(t);
            const first = await fs.ask();
            let last = first;
            const path = new Float32Array(first.length);
            const ahead = camera.view().ahead;
            for (let i = 0; i < 40; i++) {
                camera.eye = camera.eye.map((v, k) => v + ahead[k]! * (above / 25)) as Vec3;
                await frames(1);
                const now = await fs.ask();
                for (let k = 0; k < now.length; k += 4) if (last[k]! >= 0 && now[k]! >= 0) path[k]! += Math.abs(now[k]! - last[k]!);
                last = now;
            }
            fs.destroy();
            for (let k = 0; k < path.length; k += 4) {
                if (first[k]! < 0 || last[k]! < 0) continue;
                followed++;
                if (path[k]! - Math.abs(last[k]! - first[k]!) > 0.05) cycling++;
            }
        }

        // The same slope from 200 m up, where two charts meet: bricks that split across the hole in the larger one shade
        // ground there that lies open to the sun. Open: the rays of a point and of all eight round it get through.
        await lookOver(200, 1.57);
        const row = Math.floor(renderer.width / APART), around = [-row - 1, -row, -row + 1, -1, 0, 1, row - 1, row, row + 1];
        let sunny = 0, shaded = 0;
        for (const open of await asChartsTurn(8, (f) => f.ask(true))) {
            for (let i = 0; i < open.length / 4; i++) {
                if (i % row === 0 || i % row === row - 1 || open[i * 4]! < 0 || !around.every((d) => open[(i + d) * 4 + 1] === 1)) continue;
                sunny++;
                if (open[i * 4]! < 0.97) shaded++;
            }
        }

        // 4. Close craggy boulder wall while zooming out: no dark self-wall gashes or chart-level pops.
        const cEye: Vec3 = [-571136.0430919941, 6076231.729107249, -1834910.53802243];
        const cHeading: Vec3 = [-0.9846616625374972, -0.12826946497264924, -0.11827237498470283];
        lookFrom(cEye, cHeading, -0.1859);
        renderer.deep = 0.35;
        await settle();
        await afresh();
        await frames(10);
        const fc = await Followed.here(t);
        const cFirst = await fc.ask();
        const burC = await fc.buried();
        let wallGashes = 0;
        for (let i = 0; i < burC.length; i += 4) {
            if (burC[i]! >= 0 && Math.abs(burC[i + 2]!) < 0.25 && burC[i + 3]! < 0.22) wallGashes++;
        }
        const { prepare } = t.ground;
        t.ground.prepare = undefined;
        let cLast = cFirst, wallStep = 0;
        const cAhead = camera.view().ahead;
        for (let i = 0; i < 24; i++) {
            camera.eye = camera.eye.map((v, k) => v - cAhead[k]! * 0.15) as Vec3;
            renderer.deep = 0.35 + (1.1 * (i + 1)) / 24;
            await frames(1);
            const now = await fc.ask();
            const step: number[] = [];
            for (let k = 0; k < now.length; k += 4) {
                if (cLast[k]! >= 0 && now[k]! >= 0 && Math.abs(burC[k + 2]!) < 0.35) step.push(Math.abs(now[k + 2]! - cLast[k + 2]!));
            }
            step.sort((x, y) => x - y);
            wallStep = Math.max(wallStep, at(step, 0.99));
            cLast = now;
        }
        t.ground.prepare = prepare;
        const wallWhole: number[] = [];
        for (let k = 0; k < cFirst.length; k += 4) {
            if (cFirst[k]! >= 0 && cLast[k]! >= 0 && Math.abs(burC[k + 2]!) < 0.35) wallWhole.push(Math.abs(cLast[k + 2]! - cFirst[k + 2]!));
        }
        wallWhole.sort((x, y) => x - y);
        const wallSwing = at(wallWhole, 0.99);
        fc.destroy();

        // 5. Boulder lower lip and flank while zooming out across top-chart levels: no stepped dark-lip growth.
        const dEye: Vec3 = [-618375.6327062151, 6081688.651118076, -1800339.3478666334];
        const dHeading: Vec3 = [0.9951542391201127, 0.09756076914912651, -0.012244863588468083];
        lookFrom(dEye, dHeading, -0.1901);
        renderer.deep = 4.4;
        await settle();
        await afresh();
        await frames(10);
        const fd = await Followed.here(t);
        const dFirst = await fd.ask();
        const burD = await fd.buried();
        t.ground.prepare = undefined;
        let dLast = dFirst, lipStep = 0;
        const dAhead = camera.view().ahead;
        for (let i = 0; i < 30; i++) {
            camera.eye = camera.eye.map((v, k) => v - dAhead[k]! * (25 / 30)) as Vec3;
            renderer.deep = 4.4 + (6.2 * (i + 1)) / 30;
            await frames(1);
            const now = await fd.ask();
            const step: number[] = [];
            for (let k = 0; k < now.length; k += 4) {
                if (dLast[k]! >= 0 && now[k]! >= 0 && burD[k + 2]! < 0.55) step.push(Math.abs(now[k + 2]! - dLast[k + 2]!));
            }
            step.sort((x, y) => x - y);
            lipStep = Math.max(lipStep, at(step, 0.99));
            dLast = now;
        }
        t.ground.prepare = prepare;
        const lipWhole: number[] = [];
        for (let k = 0; k < dFirst.length; k += 4) {
            if (dFirst[k]! >= 0 && dLast[k]! >= 0 && burD[k + 2]! < 0.55) lipWhole.push(Math.abs(dLast[k + 2]! - dFirst[k + 2]!));
        }
        lipWhole.sort((x, y) => x - y);
        const lipSwing = at(lipWhole, 0.99);
        fd.destroy();

        const report = `wall spikes ${wallSpikes}, gashes ${wallGashes}, wall zoom swing 99 % ${percent(wallSwing)} (step ${percent(wallStep)}), crease bias ${percent(meanCrease)}; rock belly off rays by ${percent(meanBelly)}, collar red ${rRing.toFixed(4)} vs open snow ${rOpen.toFixed(4)}, boulder lip zoom swing 99 % ${percent(lipSwing)} (step ${percent(lipStep)}); shadows cycle in flight at ${percent(cycling / followed, 2)} of ${followed} points, ${percent(shaded / sunny)} of ${sunny} points open to the sun shaded`;
        must(wallSpikes === 0 && wallGashes === 0 && wallWhole.length > 500 && wallSwing < 0.04 && wallStep < 0.015
            && creaseN > 5 && Math.abs(meanCrease) < 0.08 && bellyN > 5 && meanBelly < 0.10
            && ringN > 5 && openN > 100 && rRing <= rOpen * 0.95 && lipWhole.length > 500 && lipSwing < 0.12 && lipStep < 0.02
            && followed > 30000 && cycling < 0.0095 * followed && sunny > 16000 && shaded < 0.115 * sunny, report);
        return report;
    });

    const cases = [['walking', 1.7, 1.5, 16.5, 0.5], ['walking into the sun', 1.7, 1.5, 16.5, 3.5], ['flying low', 40, 40, 17, 0.5], ['flying high', 1500, 400, 17.5, 0.5]] as const;
    for (const [name, above, speed, hours, side] of cases) {
        await check(`Shadows stay put while the eye moves, ${name}`, async () => {
            renderer.resize(2560, 1440);
            camera.heading = [0, 0, 1];
            await stand(PLACE, above, side, -0.25);
            look.sun = new Day(PLACE, hours).sun;
            await settle();
            await frames(40);
            const f = await Followed.here(t);
            const steps: { sun: number[]; sky: number[] }[] = [];
            const first = await f.ask();
            let last = first;
            const path = new Float32Array(first.length);      // all the changes of a point, added up
            // The ground is held as it is. While it changes, stones slide in and new ones throw new shadows: that is the pop
            // meter's business. Here only what the light does itself is judged.
            const { prepare } = t.ground;
            t.ground.prepare = undefined;
            for (let i = 0; i < 120; i++) {
                camera.eye = camera.eye.map((v, k) => v + camera.heading[k]! * speed / 60) as Vec3;
                await frames(1);
                const now = await f.ask();
                steps.push({ sun: apart(last, now, 0), sky: apart(last, now, 2) });
                for (let k = 0; k < now.length; k += 4) for (const c of [0, 2]) path[k + c]! += Math.abs(now[k + c]! - last[k + c]!);
                last = now;
            }
            t.ground.prepare = prepare;
            f.destroy();
            const worst = (k: 'sun' | 'sky', share: number): number => Math.max(...steps.map((s) => at(s[k], share)));
            const whole = apart(first, last, 0), sky = apart(first, last, 2);
            // What is left when the way there is taken off: trembling. It is what the eye sees as crawling.
            const tremble = (c: 0 | 2): number[] => {
                const d: number[] = [];
                for (let k = 0; k < path.length; k += 4) if (first[k]! >= 0) d.push(path[k + c]! - Math.abs(last[k + c]! - first[k + c]!));
                return d.sort((x, y) => x - y);
            };
            const back = tremble(0), backSky = tremble(2);
            const report = `back and forth in 2 seconds: the mean point ${percent(back.reduce((x, y) => x + y, 0) / back.length, 2)}, 99 % under ${percent(at(back, 0.99))}, sky ${percent(backSky.reduce((x, y) => x + y, 0) / backSky.length, 2)} and ${percent(at(backSky, 0.99))}; in one frame the sun on 99 % of points changes by at most ${percent(worst('sun', 0.99))}, on 99.9 % by ${percent(worst('sun', 0.999))}, the sky by ${percent(worst('sky', 0.999))}; `
                + `after 2 seconds the mean point has changed by ${percent(whole.reduce((x, y) => x + y, 0) / whole.length, 2)} and ${percent(sky.reduce((x, y) => x + y, 0) / sky.length, 2)}`;
            // What is left is mostly the sky's change of detail: a stone that goes from one chart into the next, coarser one.
            const mean = (d: number[]): number => d.reduce((x, y) => x + y, 0) / d.length;
            must(whole.length > 10000 && mean(back) < 0.01 && at(back, 0.99) < 0.12 && mean(backSky) < 0.015 && at(backSky, 0.99) < 0.12, report);
            return report;
        });
    }

    // A shadow that comes and goes again while the eye moves on: the sun on a point goes one way by `FLASH` or more and
    // comes back within a quarter of a second. Charts are drawn anew while the eye moves, and each comes in over a few
    // frames, so what one changes may come in, never come and go. The ground is held, so only the light is judged (with
    // the ground live the points remembered at the start lie on coarser ground than the one being made). Weighed as the
    // eye sees it: the sun is multiplied by how far the ground faces it, and only points that face it by `SEEN` count.
    // Before, a chart drawn anew spoke for places at its rim, where it holds only the bricks that fit in it whole: 33 such
    // points flashed flying fast; see `sure_of` in sun.wgsl.
    {
        const FLASH = 0.3, WINDOW = 15, FRAMES = 240, SEEN = 0.25, MOST = 8;
        const flashCases = [['walking', 1.7, 4, 16.5, 0.5], ['flying low', 6, 12, 17, 0.5], ['flying fast', 25, 60, 17, 0.5],
            ['into the sun', 6, 12, 17, 3.5], ['flying high', 300, 150, 17, 0.5]] as const;
        await check('Shadows do not flash while the eye moves', async () => {
            renderer.resize(2560, 1440);
            const said: string[] = [];
            let worst = 0;
            for (const [name, above, speed, hours, side] of flashCases) {
                camera.heading = [0, 0, 1];
                await stand(PLACE, above, side, -0.25);
                look.sun = new Day(PLACE, hours).sun;
                await settle();
                await frames(40);
                const f = await Followed.here(t);
                const nl = await f.facing(look.sun);
                const { prepare } = t.ground;
                t.ground.prepare = undefined;
                const series: Float32Array[] = [];
                for (let i = 0; i < FRAMES; i++) {
                    camera.eye = camera.eye.map((v, k) => v + camera.heading[k]! * speed / 60) as Vec3;
                    await frames(1);
                    const a = await f.ask();
                    const s = new Float32Array(a.length / 4);
                    for (let k = 0; k < s.length; k++) s[k] = a[k * 4]!;
                    series.push(s);
                }
                t.ground.prepare = prepare;
                f.destroy();
                let followed = 0, lit = 0, dark = 0;
                for (let k = 0; k < nl.length; k++) {
                    if (nl[k]! < SEEN || series.some((s) => s[k]! < 0)) continue;
                    followed++;
                    for (let i = 1; i < FRAMES - 1; i++) {
                        let loB = 1, loA = 1, hiB = 0, hiA = 0;
                        for (let j = Math.max(0, i - WINDOW); j <= i; j++) { loB = Math.min(loB, series[j]![k]!); hiB = Math.max(hiB, series[j]![k]!); }
                        for (let j = i; j <= Math.min(FRAMES - 1, i + WINDOW); j++) { loA = Math.min(loA, series[j]![k]!); hiA = Math.max(hiA, series[j]![k]!); }
                        const v = series[i]![k]!;
                        if (v - Math.max(loB, loA) >= FLASH) { lit++; break; }
                        if (Math.min(hiB, hiA) - v >= FLASH) { dark++; break; }
                    }
                }
                worst = Math.max(worst, lit + dark);
                said.push(`${name}: ${lit + dark} of ${followed} points (${lit} lit, ${dark} dark)`);
                must(followed > 10000, `${name}: only ${followed} points face the sun, the check proves nothing`);
            }
            const report = `shadows that come and go within a quarter of a second, ${said.join('; ')}`;
            must(worst <= MOST, report);
            return report;
        });
    }

    // The ground is live here, as in the page: turning shows ground that was not made finely yet, and its stones come
    // with their shadows, which in the evening are long. They must grow in with the stones, not come all at once a few
    // seconds later. That new ground changes the light in all is the pop meter's business; here the steps are judged.
    await check('Shadows hold while the eye turns', async () => {
        renderer.resize(2560, 1440);          // the real size: in a small picture everything fits in the store
        camera.heading = [0, 0, 1];
        await stand(PLACE, 1.7, 0.5, -0.25);
        look.sun = new Day(PLACE, 17.5).sun;
        await settle();
        // Settled with the eye still, the store fills on for seconds once it moves: until it stops, the ground changes
        // whichever way the eye looks.
        for (let i = 0, full = -1; i < 40; i++) {
            await frames(30);
            if (t.ground.stats.waiting === 0 && t.ground.stats.full - full < 0.005) break;
            full = t.ground.stats.full;
        }
        const f = await Followed.here(t);
        const first = await f.ask();
        let last = first, worst = 0, worstAt = 0;
        const path = new Float32Array(first.length);
        // A look over the shoulder: half round in half a second, a moment there, back, and a second to settle.
        const turns = [...Array<number>(30).fill(Math.PI / 30), ...Array<number>(10).fill(0), ...Array<number>(30).fill(-Math.PI / 30), ...Array<number>(60).fill(0)];
        for (const [i, angle] of turns.entries()) {
            camera.turn(angle);
            await frames(1);
            const now = await f.ask();
            const step = at(apart(last, now, 0), 0.999);
            if (step > worst) { worst = step; worstAt = i; }
            for (let k = 0; k < now.length; k += 4) path[k]! += Math.abs(now[k]! - last[k]!);
            last = now;
        }
        f.destroy();
        const whole = apart(first, last, 0);
        const moved: number[] = [];
        for (let k = 0; k < path.length; k += 4) if (first[k]! >= 0) moved.push(path[k]!);
        moved.sort((x, y) => x - y);
        const mean = (d: number[]): number => d.reduce((x, y) => x + y, 0) / d.length;
        const report = `in one frame the sun on 99.9 % of points changes by at most ${percent(worst)} (frame ${worstAt}); all its changes added up: the mean point ${percent(mean(moved), 2)}, 99 % under ${percent(at(moved, 0.99))}; back where it was, the mean point is off by ${percent(mean(whole), 2)}, 99 % under ${percent(at(whole, 0.99))}`;
        // Before the charts were drawn anew while new ground came, 4.1 %.
        must(whole.length > 10000 && worst < 0.035, report);
        return report;
    });

    await check('Shadows keep up with the sun', async () => {
        renderer.resize(2560, 1440);
        const said: string[] = [];
        // Name, metres up, hours a second, from what time, for how many frames. A quick sweep of the mouse is six hours in a second.
        for (const [name, above, perSecond, start, count] of [['a day of 24 minutes', 1.7, 1 / 60, 16, 90], ['a day of 24 minutes, from 700 m', 700, 1 / 60, 16, 90], ['an hour dragged by in a second', 1.7, 1, 16, 90], ['six hours dragged by in a second', 1.7, 6, 9.5, 60]] as const) {
            camera.heading = [0, 0, 1];
            await stand(PLACE, above, 0.5, -0.25);
            const day = new Day(PLACE, start);
            look.sun = day.sun;
            await settle();
            await afresh();
            const f = await Followed.here(t);
            await frames(count, () => { day.set(day.hours + perSecond / 60); look.sun = day.sun; });
            const now = await f.ask();
            await afresh();
            const truth = await f.ask();
            // The truth drawn twice, nothing moved: charts that left bricks out (a batch list too short for the store)
            // disagreed with themselves on 0.6 to 2.4 % of points, which is what made this check pass or fail at random.
            await afresh();
            const again = await f.ask();
            f.destroy();
            const off = apart(now, truth, 0), twice = apart(truth, again, 0);
            const wrong = off.filter((v) => v > 0.25).length / off.length, mean = off.reduce((x, y) => x + y, 0) / off.length;
            const unsure = twice.filter((v) => v > 0.25).length / twice.length;
            said.push(`${name}: ${percent(wrong, 2)} of points are off by more than a quarter, the mean by ${percent(mean, 2)}, the truth with itself ${percent(unsure, 2)}`);
            must(wrong < 0.02 && mean < 0.025 && unsure < 0.001, said.join('; '));
        }
        return said.join('; ');
    });
    Object.assign(look, before);
    renderer.resize(800, 450);
}
