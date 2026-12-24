/**
 * WHY: what the charts of the sun must not do to shadows. Each of these was seen in the running engine first: shadows jumped while the
 * eye flew from inside one out to orbit, swayed to and fro while the day went by, and had spots of light in them where a chart had
 * missed a single texel.
 */
import type { Vec3 } from '../camera.ts';
import { bind, computeProgram } from '../gpu/programs.ts';
import { Day } from '../world/day.ts';
import { Followed, PLACE, percent } from './light.ts';
import type { Tools } from './light.ts';

const CLIFF: Vec3 = [1245647.9, 3807066, -4958518.7];

export async function chartChecks(t: Tools): Promise<void> {
    const { gpu, renderer, ground, camera, check, must, read, settle, stand, idle } = t;
    const { look } = renderer;
    const before = { plain: look.plain, sun: look.sun, deep: renderer.deep };
    look.plain = false;
    const frames = async (n: number): Promise<void> => { for (let i = 0; i < n; i++) { renderer.frame(camera.view(), null); await idle(); } };
    /** Every chart anew, and none still coming in. */
    const afresh = async (): Promise<void> => { renderer.charts.hurry = 99; await frames(8); renderer.charts.hurry = 0; await frames(12); };

    // The eye flies out as with S and Shift held: 8 % of its height further in each frame, so that every chart is drawn anew every few
    // frames and the smallest retires every eighth. In each frame places are taken from the picture and asked for their sun, and asked
    // again a frame later. The places stand still, so all that changes is what the charts make of them.
    // While a chart hung on its neighbours for what it said, 1,100 of a million jumped by more than a quarter in the first of these
    // flights, and 109 in the second.
    await check('Shadows do not jump while the eye flies out to orbit', async () => {
        renderer.resize(1600, 900);
        const said: string[] = [];
        // From where, metres up, towards where and how far down the eye looks, and the sun.
        const flights: [string, Vec3, number, Vec3, number, Vec3][] = [
            ['from hills in the evening', PLACE, 1.7, [0.4, 0, 0.9], -0.6, new Day(PLACE, 17.6).sun],
            ['from the shade of a cliff', CLIFF, 143, [-0.98, 0.099, -0.17], -0.6, [-0.5113, 0.1736, -0.8417]],
            ['from a slope in the shade', [-618381.9, 6081704.2, -1800264], 6.9, [0.993, 0.112, 0.036], -0.3, [0.9843, 0.1736, -0.032]],
        ];
        for (const [name, place, above, heading, pitch, sun] of flights) {
            await stand(place, above, 0, 0);
            const from: Vec3 = [...camera.eye];
            const far = Math.hypot(...from);
            const level = far - above;
            camera.look(from, from.map((v, k) => v + heading[k]! * Math.cos(pitch) + v / far * Math.sin(pitch)) as Vec3);
            look.sun = sun;
            await settle();
            await afresh();
            const f = await Followed.here(t);
            let ease = 0, asked = 0, quarter = 0, half = 0, count = 0;
            for (let high = above; high < 1e7; count++) {
                const facing = await f.facing(sun);
                const was = await f.ask();
                ease += (1 - ease) * 0.09;
                const { ahead } = camera.view();
                camera.eye = camera.eye.map((v, k) => v - ahead[k]! * (600 + 5 * high) * ease / 60) as Vec3;
                high = Math.hypot(...camera.eye) - level;
                renderer.deep = high;
                await frames(1);
                const now = await f.ask();
                for (let k = 0; k < facing.length; k++) {
                    if (was[k * 4]! < 0 || facing[k]! <= 0) continue;
                    asked++;
                    // Weighed by how much of the sun such ground takes in.
                    const by = Math.abs(now[k * 4]! - was[k * 4]!) * Math.min(1, 2 * facing[k]!);
                    if (by > 0.25) quarter++;
                    if (by > 0.5) half++;
                }
                f.remember();
            }
            f.destroy();
            said.push(`${name}: ${count} frames, of a million places ${(1e6 * quarter / asked).toFixed(0)} jumped by more than a quarter of the sun, ${(1e6 * half / asked).toFixed(0)} by more than half`);
            must(asked > 1e6, `${name}: only ${asked} places were asked`);
            must(quarter < 150e-6 * asked && half < 20e-6 * asked, said.join('; '));
        }
        return said.join('; ');
    });

    // Each time a chart is drawn anew, the edges of shadows are cut into other texels. Drawn anew every few frames while the day went by,
    // shadows swayed to and fro several times as far as they went: by 9 % of the sun on the mean place in two seconds.
    await check('Shadows do not sway while the day goes by', async () => {
        renderer.resize(2560, 1440);
        const said: string[] = [];
        for (const [name, hours] of [['in the afternoon', 16], ['in the evening', 17.5]] as const) {
            camera.heading = [0, 0, 1];
            await stand(PLACE, 1.7, 0.5, -0.25);
            const day = new Day(PLACE, hours);
            look.sun = day.sun;
            await settle();
            await afresh();
            const f = await Followed.here(t);
            const { prepare } = ground;
            ground.prepare = undefined;         // new stones throw new shadows, and here only the light is judged
            const first = await f.ask();
            const path = new Float32Array(first.length / 4);
            let last = first;
            for (let i = 0; i < 120; i++) {
                day.set(day.hours + 1 / 3600);  // a day of 24 minutes
                look.sun = day.sun;
                await frames(1);
                const now = await f.ask();
                for (let k = 0; k < path.length; k++) path[k]! += Math.abs(now[k * 4]! - last[k * 4]!);
                last = now;
            }
            ground.prepare = prepare;
            f.destroy();
            let back = 0, net = 0, count = 0;
            for (let k = 0; k < path.length; k++) {
                if (first[k * 4]! < 0) continue;
                const went = Math.abs(last[k * 4]! - first[k * 4]!);
                back += path[k]! - went;
                net += went;
                count++;
            }
            said.push(`${name}: in 2 seconds the light on the mean of ${count} places went to and fro by ${percent(back / count)} of the sun, to end up ${percent(net / count)} from where it was`);
            must(count > 30000 && back / count < 0.045, said.join('; '));
        }
        return said.join('; ');
    });

    // Splats the sun sees from the side leave single empty texels between each other, on the charts of over a kilometre up to 600 on one.
    await check('The charts of the sun have no pinholes', async () => {
        renderer.resize(1600, 900);
        await stand(CLIFF, 143, 0, -0.6);
        look.sun = [-0.5113, 0.1736, -0.8417];
        await settle();
        await afresh();
        const program = await computeProgram(gpu, 'check-shade', { entry: 'pinholes' });
        const counts = gpu.device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const encoder = gpu.device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(program);
        pass.setBindGroup(0, bind(gpu, program, ...Array<null>(4).fill(null), renderer.charts.looks[1]!, ...Array<null>(8).fill(null), counts));
        pass.dispatchWorkgroups(256, 256, 36);
        pass.end();
        gpu.device.queue.submit([encoder.finish()]);
        const a = [...new Uint32Array(await read(counts))];
        counts.destroy();
        const holes = a.slice(0, 64), full = a.slice(64, 128).filter((v) => v > 1e5).length;
        const report = `${holes.reduce((x, y) => x + y, 0)} on ${full} pictures, at most ${Math.max(...holes)} on one`;
        must(full >= 12, `${report}: too few hold anything`);
        must(Math.max(...holes) === 0, report);
        return report;
    });
    look.plain = before.plain;
    look.sun = before.sun;
    renderer.deep = before.deep;
    renderer.resize(800, 450);
}
