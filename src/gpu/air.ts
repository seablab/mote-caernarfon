/**
 * WHY: the sky and the haze. Three small tables are worked out once; the haze between the eye and the ground is
 * worked out in every frame, for 160 x 90 rays, and so is the open sky, for a table of directions. See src/shaders/air.wgsl.
 */
import type { Gpu } from './device.ts';
import { bind, computeProgram } from './programs.ts';

const SEA = 6371, AIR = 100;        // kilometres, as in air.wgsl
const PEAK = 15;                    // no mountain is higher
const HAZE = [160, 90, 32] as const;
const SKY = [128, 256] as const;    // as in sky.wgsl

interface Programs { through: GPUComputePipeline; again: GPUComputePipeline; whole: GPUComputePipeline; haze: GPUComputePipeline; sky: GPUComputePipeline }

/** How far the air matters, in kilometres from an eye this high: to the last mountain behind the horizon. */
export function hazeRange(high: number): [number, number] {
    const h = Math.max(0.001, high);
    return [Math.max(0, h - AIR), Math.sqrt(h * (2 * SEA + h)) + Math.sqrt(PEAK * (2 * SEA + PEAK))];
}

/**
 * Eyes get used to the dark, though not wholly: evening stays darker than noon. `sine`: of the sun's height above the
 * horizon. Worked out, not measured, so the picture never drifts by itself.
 */
export function exposureFor(sine: number, high: number): number {
    const day = (s: number): number => {
        const up = Math.max(0, s);
        const twilight = Math.min(1, Math.max(0, (s + 0.2) / 0.42));
        return 3 * up * Math.exp(-0.1 / (up + 0.04)) + 0.42 * twilight ** 3 + 0.004;
    };
    const near = (day(0.7) / day(sine)) ** 0.72;
    // From far out one sees day and night at once.
    const far = Math.min(1, Math.max(0, (high - 60) / 1500));
    return Math.exp(Math.log(Math.max(0.85, Math.min(30, near))) * (1 - far));
}

export class Air {
    /** What shade.wgsl binds, in its order. */
    readonly looks: GPUTextureView[];
    /** The open sky from here, which it binds last. */
    readonly sky: GPUTextureView;
    private readonly gpu: Gpu;
    private readonly smooth: GPUSampler;
    private readonly textures: GPUTexture[];
    private programs: Programs | null = null;
    private groups: { through: GPUBindGroup; again: GPUBindGroup; whole: GPUBindGroup; haze: GPUBindGroup; sky: GPUBindGroup } | null = null;
    private dust = NaN;

    constructor(gpu: Gpu) {
        this.gpu = gpu;
        const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
        const table = (label: string, size: number[], dimension: GPUTextureDimension = '2d'): GPUTexture => gpu.device.createTexture({ label, size, dimension, format: 'rgba16float', usage });
        const through = table('sunlight through air', [256, 64]), many = table('light scattered often', [32, 32]), whole = table('whole sky', [128, 16, 3]);
        const added = table('haze', [...HAZE], '3d'), left = table('left by haze', [...HAZE], '3d');
        this.textures = [through, many, whole, added, left];
        this.looks = this.textures.map((t) => t.createView(t === whole ? { dimension: '2d-array' } : {}));
        this.sky = table('sky from here', [...SKY, 3]).createView({ dimension: '2d-array' });
        this.smooth = gpu.device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    }

    async load(frame: GPUBuffer): Promise<void> {
        const { gpu, smooth } = this;
        const [through, again, whole, haze, sky] = await Promise.all([
            computeProgram(gpu, 'air-tables', { entry: 'pass_through' }), computeProgram(gpu, 'air-tables', { entry: 'scatter_again' }),
            computeProgram(gpu, 'air-tables', { entry: 'whole_sky' }), computeProgram(gpu, 'haze'),
            computeProgram(gpu, 'haze', { entry: 'sky_from_here' }),
        ]);
        const [t, m, w, a, l] = this.looks as [GPUTextureView, GPUTextureView, GPUTextureView, GPUTextureView, GPUTextureView];
        this.programs = { through, again, whole, haze, sky };
        this.groups = {
            through: bind(gpu, through, frame, null, null, null, t),
            again: bind(gpu, again, frame, t, null, smooth, m),
            whole: bind(gpu, whole, frame, t, m, smooth, null, w),
            haze: bind(gpu, haze, frame, t, m, smooth, a, l),
            sky: bind(gpu, sky, frame, t, m, smooth, null, null, this.sky),
        };
    }

    /** `dust`: how much there is in the air. The tables are made again when it changes. */
    draw(encoder: GPUCommandEncoder, dust: number, named: (label: string) => GPUComputePassDescriptor): void {
        const { programs: p, groups: g } = this;
        if (!p || !g) return;
        const pass = encoder.beginComputePass(named('air'));
        const run = (program: GPUComputePipeline, group: GPUBindGroup, x: number, y: number): void => {
            pass.setPipeline(program);
            pass.setBindGroup(0, group);
            pass.dispatchWorkgroups(x, y);
        };
        if (dust !== this.dust) {
            run(p.through, g.through, 32, 8);
            run(p.again, g.again, 4, 4);
            run(p.whole, g.whole, 16, 2);
            this.dust = dust;
        }
        run(p.haze, g.haze, Math.ceil(HAZE[0] / 8), Math.ceil(HAZE[1] / 8));
        run(p.sky, g.sky, SKY[0] / 8, SKY[1] / 8);
        pass.end();
    }
}
