/**
 * WHY: smoothing over time, and the upscaler, of step 7 (upscale.wgsl, sharpen.wgsl). Each frame is drawn shifted by
 * under a pixel, a different shift every frame, and its samples are gathered into a history kept at the size shown.
 * At the size drawn that is anti-aliasing; drawn smaller than shown, it is an upscaler as well.
 *
 * The shifts are FidelityFX Super Resolution 2's: a Halton (2, 3) sequence of 8 times the square of the ratio, so
 * that the samples visit every shown pixel. The view of the last frame is kept here in full precision; the shader
 * gets the eye's step since then, so a world as large as the Earth reprojects as well as a pebble does.
 *
 * Derived from @pmndrs/upscaler and AMD FidelityFX Super Resolution (MIT): LICENSE-pmndrs-upscaler.txt.
 */
import type { Vec3, View } from '../camera.ts';
import type { Gpu } from './device.ts';
import { Records, structLayout } from './layout.ts';
import { bind, computeProgram, drawProgram, shaderText } from './programs.ts';

export const UPSCALE_RESET = 1;
export const UPSCALE_SHOW_AGE = 2;

/** Shifts before the sequence repeats: 8 times the square of how much larger the picture is shown than drawn. */
export function shiftPhases(shownWidth: number, drawnWidth: number): number {
    const ratio = shownWidth / Math.max(1, drawnWidth);
    return Math.max(8, Math.round(8 * ratio * ratio));
}

function halton(index: number, base: number): number {
    let f = 1, r = 0, i = index;
    while (i > 0) {
        f /= base;
        r += f * (i % base);
        i = Math.floor(i / base);
    }
    return r;
}

/** Frame `n`'s shift, in pixels of the picture drawn, each within half a pixel. The sequence's first member is its
 * corner, so it starts at the second. */
export function shiftOf(n: number, phases: number): [number, number] {
    const i = (((n % phases) + phases) % phases) + 1;
    return [halton(i, 2) - 0.5, halton(i, 3) - 0.5];
}

interface Was { eye: Vec3; right: Vec3; up: Vec3; ahead: Vec3; focal: number; width: number; height: number; exposure: number }

export class Upscaler {
    /** 0 to 1: how far the shown picture is sharpened. 0 is off. */
    sharpness = 0.5;
    /** Frames the history holds at most. */
    most = 16;
    /** 0 to 1: how far a pixel with little history is softened instead of sharpened. */
    young = 1;
    /** Red where the history is young, green where it is full. */
    showAge = false;
    /** The last result, at the size shown: squeezed light, and its age. For the checks. */
    get result(): GPUTexture | null { return this.histories[this.flip ^ 1] ?? null; }

    private readonly gpu: Gpu;
    private readonly format: GPUTextureFormat;
    private readonly record = new Records(structLayout(shaderText('upscale-record'), 'Upscale'));
    private readonly uniform: GPUBuffer;
    private readonly sampler: GPUSampler;
    private program: GPUComputePipeline | null = null;
    private shower: GPURenderPipeline | null = null;
    private histories: GPUTexture[] = [];
    private fars: GPUBuffer[] = [];
    private groups: (GPUBindGroup | null)[] = [null, null];
    private shows: (GPUBindGroup | null)[] = [null, null];
    private picture: GPUTexture | null = null;
    private frameUniform: GPUBuffer | null = null;
    private flip = 0;
    private frames = 0;
    private was: Was | null = null;
    private drawn: [number, number] = [0, 0];
    private shown: [number, number] = [0, 0];

    constructor(gpu: Gpu, format: GPUTextureFormat) {
        this.gpu = gpu;
        this.format = format;
        this.uniform = gpu.device.createBuffer({ label: 'upscale', size: this.record.layout.size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.sampler = gpu.device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    }

    async load(): Promise<void> {
        if (this.program) return;
        [this.program, this.shower] = await Promise.all([
            computeProgram(this.gpu, 'upscale'),
            drawProgram(this.gpu, 'sharpen', [], (module) => ({ fragment: { module, entryPoint: 'show', targets: [{ format: this.format }] } })),
        ]);
    }

    /** The sizes drawn and shown. A change lets the history go. */
    size(drawnWidth: number, drawnHeight: number, shownWidth: number, shownHeight: number): void {
        if (this.drawn[0] === drawnWidth && this.drawn[1] === drawnHeight && this.shown[0] === shownWidth && this.shown[1] === shownHeight) return;
        this.drawn = [drawnWidth, drawnHeight];
        if (this.shown[0] !== shownWidth || this.shown[1] !== shownHeight) {
            this.shown = [shownWidth, shownHeight];
            for (const old of [...this.histories, ...this.fars]) old.destroy();
            const { device } = this.gpu;
            const { STORAGE_BINDING, TEXTURE_BINDING, COPY_SRC } = GPUTextureUsage;
            this.histories = [0, 1].map((i) => device.createTexture({
                label: `history ${i}`, size: [shownWidth, shownHeight], format: 'rgba16float', usage: STORAGE_BINDING | TEXTURE_BINDING | COPY_SRC,
            }));
            this.fars = [0, 1].map((i) => device.createBuffer({ label: `history depth ${i}`, size: shownWidth * shownHeight * 4, usage: GPUBufferUsage.STORAGE }));
            this.shows = [null, null];
        }
        this.groups = [null, null];
        this.forget();
    }

    /** The next frame starts a new history: a new world, or a jump. */
    forget(): void { this.was = null; }

    /** Where to shift the frame about to be drawn, in its pixels. */
    shift(): [number, number] { return shiftOf(this.frames, shiftPhases(this.shown[0], this.drawn[0])); }

    /** Gathers the frame just drawn (`picture`, at the size drawn) into the history. */
    gather(encoder: GPUCommandEncoder, pass: GPUComputePassDescriptor, frame: GPUBuffer, picture: GPUTexture, view: View, focal: number, exposure: number): void {
        if (!this.program || this.histories.length === 0) return;
        if (picture !== this.picture || frame !== this.frameUniform) {
            this.picture = picture;
            this.frameUniform = frame;
            this.groups = [null, null];
        }
        const [width, height] = this.drawn;
        const r = this.record;
        const was = this.was;
        r.set('was_right', was?.right ?? view.right);
        r.set('was_up', was?.up ?? view.up);
        r.set('was_ahead', was?.ahead ?? view.ahead);
        r.set('was_focal', was?.focal ?? focal);
        r.set('was_width', was?.width ?? width);
        r.set('was_height', was?.height ?? height);
        r.set('moved', was ? view.eye.map((v, k) => v - was.eye[k]!) : [0, 0, 0]);
        r.set('shown_width', this.shown[0]);
        r.set('shown_height', this.shown[1]);
        r.set('most', this.most);
        r.set('sharpness', this.sharpness);
        r.set('young', this.young);
        r.set('exposure_was', was?.exposure ?? exposure);
        r.set('flags', (was ? 0 : UPSCALE_RESET) | (this.showAge ? UPSCALE_SHOW_AGE : 0));
        this.gpu.device.queue.writeBuffer(this.uniform, 0, r.bytes);

        const i = this.flip;
        this.groups[i] ??= bind(this.gpu, this.program, frame, this.uniform, picture.createView(), this.histories[i ^ 1]!.createView(), this.sampler,
            this.fars[i ^ 1]!, this.histories[i]!.createView(), this.fars[i]!);
        const compute = encoder.beginComputePass(pass);
        compute.setPipeline(this.program);
        compute.setBindGroup(0, this.groups[i]!);
        compute.dispatchWorkgroups(Math.ceil(this.shown[0] / 8), Math.ceil(this.shown[1] / 8));
        compute.end();
        this.flip ^= 1;
        this.frames++;
        this.was = { eye: [...view.eye], right: [...view.right], up: [...view.up], ahead: [...view.ahead], focal, width, height, exposure };
    }

    /** Puts the last result on `target`, at the size shown. */
    show(encoder: GPUCommandEncoder, pass: Omit<GPURenderPassDescriptor, 'colorAttachments'>, frame: GPUBuffer, target: GPUTextureView): void {
        if (!this.shower || this.histories.length === 0) return;
        const i = this.flip ^ 1;
        this.shows[i] ??= bind(this.gpu, this.shower, frame, this.uniform, this.histories[i]!.createView());
        const render = encoder.beginRenderPass({ ...pass, colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store' }] });
        render.setPipeline(this.shower);
        render.setBindGroup(0, this.shows[i]!);
        render.draw(3);
        render.end();
    }

    destroy(): void {
        for (const old of [...this.histories, ...this.fars, this.uniform]) old.destroy();
    }
}
