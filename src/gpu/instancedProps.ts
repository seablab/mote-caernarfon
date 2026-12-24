/**
 * WHY: true GPU-instanced PBR renderer for real glTF 2.0 models (ships, ferns, shrubs, boulders,
 * barrels, crates, Victorian street lamps, stone fire pits), multi-card alpha-cutout Welsh oak trees,
 * and tens of thousands of wind-swaying 3D grass/bracken/gorse/reed tufts — ZERO CPU vertex transforms
 * per frame (16-byte batch anchor offset uploaded per frame!), shared depth buffer with PropRenderer,
 * and planetary sun shadow chart injection.
 */
import type { Vec3, View } from '../camera.ts';
import type { Gpu } from './device.ts';
import {
    INSTANCED_VERTEX_BYTES,
    type GpuMeshPrimitive,
    type LoadedGltfModel,
} from './gltfLoader.ts';
import { bind, shaderModule } from './programs.ts';
import { planetTangentBasis } from './props.ts';

/** 16 floats (64 bytes) per GPU instance: pos+scale(4), right+phase(4), up+yscale(4), fwd+tint(4). */
export const INSTANCE_FLOATS = 16;
export const INSTANCE_BYTES = INSTANCE_FLOATS * 4;

export interface InstancedPlacement {
    readonly position: Vec3;
    readonly yaw: number;
    readonly scale: number;
    readonly yScale?: number;
    readonly tint?: number;
    readonly phase?: number;
}

interface CompiledBatch {
    readonly id: string;
    readonly anchor: Vec3;
    readonly primitives: readonly GpuMeshPrimitive[];
    readonly instanceBuf: GPUBuffer;
    readonly instanceCount: number;
    readonly castsShadow: boolean;
    readonly matUniforms: GPUBuffer[];
    readonly matGroups: GPUBindGroup[];
    readonly shadowUniform: GPUBuffer;
    shadowGroup: GPUBindGroup | null;
    shadowGroupKey: GPUBuffer | null;
}

export class InstancedPropRenderer {
    private readonly gpu: Gpu;
    private pipeline: GPURenderPipeline | null = null;
    private shadowPipeline: GPURenderPipeline | null = null;
    private frameGroup: GPUBindGroup | null = null;
    private pbrSampler: GPUSampler | null = null;
    private batches: CompiledBatch[] = [];
    private shadowsDirty = false;
    private lastEye: Vec3 = [0, 0, 0];

    constructor(gpu: Gpu) {
        this.gpu = gpu;
    }

    async load(): Promise<void> {
        if (this.pipeline) return;
        const { device } = this.gpu;
        const [mainMod, shadowMod] = await Promise.all([
            shaderModule(this.gpu, 'instanced-props'),
            shaderModule(this.gpu, 'instanced-shadow'),
        ]);

        const vertexLayout: GPUVertexBufferLayout = {
            arrayStride: INSTANCED_VERTEX_BYTES,
            stepMode: 'vertex',
            attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x3' },
                { shaderLocation: 1, offset: 12, format: 'float32x3' },
                { shaderLocation: 2, offset: 24, format: 'float32x2' },
                { shaderLocation: 3, offset: 32, format: 'float32x4' },
            ],
        };
        const instanceLayout: GPUVertexBufferLayout = {
            arrayStride: INSTANCE_BYTES,
            stepMode: 'instance',
            attributes: [
                { shaderLocation: 4, offset: 0, format: 'float32x4' },
                { shaderLocation: 5, offset: 16, format: 'float32x4' },
                { shaderLocation: 6, offset: 32, format: 'float32x4' },
                { shaderLocation: 7, offset: 48, format: 'float32x4' },
            ],
        };

        const [pipe, spipe] = await Promise.all([
            device.createRenderPipelineAsync({
                label: 'instanced-props-opaque',
                layout: 'auto',
                vertex: { module: mainMod, entryPoint: 'vs_main', buffers: [vertexLayout, instanceLayout] },
                fragment: { module: mainMod, entryPoint: 'fs_main', targets: [{ format: 'rgba16float' }] },
                primitive: { topology: 'triangle-list', cullMode: 'none' },
                depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
            }),
            device.createRenderPipelineAsync({
                label: 'instanced-props-shadow',
                layout: 'auto',
                vertex: {
                    module: shadowMod,
                    entryPoint: 'vs_shadow',
                    buffers: [
                        { arrayStride: INSTANCED_VERTEX_BYTES, stepMode: 'vertex', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] },
                        instanceLayout,
                    ],
                },
                fragment: { module: shadowMod, entryPoint: 'fs_shadow', targets: [] },
                primitive: { topology: 'triangle-list', cullMode: 'none' },
                depthStencil: { format: 'depth16unorm', depthWriteEnabled: true, depthCompare: 'greater' },
            }),
        ]);

        this.pipeline = pipe;
        this.shadowPipeline = spipe;
        this.pbrSampler = device.createSampler({
            label: 'instanced-pbr-sampler',
            addressModeU: 'repeat',
            addressModeV: 'repeat',
            magFilter: 'linear',
            minFilter: 'linear',
            mipmapFilter: 'linear',
            maxAnisotropy: 8,
        });
    }

    invalidateBindings(): void {
        this.frameGroup = null;
        for (const b of this.batches) {
            b.shadowGroup = null;
            b.shadowGroupKey = null;
        }
    }

    consumeShadowsDirty(): boolean {
        if (!this.shadowsDirty) return false;
        this.shadowsDirty = false;
        return true;
    }

    hasShadowCasters(): boolean {
        return this.shadowPipeline !== null && this.batches.some((b) => b.castsShadow && b.instanceCount > 0);
    }

    hasBatches(): boolean {
        return this.batches.length > 0;
    }

    totalInstanceCount(): number {
        let sum = 0;
        for (const b of this.batches) sum += b.instanceCount;
        return sum;
    }

    clearBatches(): void {
        for (const b of this.batches) {
            b.instanceBuf.destroy();
            for (const u of b.matUniforms) u.destroy();
            b.shadowUniform.destroy();
        }
        if (this.batches.length > 0) this.shadowsDirty = true;
        this.batches = [];
    }

    /**
     * Compile one static GPU instance batch (uploaded ONCE when an era loads — zero CPU transforms per frame!).
     */
    addBatch(
        id: string,
        modelOrPrimitives: LoadedGltfModel | readonly GpuMeshPrimitive[],
        placements: readonly InstancedPlacement[],
        castsShadow = true,
    ): void {
        if (!this.pipeline || !this.pbrSampler || placements.length === 0) return;
        const primitives = Array.isArray(modelOrPrimitives)
            ? modelOrPrimitives
            : (modelOrPrimitives as LoadedGltfModel).primitives;
        if (primitives.length === 0) return;

        // Compute float64 centroid anchor so all per-instance offsets stay within +/- 1.5 km (<0.1 mm float32 error!)
        let ax = 0, ay = 0, az = 0;
        for (const p of placements) {
            ax += p.position[0];
            ay += p.position[1];
            az += p.position[2];
        }
        const anchor: Vec3 = [ax / placements.length, ay / placements.length, az / placements.length];

        const data = new Float32Array(placements.length * INSTANCE_FLOATS);
        for (let i = 0; i < placements.length; i++) {
            const pl = placements[i]!;
            const [east, up, north] = planetTangentBasis(pl.position);
            const c = Math.cos(pl.yaw), s = Math.sin(pl.yaw);
            const rx: Vec3 = [east[0] * c - north[0] * s, east[1] * c - north[1] * s, east[2] * c - north[2] * s];
            const rz: Vec3 = [east[0] * s + north[0] * c, east[1] * s + north[1] * c, east[2] * s + north[2] * c];
            const o = i * INSTANCE_FLOATS;
            data[o]      = pl.position[0] - anchor[0];
            data[o + 1]  = pl.position[1] - anchor[1];
            data[o + 2]  = pl.position[2] - anchor[2];
            data[o + 3]  = pl.scale;
            data[o + 4]  = rx[0];
            data[o + 5]  = rx[1];
            data[o + 6]  = rx[2];
            data[o + 7]  = pl.phase ?? (i * 1.6180339) % 6.283185;
            data[o + 8]  = up[0];
            data[o + 9]  = up[1];
            data[o + 10] = up[2];
            data[o + 11] = pl.yScale ?? 1.0;
            data[o + 12] = rz[0];
            data[o + 13] = rz[1];
            data[o + 14] = rz[2];
            data[o + 15] = pl.tint ?? 1.0;
        }

        const { device } = this.gpu;
        const instanceBuf = device.createBuffer({
            label: `inst-buf-${id}`,
            size: data.byteLength,
            usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(instanceBuf, 0, data.buffer, data.byteOffset, data.byteLength);

        const matLayout = this.pipeline.getBindGroupLayout(1);
        const matUniforms: GPUBuffer[] = [];
        const matGroups: GPUBindGroup[] = [];
        for (let mIdx = 0; mIdx < primitives.length; mIdx++) {
            const mat = primitives[mIdx]!.material;
            const ubuf = device.createBuffer({
                label: `inst-mat-${id}-${mIdx}`,
                size: 48,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            const init = new Float32Array([
                0, 0, 0, 0,
                mat.baseColor[0], mat.baseColor[1], mat.baseColor[2], mat.baseColor[3],
                mat.roughnessFactor, mat.metallicFactor, mat.alphaCutoff, mat.windStrength,
            ]);
            device.queue.writeBuffer(ubuf, 0, init);
            matUniforms.push(ubuf);
            matGroups.push(device.createBindGroup({
                label: `inst-bg-${id}-${mIdx}`,
                layout: matLayout,
                entries: [
                    { binding: 0, resource: { buffer: ubuf } },
                    { binding: 1, resource: mat.albedoView },
                    { binding: 2, resource: mat.normalView },
                    { binding: 3, resource: mat.armView },
                    { binding: 4, resource: this.pbrSampler },
                ],
            }));
        }

        const shadowUniform = device.createBuffer({
            label: `inst-sh-u-${id}`,
            size: 32,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        this.batches.push({
            id,
            anchor,
            primitives,
            instanceBuf,
            instanceCount: placements.length,
            castsShadow,
            matUniforms,
            matGroups,
            shadowUniform,
            shadowGroup: null,
            shadowGroupKey: null,
        });
        if (castsShadow) this.shadowsDirty = true;
    }

    /** Upload ONLY one 16-byte float64->float32 anchor delta per batch per frame (zero CPU vertex transforms!). */
    prepare(view: View): void {
        this.lastEye = [view.eye[0], view.eye[1], view.eye[2]];
        const { device } = this.gpu;
        const delta = new Float32Array(4);
        for (const b of this.batches) {
            delta[0] = b.anchor[0] - view.eye[0];
            delta[1] = b.anchor[1] - view.eye[1];
            delta[2] = b.anchor[2] - view.eye[2];
            delta[3] = 0;
            for (const u of b.matUniforms) {
                device.queue.writeBuffer(u, 0, delta);
            }
        }
    }

    /** Inject shadow-casting GPU instance batches (ships, oak trees, shrubs) into mote's sun shadow chart. */
    drawShadowIntoChart(
        encoder: GPUCommandEncoder,
        chartIndex: number,
        chartsUniform: GPUBuffer,
        heightsBuf: GPUBuffer,
        depthView: GPUTextureView,
    ): void {
        if (!this.hasShadowCasters() || !this.shadowPipeline) return;
        const { device } = this.gpu;

        const pass = encoder.beginRenderPass({
            label: 'instanced-shadow',
            colorAttachments: [],
            depthStencilAttachment: {
                view: depthView,
                depthClearValue: 0,
                depthLoadOp: 'clear',
                depthStoreOp: 'discard',
            },
        });
        pass.setPipeline(this.shadowPipeline);

        const buf = new ArrayBuffer(32);
        const f32 = new Float32Array(buf, 0, 4);
        const u32 = new Uint32Array(buf, 16, 4);
        u32[0] = chartIndex;

        for (const b of this.batches) {
            if (!b.castsShadow || b.instanceCount === 0) continue;
            f32[0] = b.anchor[0] - this.lastEye[0];
            f32[1] = b.anchor[1] - this.lastEye[1];
            f32[2] = b.anchor[2] - this.lastEye[2];
            f32[3] = 0;
            device.queue.writeBuffer(b.shadowUniform, 0, buf);
            if (!b.shadowGroup || b.shadowGroupKey !== heightsBuf) {
                b.shadowGroup = bind(this.gpu, this.shadowPipeline, chartsUniform, heightsBuf, b.shadowUniform);
                b.shadowGroupKey = heightsBuf;
            }
            pass.setBindGroup(0, b.shadowGroup);
            pass.setVertexBuffer(1, b.instanceBuf);
            for (const prim of b.primitives) {
                pass.setVertexBuffer(0, prim.vbuf);
                pass.setIndexBuffer(prim.ibuf, 'uint32');
                pass.drawIndexed(prim.indexCount, b.instanceCount, 0, 0, 0);
            }
        }
        pass.end();
    }

    /** Draw all opaque & alpha-cutout instanced meshes into the shared props render pass. */
    drawInPass(
        pass: GPURenderPassEncoder,
        uniform: GPUBuffer,
        picture: GPUTexture,
        chartLooks: readonly (GPUBuffer | GPUTextureView | GPUSampler)[],
        airLooks: readonly GPUTextureView[],
        sunRows: GPUTextureView,
    ): void {
        if (this.batches.length === 0 || !this.pipeline) return;
        this.frameGroup ??= bind(this.gpu, this.pipeline, uniform, picture.createView(), ...chartLooks, ...airLooks, sunRows);

        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, this.frameGroup);

        for (const b of this.batches) {
            if (b.instanceCount === 0) continue;
            pass.setVertexBuffer(1, b.instanceBuf);
            for (let i = 0; i < b.primitives.length; i++) {
                const prim = b.primitives[i]!;
                pass.setBindGroup(1, b.matGroups[i]!);
                pass.setVertexBuffer(0, prim.vbuf);
                pass.setIndexBuffer(prim.ibuf, 'uint32');
                pass.drawIndexed(prim.indexCount, b.instanceCount, 0, 0, 0);
            }
        }
    }
}
