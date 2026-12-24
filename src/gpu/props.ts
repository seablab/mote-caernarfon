/**
 * WHY: manages depth-composited, physically-lit 3D meshes AND animated alpine water spawned into
 * mote's planetary world, plus real sun-shadow-chart injection so spawned buildings, bridges, pine
 * trees, and starships cast crisp planetary sun shadows onto the 12M+ Gaussian-splat terrain.
 */
import type { Vec3, View } from '../camera.ts';
import type { Gpu } from './device.ts';
import type { InstancedPropRenderer } from './instancedProps.ts';
import type { PbrGpuResources } from './pbrAssets.ts';
import { bind, computeProgram, shaderModule } from './programs.ts';

/** 14 floats (56 bytes) per vertex: rel(3), normal(3), albedo(3), roughness(1), emissive/flow(3), metallic/clarity(1). */
export const PROP_VERTEX_FLOATS = 14;
export const PROP_VERTEX_BYTES = PROP_VERTEX_FLOATS * 4;

export interface PropMeshData {
    /** Interleaved local-space vertices: px,py,pz, nx,ny,nz, r,g,b,roughness, er,eg,eb,metallic */
    readonly vertices: Float32Array;
    /** Triangle indices */
    readonly indices: Uint32Array;
}

export interface PropInstance {
    readonly id: string;
    readonly kind?: string;
    /** Planetary world anchor in metres from planet centre (float64). */
    position: Vec3;
    /** Orthonormal local basis columns: right (X), up (Y), forward (Z). Defaults to planet tangent frame. */
    basis?: readonly [Vec3, Vec3, Vec3];
    /** Uniform or per-axis scale in metres. */
    scale?: number | Vec3;
    /** Yaw rotation around local up axis in radians. */
    yaw?: number;
    /** Pitch rotation around local right axis in radians. */
    pitch?: number;
    /** Roll rotation around local forward axis in radians. */
    roll?: number;
    /** Local mesh geometry. */
    mesh: PropMeshData;
    /** True for transparent animated water surfaces (rendered after opaque props, no shadow casting). */
    water?: boolean;
    /** Whether this prop casts real sun shadows onto mote's Gaussian-splat terrain. Default true (false for water). */
    castsShadow?: boolean;
    /** Optional per-frame animation callback (time in seconds, dt in seconds). */
    update?: (prop: PropInstance, time: number, dt: number) => void;
    /** Optional metadata for Tornus live runtime snapshot. */
    meta?: Record<string, unknown>;
}

const unit = (v: Vec3): Vec3 => {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
};

const cross = (a: Vec3, b: Vec3): Vec3 => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];

/** Right-handed tangent basis (east, up, north) at a planetary position. */
export function planetTangentBasis(pos: Vec3): [Vec3, Vec3, Vec3] {
    const up = unit(pos);
    const pole: Vec3 = Math.abs(up[1]) > 0.92 ? [1, 0, 0] : [0, 1, 0];
    const east = unit(cross(pole, up));
    const north = unit(cross(up, east));
    return [east, up, north];
}

function rotatedBasis(base: readonly [Vec3, Vec3, Vec3], yaw: number, pitch: number, roll: number): [Vec3, Vec3, Vec3] {
    let [rx, ry, rz] = base;
    if (yaw !== 0) {
        const c = Math.cos(yaw), s = Math.sin(yaw);
        const nx: Vec3 = [rx[0] * c - rz[0] * s, rx[1] * c - rz[1] * s, rx[2] * c - rz[2] * s];
        const nz: Vec3 = [rx[0] * s + rz[0] * c, rx[1] * s + rz[1] * c, rx[2] * s + rz[2] * c];
        rx = nx; rz = nz;
    }
    if (pitch !== 0) {
        const c = Math.cos(pitch), s = Math.sin(pitch);
        const ny: Vec3 = [ry[0] * c - rz[0] * s, ry[1] * c - rz[1] * s, ry[2] * c - rz[2] * s];
        const nz: Vec3 = [ry[0] * s + rz[0] * c, ry[1] * s + rz[1] * c, ry[2] * s + rz[2] * c];
        ry = ny; rz = nz;
    }
    if (roll !== 0) {
        const c = Math.cos(roll), s = Math.sin(roll);
        const nx: Vec3 = [rx[0] * c + ry[0] * s, rx[1] * c + ry[1] * s, rx[2] * c + ry[2] * s];
        const ny: Vec3 = [-rx[0] * s + ry[0] * c, -rx[1] * s + ry[1] * c, -rx[2] * s + ry[2] * c];
        rx = nx; ry = ny;
    }
    return [rx, ry, rz];
}

export class PropRenderer {
    private readonly gpu: Gpu;
    private opaquePipeline: GPURenderPipeline | null = null;
    private waterPipeline: GPURenderPipeline | null = null;
    private shadowPipeline: GPURenderPipeline | null = null;
    private vbaoPipeline: GPUComputePipeline | null = null;
    private readonly linearSampler: GPUSampler;
    private group: GPUBindGroup | null = null;
    private waterGroup: GPUBindGroup | null = null;
    private vbaoGroup: GPUBindGroup | null = null;
    private shadowGroup: GPUBindGroup | null = null;
    private shadowGroupKey: GPUBuffer | null = null;
    private depthTex: GPUTexture | null = null;
    private reflectionCopy: GPUTexture | null = null;
    private depthW = 0;
    private depthH = 0;

    private vbuf: GPUBuffer | null = null;
    private ibuf: GPUBuffer | null = null;
    private vCap = 0;
    private iCap = 0;
    private vStaging = new Float32Array(0);
    private iStaging = new Uint32Array(0);

    private opaqueIndices = 0;
    private shadowIndices = 0;
    private waterIndices = 0;
    private totalVerts = 0;

    private props: PropInstance[] = [];
    private shadowsDirty = false;
    private elapsed = 0;
    private lastTick = performance.now();

    constructor(gpu: Gpu) {
        this.gpu = gpu;
        this.linearSampler = gpu.device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    }

    async load(): Promise<void> {
        if (this.opaquePipeline) return;
        const [propMod, shadowMod, vbao] = await Promise.all([
            shaderModule(this.gpu, 'props'),
            shaderModule(this.gpu, 'props-shadow'),
            computeProgram(this.gpu, 'vbao'),
        ]);
        const vertexLayout: GPUVertexBufferLayout = {
            arrayStride: PROP_VERTEX_BYTES,
            attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x3' },
                { shaderLocation: 1, offset: 12, format: 'float32x3' },
                { shaderLocation: 2, offset: 24, format: 'float32x4' },
                { shaderLocation: 3, offset: 40, format: 'float32x4' },
            ],
        };
        const [opaque, water, shadow] = await Promise.all([
            this.gpu.device.createRenderPipelineAsync({
                label: 'props-opaque',
                layout: 'auto',
                vertex: { module: propMod, entryPoint: 'vs_main', buffers: [vertexLayout] },
                fragment: { module: propMod, entryPoint: 'fs_main', targets: [{ format: 'rgba16float' }] },
                primitive: { topology: 'triangle-list', cullMode: 'none' },
                depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
            }),
            this.gpu.device.createRenderPipelineAsync({
                label: 'props-water',
                layout: 'auto',
                vertex: { module: propMod, entryPoint: 'vs_main', buffers: [vertexLayout] },
                fragment: { module: propMod, entryPoint: 'fs_main', targets: [{ format: 'rgba16float' }] },
                primitive: { topology: 'triangle-list', cullMode: 'none' },
                depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater' },
            }),
            this.gpu.device.createRenderPipelineAsync({
                label: 'props-shadow',
                layout: 'auto',
                vertex: {
                    module: shadowMod,
                    entryPoint: 'vs_shadow',
                    buffers: [{ arrayStride: PROP_VERTEX_BYTES, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
                },
                fragment: { module: shadowMod, entryPoint: 'fs_shadow', targets: [] },
                primitive: { topology: 'triangle-list', cullMode: 'none' },
                depthStencil: { format: 'depth16unorm', depthWriteEnabled: true, depthCompare: 'greater' },
            }),
        ]);
        this.opaquePipeline = opaque;
        this.waterPipeline = water;
        this.shadowPipeline = shadow;
        this.vbaoPipeline = vbao;
    }

    setProps(list: PropInstance[]): void {
        this.props = [...list];
        this.shadowsDirty = true;
    }

    addProp(prop: PropInstance): void {
        const idx = this.props.findIndex((p) => p.id === prop.id);
        if (idx >= 0) this.props[idx] = prop;
        else this.props.push(prop);
        this.shadowsDirty = true;
    }

    removeProp(id: string): boolean {
        const before = this.props.length;
        this.props = this.props.filter((p) => p.id !== id);
        if (this.props.length !== before) {
            this.shadowsDirty = true;
            return true;
        }
        return false;
    }

    clear(): void {
        if (this.props.length > 0) this.shadowsDirty = true;
        this.props = [];
    }

    list(): readonly PropInstance[] {
        return this.props;
    }

    consumeShadowsDirty(): boolean {
        if (!this.shadowsDirty) return false;
        this.shadowsDirty = false;
        return true;
    }

    hasShadowCasters(): boolean {
        return this.shadowIndices > 0 && this.shadowPipeline !== null && this.vbuf !== null && this.ibuf !== null;
    }

    invalidateBindings(): void {
        this.group = null;
        this.waterGroup = null;
        this.vbaoGroup = null;
        this.shadowGroup = null;
        this.shadowGroupKey = null;
    }

    resize(width: number, height: number): void {
        if (width === this.depthW && height === this.depthH && this.depthTex) return;
        this.depthTex?.destroy();
        this.reflectionCopy?.destroy();
        this.depthW = width;
        this.depthH = height;
        this.depthTex = this.gpu.device.createTexture({
            label: 'props-depth',
            size: [width, height],
            format: 'depth32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.reflectionCopy = this.gpu.device.createTexture({
            label: 'props-reflection-copy',
            size: [width, height],
            format: 'rgba16float',
            usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.group = null;
        this.waterGroup = null;
        this.vbaoGroup = null;
    }

    private ensureBuffers(totalVerts: number, totalIndices: number): void {
        const { device } = this.gpu;
        if (totalVerts > this.vCap) {
            this.vbuf?.destroy();
            this.vCap = Math.max(totalVerts, Math.ceil(this.vCap * 1.5), 4096);
            this.vbuf = device.createBuffer({
                label: 'props-vbuf',
                size: this.vCap * PROP_VERTEX_BYTES,
                usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
            });
            this.vStaging = new Float32Array(this.vCap * PROP_VERTEX_FLOATS);
        }
        if (totalIndices > this.iCap) {
            this.ibuf?.destroy();
            this.iCap = Math.max(totalIndices, Math.ceil(this.iCap * 1.5), 8192);
            this.ibuf = device.createBuffer({
                label: 'props-ibuf',
                size: this.iCap * 4,
                usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
            });
            this.iStaging = new Uint32Array(this.iCap);
        }
    }

    /**
     * Step prop animations and upload Float64-to-Float32 eye-relative vertices once per frame
     * BEFORE sun shadow charts and main drawing run.
     * Index layout in `ibuf`: [0..shadowIndices) opaque shadow-casters, [shadowIndices..opaqueIndices)
     * opaque non-casters, [opaqueIndices..opaqueIndices+waterIndices) animated water surfaces.
     */
    prepare(view: View): void {
        this.opaqueIndices = 0;
        this.shadowIndices = 0;
        this.waterIndices = 0;
        this.totalVerts = 0;
        if (this.props.length === 0) return;

        const now = performance.now();
        const dt = Math.min(0.1, Math.max(0, (now - this.lastTick) / 1000));
        this.lastTick = now;
        this.elapsed += dt;

        const shadowCasters: PropInstance[] = [];
        const opaqueNoShadow: PropInstance[] = [];
        const waterProps: PropInstance[] = [];
        let totalVerts = 0;
        let totalIndices = 0;

        for (const prop of this.props) {
            prop.update?.(prop, this.elapsed, dt);
            const vc = prop.mesh.vertices.length / PROP_VERTEX_FLOATS;
            const ic = prop.mesh.indices.length;
            if (vc === 0 || ic === 0) continue;
            totalVerts += vc;
            totalIndices += ic;
            if (prop.water) waterProps.push(prop);
            else if (prop.castsShadow === false) opaqueNoShadow.push(prop);
            else shadowCasters.push(prop);
        }
        if (totalVerts === 0 || totalIndices === 0) return;

        this.ensureBuffers(totalVerts, totalIndices);

        const ex = view.eye[0], ey = view.eye[1], ez = view.eye[2];
        const vOut = this.vStaging;
        const iOut = this.iStaging;
        let vCursor = 0;
        let iCursor = 0;

        const packGroup = (group: PropInstance[]): number => {
            const startI = iCursor;
            for (const prop of group) {
                const srcV = prop.mesh.vertices;
                const srcI = prop.mesh.indices;
                const vCount = srcV.length / PROP_VERTEX_FLOATS;
                const baseV = vCursor;

                const ox = prop.position[0] - ex;
                const oy = prop.position[1] - ey;
                const oz = prop.position[2] - ez;

                const baseBasis = prop.basis ?? planetTangentBasis(prop.position);
                const [bx, by, bz] = rotatedBasis(baseBasis, prop.yaw ?? 0, prop.pitch ?? 0, prop.roll ?? 0);
                const sx = typeof prop.scale === 'number' ? prop.scale : (prop.scale?.[0] ?? 1);
                const sy = typeof prop.scale === 'number' ? prop.scale : (prop.scale?.[1] ?? 1);
                const sz = typeof prop.scale === 'number' ? prop.scale : (prop.scale?.[2] ?? 1);
                const isx = sx !== 0 ? 1 / sx : 1;
                const isy = sy !== 0 ? 1 / sy : 1;
                const isz = sz !== 0 ? 1 / sz : 1;

                for (let k = 0; k < vCount; k++) {
                    const si = k * PROP_VERTEX_FLOATS;
                    const di = (baseV + k) * PROP_VERTEX_FLOATS;
                    const lx = srcV[si]! * sx;
                    const ly = srcV[si + 1]! * sy;
                    const lz = srcV[si + 2]! * sz;

                    vOut[di]     = ox + bx[0] * lx + by[0] * ly + bz[0] * lz;
                    vOut[di + 1] = oy + bx[1] * lx + by[1] * ly + bz[1] * lz;
                    vOut[di + 2] = oz + bx[2] * lx + by[2] * ly + bz[2] * lz;

                    const lnx = srcV[si + 3]! * isx;
                    const lny = srcV[si + 4]! * isy;
                    const lnz = srcV[si + 5]! * isz;
                    const wnx = bx[0] * lnx + by[0] * lny + bz[0] * lnz;
                    const wny = bx[1] * lnx + by[1] * lny + bz[1] * lnz;
                    const wnz = bx[2] * lnx + by[2] * lny + bz[2] * lnz;
                    const nl = Math.hypot(wnx, wny, wnz) || 1;
                    vOut[di + 3] = wnx / nl;
                    vOut[di + 4] = wny / nl;
                    vOut[di + 5] = wnz / nl;

                    vOut[di + 6]  = srcV[si + 6]!;
                    vOut[di + 7]  = srcV[si + 7]!;
                    vOut[di + 8]  = srcV[si + 8]!;
                    vOut[di + 9]  = srcV[si + 9]!;
                    vOut[di + 10] = srcV[si + 10]!;
                    vOut[di + 11] = srcV[si + 11]!;
                    vOut[di + 12] = srcV[si + 12]!;
                    vOut[di + 13] = srcV[si + 13]!;
                }

                for (let k = 0; k < srcI.length; k++) {
                    iOut[iCursor + k] = baseV + srcI[k]!;
                }
                vCursor += vCount;
                iCursor += srcI.length;
            }
            return iCursor - startI;
        };

        this.shadowIndices = packGroup(shadowCasters);
        const noShadowCount = packGroup(opaqueNoShadow);
        this.opaqueIndices = this.shadowIndices + noShadowCount;
        this.waterIndices = packGroup(waterProps);
        this.totalVerts = vCursor;

        const { device } = this.gpu;
        device.queue.writeBuffer(this.vbuf!, 0, vOut.buffer, 0, this.totalVerts * PROP_VERTEX_BYTES);
        device.queue.writeBuffer(this.ibuf!, 0, iOut.buffer, 0, (this.opaqueIndices + this.waterIndices) * 4);
    }

    /** Inject shadow-casting props into one due sun chart's `heights` buffer before `each`/`spread`/`depth`. */
    drawShadowIntoChart(
        encoder: GPUCommandEncoder,
        chartIndex: number,
        chartsUniform: GPUBuffer,
        heightsBuf: GPUBuffer,
        depthView: GPUTextureView,
    ): void {
        if (!this.hasShadowCasters() || !this.shadowPipeline) return;
        if (!this.shadowGroup || this.shadowGroupKey !== heightsBuf) {
            this.shadowGroup = bind(this.gpu, this.shadowPipeline, chartsUniform, heightsBuf);
            this.shadowGroupKey = heightsBuf;
        }
        const pass = encoder.beginRenderPass({
            label: 'props-shadow',
            colorAttachments: [],
            depthStencilAttachment: {
                view: depthView,
                depthClearValue: 0,
                depthLoadOp: 'clear',
                depthStoreOp: 'discard',
            },
        });
        pass.setPipeline(this.shadowPipeline);
        pass.setBindGroup(0, this.shadowGroup);
        pass.setVertexBuffer(0, this.vbuf!);
        pass.setIndexBuffer(this.ibuf!, 'uint32');
        pass.drawIndexed(this.shadowIndices, 1, 0, 0, chartIndex);
        pass.end();
    }

    draw(
        encoder: GPUCommandEncoder,
        passDesc: GPUComputePassTimestampWrites | undefined,
        uniform: GPUBuffer,
        picture: GPUTexture,
        smoothed: GPUTexture,
        chartLooks: readonly (GPUBuffer | GPUTextureView | GPUSampler)[],
        airLooks: readonly GPUTextureView[],
        sunRows: GPUTextureView,
        pbr: PbrGpuResources,
        instanced?: InstancedPropRenderer,
        vbaoDesc?: GPUComputePassDescriptor,
    ): void {
        const hasOpaque = this.opaqueIndices > 0 || Boolean(instanced?.hasBatches());
        const hasWater = this.waterIndices > 0;
        if ((!hasOpaque && !hasWater) || !this.opaquePipeline || !this.waterPipeline || !this.depthTex || !this.reflectionCopy) return;

        const pbrLooks = [pbr.albedoView, pbr.normalView, pbr.armView, pbr.sampler, this.reflectionCopy.createView(), sunRows] as const;
        this.group ??= bind(this.gpu, this.opaquePipeline, uniform, picture.createView(), ...chartLooks, ...airLooks, ...pbrLooks);
        this.waterGroup ??= bind(this.gpu, this.waterPipeline, uniform, picture.createView(), ...chartLooks, ...airLooks, ...pbrLooks);

        // Pass 1: Opaque architecture/bridges/roads + GPU-instanced glTF ships, alpha-card oaks, ferns & 3D grass (shared depth!)
        if (hasOpaque) {
            const pass = encoder.beginRenderPass({
                label: 'props',
                ...(passDesc ? { timestampWrites: passDesc } : {}),
                colorAttachments: [{
                    view: smoothed.createView(),
                    loadOp: 'load',
                    storeOp: 'store',
                }],
                depthStencilAttachment: {
                    view: this.depthTex.createView(),
                    depthClearValue: 0.0,
                    depthLoadOp: 'clear',
                    depthStoreOp: 'store',
                },
            });
            if (this.opaqueIndices > 0 && this.vbuf && this.ibuf) {
                pass.setVertexBuffer(0, this.vbuf);
                pass.setIndexBuffer(this.ibuf, 'uint32');
                pass.setPipeline(this.opaquePipeline);
                pass.setBindGroup(0, this.group);
                pass.drawIndexed(this.opaqueIndices, 1, 0, 0, 0);
            }
            instanced?.drawInPass(pass, uniform, picture, chartLooks, airLooks, sunRows);
            pass.end();
        }

        // Pass 2: Copy rendered opaque scene (Castle + Ships + Trees + Clouds + Terrain) for zero-lag SSR water reflections!
        if (hasWater) {
            encoder.copyTextureToTexture({ texture: smoothed }, { texture: this.reflectionCopy }, [this.depthW, this.depthH]);
            const wPass = encoder.beginRenderPass({
                label: 'props-water',
                ...(!hasOpaque && passDesc ? { timestampWrites: passDesc } : {}),
                colorAttachments: [{
                    view: smoothed.createView(),
                    loadOp: 'load',
                    storeOp: 'store',
                }],
                depthStencilAttachment: {
                    view: this.depthTex.createView(),
                    depthClearValue: 0.0,
                    depthLoadOp: hasOpaque ? 'load' : 'clear',
                    depthStoreOp: 'store',
                },
            });
            if (this.vbuf && this.ibuf) {
                wPass.setVertexBuffer(0, this.vbuf);
                wPass.setIndexBuffer(this.ibuf, 'uint32');
                wPass.setPipeline(this.waterPipeline);
                wPass.setBindGroup(0, this.waterGroup);
                wPass.drawIndexed(this.waterIndices, 1, this.opaqueIndices, 0, 0);
            }
            wPass.end();
        }

        // Pass 3: Screen-space visibility bitmask ambient occlusion, multi-bounce bleed, and dual-lobe bloom
        if (vbaoDesc && this.vbaoPipeline) {
            encoder.copyTextureToTexture({ texture: smoothed }, { texture: this.reflectionCopy }, [this.depthW, this.depthH]);
            this.vbaoGroup ??= bind(
                this.gpu,
                this.vbaoPipeline,
                uniform,
                this.reflectionCopy.createView(),
                this.depthTex.createView(),
                this.linearSampler,
                smoothed.createView(),
            );
            const vPass = encoder.beginComputePass(vbaoDesc);
            vPass.setPipeline(this.vbaoPipeline);
            vPass.setBindGroup(0, this.vbaoGroup);
            vPass.dispatchWorkgroups(Math.ceil(this.depthW / 8), Math.ceil(this.depthH / 8));
            vPass.end();
        }
    }
}
