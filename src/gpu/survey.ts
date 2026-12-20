/**
 * WHY: runs batch terrain raycasts on the GPU against mote's live octree field (`survey.wgsl`).
 * Returns exact Float64 planetary surface coordinates, elevation, and surface normals for up to
 * 2,048 world points per call so roads, rivers, settlements, forests, and starships sit flush
 * on the true procedural terrain.
 */
import type { Vec3 } from '../camera.ts';
import type { Scene } from '../scene/scene.ts';
import type { Gpu } from './device.ts';
import { bind, computeProgram } from './programs.ts';
import { RADIUS } from '../world/ground.ts';

export const MAX_SURVEY_POINTS = 2048;

export interface SurveyHit {
    readonly valid: boolean;
    /** Exact Float64 planetary surface position (metres from planet centre). */
    readonly position: Vec3;
    /** Unit surface normal pointing outward from ground. */
    readonly normal: Vec3;
    /** Altitude above planet datum RADIUS (metres). */
    readonly altitude: number;
    /** Slope angle in degrees relative to local planetary up (0 = perfectly flat, 90 = vertical cliff). */
    readonly slopeDeg: number;
    /** Dot product of surface normal with planetary up (1 = flat, 0 = vertical). */
    readonly flatCos: number;
}

interface PendingJob {
    readonly startsWorld: Vec3[];
    readonly downDirs: Vec3[];
    readonly maxDist: number;
    readonly resolve: (hits: SurveyHit[]) => void;
    readonly reject: (err: Error) => void;
}

const unit = (v: Vec3): Vec3 => {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
};

export class TerrainSurvey {
    private readonly gpu: Gpu;
    private pipeline: GPUComputePipeline | null = null;
    private group: GPUBindGroup | null = null;
    private readonly queryBuf: GPUBuffer;
    private readonly resultBuf: GPUBuffer;
    private readonly readBuf: GPUBuffer;
    private readonly queryData = new Float32Array(MAX_SURVEY_POINTS * 4);
    private busy = false;
    private queue: PendingJob[] = [];
    private activeJob: PendingJob | null = null;

    constructor(gpu: Gpu) {
        this.gpu = gpu;
        const { device } = gpu;
        const bytes = MAX_SURVEY_POINTS * 16;
        this.queryBuf = device.createBuffer({ label: 'survey-queries', size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        this.resultBuf = device.createBuffer({ label: 'survey-results', size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        this.readBuf = device.createBuffer({ label: 'survey-read', size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }

    async load(): Promise<void> {
        if (this.pipeline) return;
        this.pipeline = await computeProgram(this.gpu, 'survey', { enable: ['f16'] });
    }

    attach(scene: Scene, uniform: GPUBuffer): void {
        if (!this.pipeline || !scene.ground) {
            this.group = null;
            return;
        }
        this.group = bind(this.gpu, this.pipeline, uniform, scene.ground.nodes, scene.ground.field, this.queryBuf, this.resultBuf);
    }

    /**
     * Probe exact planetary terrain positions and normals at arbitrary planetary points.
     * Rays start `liftM` metres above each point's radius and march radially inward toward planet centre.
     */
    async probePoints(points: readonly Vec3[], liftM = 350, maxDist = 1400): Promise<SurveyHit[]> {
        if (points.length === 0) return [];
        const all: SurveyHit[] = [];
        for (let offset = 0; offset < points.length; offset += MAX_SURVEY_POINTS) {
            const slice = points.slice(offset, offset + MAX_SURVEY_POINTS);
            const batch = await this.probeBatch(slice, liftM, maxDist);
            all.push(...batch);
        }
        return all;
    }

    private probeBatch(points: readonly Vec3[], liftM: number, maxDist: number): Promise<SurveyHit[]> {
        const startsWorld: Vec3[] = [];
        const downDirs: Vec3[] = [];
        for (const p of points) {
            const r = Math.hypot(p[0], p[1], p[2]) || RADIUS;
            const up: Vec3 = [p[0] / r, p[1] / r, p[2] / r];
            const startR = r + liftM;
            startsWorld.push([up[0] * startR, up[1] * startR, up[2] * startR]);
            downDirs.push([-up[0], -up[1], -up[2]]);
        }
        return new Promise<SurveyHit[]>((resolve, reject) => {
            this.queue.push({ startsWorld, downDirs, maxDist, resolve, reject });
        });
    }

    /** Called by Renderer.frame() right after scene.prepare() so queries run against the current Frame uniform & octree. */
    dispatch(encoder: GPUCommandEncoder, eye: Vec3): void {
        if (this.busy || this.queue.length === 0 || !this.pipeline || !this.group) return;
        const job = this.queue.shift()!;
        this.activeJob = job;
        this.busy = true;

        const n = job.startsWorld.length;
        this.queryData.fill(0);
        for (let i = 0; i < n; i++) {
            const s = job.startsWorld[i]!;
            const o = i * 4;
            this.queryData[o] = s[0] - eye[0];
            this.queryData[o + 1] = s[1] - eye[1];
            this.queryData[o + 2] = s[2] - eye[2];
            this.queryData[o + 3] = job.maxDist;
        }
        this.gpu.device.queue.writeBuffer(this.queryBuf, 0, this.queryData.buffer, 0, n * 16);

        const pass = encoder.beginComputePass({ label: 'survey' });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, this.group);
        pass.dispatchWorkgroups(Math.ceil(n / 64));
        pass.end();
        encoder.copyBufferToBuffer(this.resultBuf, 0, this.readBuf, 0, n * 16);
    }

    /** Called by Renderer.frame() right after queue.submit(). */
    submitted(): void {
        const job = this.activeJob;
        if (!job) return;
        this.activeJob = null;
        const n = job.startsWorld.length;
        this.readBuf.mapAsync(GPUMapMode.READ, 0, n * 16).then(() => {
            const raw = new Float32Array(this.readBuf.getMappedRange(0, n * 16).slice(0));
            this.readBuf.unmap();
            this.busy = false;

            const hits: SurveyHit[] = new Array(n);
            for (let i = 0; i < n; i++) {
                const o = i * 4;
                const hitT = raw[o]!;
                const start = job.startsWorld[i]!;
                const down = job.downDirs[i]!;
                if (hitT < 0 || !Number.isFinite(hitT)) {
                    hits[i] = {
                        valid: false,
                        position: [...start],
                        normal: [-down[0], -down[1], -down[2]],
                        altitude: Math.hypot(...start) - RADIUS,
                        slopeDeg: 90,
                        flatCos: 0,
                    };
                    continue;
                }
                const pos: Vec3 = [
                    start[0] + down[0] * hitT,
                    start[1] + down[1] * hitT,
                    start[2] + down[2] * hitT,
                ];
                const up = unit(pos);
                const normal = unit([raw[o + 1]!, raw[o + 2]!, raw[o + 3]!]);
                const flatCos = Math.max(-1, Math.min(1, normal[0] * up[0] + normal[1] * up[1] + normal[2] * up[2]));
                const slopeDeg = (Math.acos(Math.max(0, flatCos)) * 180) / Math.PI;
                hits[i] = {
                    valid: true,
                    position: pos,
                    normal,
                    altitude: Math.hypot(...pos) - RADIUS,
                    slopeDeg,
                    flatCos,
                };
            }
            job.resolve(hits);
        }, (err: unknown) => {
            this.busy = false;
            job.reject(err instanceof Error ? err : new Error(String(err)));
        });
    }
}
