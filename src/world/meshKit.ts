/**
 * WHY: procedural high-detail PBR mesh builders, planetary surface placement helpers, and a zero-dependency
 * binary GLB (glTF 2.0) loader so Tornus can spawn architectural structures, vehicles, trees, monuments,
 * or CC0 3D models directly onto mote's planet in seconds.
 */
import type { Vec3 } from '../camera.ts';
import { PROP_VERTEX_FLOATS, planetTangentBasis, type PropMeshData } from '../gpu/props.ts';

export interface PropMaterial {
    /** Linear RGB albedo (0..1). */
    color: readonly [number, number, number];
    /** Roughness (0.05 = mirror-smooth, 1.0 = matte). Default 0.65. */
    roughness?: number;
    /** Metallic (0 = dielectric, 1 = bare metal). Default 0.0. */
    metallic?: number;
    /** Linear HDR emissive radiance (e.g. [4, 2, 0.5] for warm glow). Default [0, 0, 0]. */
    emissive?: readonly [number, number, number];
}

/** Convert sRGB hex color like 0xd8c3a5 or '#d8c3a5' to linear RGB triple. */
export function hexColor(hex: number | string): [number, number, number] {
    const n = typeof hex === 'string' ? parseInt(hex.replace(/^#/, ''), 16) : hex;
    const toLin = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    return [toLin(((n >> 16) & 255) / 255), toLin(((n >> 8) & 255) / 255), toLin((n & 255) / 255)];
}

/** Mutable mesh builder for composing multi-part structures into one draw-ready PropMeshData. */
export class MeshBuilder {
    private readonly verts: number[] = [];
    private readonly idxs: number[] = [];

    vertexCount(): number {
        return this.verts.length / PROP_VERTEX_FLOATS;
    }

    pushVertex(p: Vec3, n: Vec3, mat: PropMaterial): number {
        const nl = Math.hypot(n[0], n[1], n[2]) || 1;
        const idx = this.verts.length / PROP_VERTEX_FLOATS;
        const em = mat.emissive ?? [0, 0, 0];
        this.verts.push(
            p[0], p[1], p[2],
            n[0] / nl, n[1] / nl, n[2] / nl,
            mat.color[0], mat.color[1], mat.color[2], mat.roughness ?? 0.65,
            em[0], em[1], em[2], mat.metallic ?? 0.0,
        );
        return idx;
    }

    addTri(a: number, b: number, c: number): this {
        this.idxs.push(a, b, c);
        return this;
    }

    addQuad(a: number, b: number, c: number, d: number): this {
        this.idxs.push(a, b, c, a, c, d);
        return this;
    }

    /** Axis-aligned box centered at `center` with dimensions `[w, h, d]`, optionally rotated by yaw/pitch/roll. */
    addBox(
        center: Vec3,
        size: Vec3,
        mat: PropMaterial,
        rot?: { yaw?: number; pitch?: number; roll?: number },
    ): this {
        const [hx, hy, hz] = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
        const xform = makeLocalTransform(center, rot?.yaw ?? 0, rot?.pitch ?? 0, rot?.roll ?? 0);
        const faces: Array<{ n: Vec3; pts: Vec3[] }> = [
            { n: [1, 0, 0],  pts: [[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]] },
            { n: [-1, 0, 0], pts: [[-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz], [-hx, -hy, -hz]] },
            { n: [0, 1, 0],  pts: [[-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz]] },
            { n: [0, -1, 0], pts: [[-hx, -hy, hz], [-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz]] },
            { n: [0, 0, 1],  pts: [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]] },
            { n: [0, 0, -1], pts: [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]] },
        ];
        for (const f of faces) {
            const wn = xform.dir(f.n);
            const i0 = this.pushVertex(xform.pt(f.pts[0]!), wn, mat);
            const i1 = this.pushVertex(xform.pt(f.pts[1]!), wn, mat);
            const i2 = this.pushVertex(xform.pt(f.pts[2]!), wn, mat);
            const i3 = this.pushVertex(xform.pt(f.pts[3]!), wn, mat);
            this.addQuad(i0, i1, i2, i3);
        }
        return this;
    }

    /** Vertical cylinder or frustum/cone (`rTop = 0` for a cone) centered at `base` rising along +Y by `height`. */
    addCylinder(
        base: Vec3,
        rBottom: number,
        rTop: number,
        height: number,
        segments: number,
        mat: PropMaterial,
        caps = true,
        rot?: { yaw?: number; pitch?: number; roll?: number },
    ): this {
        const segs = Math.max(3, Math.round(segments));
        const xform = makeLocalTransform(base, rot?.yaw ?? 0, rot?.pitch ?? 0, rot?.roll ?? 0);
        const slope = (rBottom - rTop) / Math.max(height, 1e-4);
        const ringB: number[] = [];
        const ringT: number[] = [];
        for (let i = 0; i <= segs; i++) {
            const a = (i / segs) * Math.PI * 2;
            const ca = Math.cos(a), sa = Math.sin(a);
            const n = xform.dir([ca, slope, sa]);
            ringB.push(this.pushVertex(xform.pt([ca * rBottom, 0, sa * rBottom]), n, mat));
            ringT.push(this.pushVertex(xform.pt([ca * rTop, height, sa * rTop]), n, mat));
        }
        for (let i = 0; i < segs; i++) {
            this.addQuad(ringB[i]!, ringB[i + 1]!, ringT[i + 1]!, ringT[i]!);
        }
        if (caps && rTop > 1e-4) {
            const nTop = xform.dir([0, 1, 0]);
            const cTop = this.pushVertex(xform.pt([0, height, 0]), nTop, mat);
            const capRing: number[] = [];
            for (let i = 0; i < segs; i++) {
                const a = (i / segs) * Math.PI * 2;
                capRing.push(this.pushVertex(xform.pt([Math.cos(a) * rTop, height, Math.sin(a) * rTop]), nTop, mat));
            }
            for (let i = 0; i < segs; i++) this.addTri(cTop, capRing[i]!, capRing[(i + 1) % segs]!);
        }
        if (caps && rBottom > 1e-4) {
            const nBot = xform.dir([0, -1, 0]);
            const cBot = this.pushVertex(xform.pt([0, 0, 0]), nBot, mat);
            const capRing: number[] = [];
            for (let i = 0; i < segs; i++) {
                const a = (i / segs) * Math.PI * 2;
                capRing.push(this.pushVertex(xform.pt([Math.cos(a) * rBottom, 0, Math.sin(a) * rBottom]), nBot, mat));
            }
            for (let i = 0; i < segs; i++) this.addTri(cBot, capRing[(i + 1) % segs]!, capRing[i]!);
        }
        return this;
    }

    /** UV sphere or dome (`phiMax = Math.PI * 0.5` for a hemisphere dome). */
    addSphere(
        center: Vec3,
        radius: number,
        mat: PropMaterial,
        lonSegs = 24,
        latSegs = 14,
        phiMax = Math.PI,
    ): this {
        const rings: number[][] = [];
        for (let lat = 0; lat <= latSegs; lat++) {
            const phi = (lat / latSegs) * phiMax;
            const sp = Math.sin(phi), cp = Math.cos(phi);
            const row: number[] = [];
            for (let lon = 0; lon <= lonSegs; lon++) {
                const theta = (lon / lonSegs) * Math.PI * 2;
                const nx = sp * Math.cos(theta);
                const ny = cp;
                const nz = sp * Math.sin(theta);
                row.push(this.pushVertex([center[0] + nx * radius, center[1] + ny * radius, center[2] + nz * radius], [nx, ny, nz], mat));
            }
            rings.push(row);
        }
        for (let lat = 0; lat < latSegs; lat++) {
            for (let lon = 0; lon < lonSegs; lon++) {
                const a = rings[lat]![lon]!;
                const b = rings[lat + 1]![lon]!;
                const c = rings[lat + 1]![lon + 1]!;
                const d = rings[lat]![lon + 1]!;
                this.addQuad(a, b, c, d);
            }
        }
        return this;
    }

    /** Horizontal or vertical torus ring (great for portals, landing pads, sci-fi rings, arches). */
    addTorus(
        center: Vec3,
        majorR: number,
        minorR: number,
        mat: PropMaterial,
        majorSegs = 32,
        minorSegs = 14,
        rot?: { yaw?: number; pitch?: number; roll?: number },
        arc = Math.PI * 2,
    ): this {
        const xform = makeLocalTransform(center, rot?.yaw ?? 0, rot?.pitch ?? 0, rot?.roll ?? 0);
        const rings: number[][] = [];
        for (let i = 0; i <= majorSegs; i++) {
            const u = (i / majorSegs) * arc;
            const cu = Math.cos(u), su = Math.sin(u);
            const row: number[] = [];
            for (let j = 0; j <= minorSegs; j++) {
                const v = (j / minorSegs) * Math.PI * 2;
                const cv = Math.cos(v), sv = Math.sin(v);
                const r = majorR + minorR * cv;
                const p = xform.pt([r * cu, minorR * sv, r * su]);
                const n = xform.dir([cv * cu, sv, cv * su]);
                row.push(this.pushVertex(p, n, mat));
            }
            rings.push(row);
        }
        for (let i = 0; i < majorSegs; i++) {
            for (let j = 0; j < minorSegs; j++) {
                this.addQuad(rings[i]![j]!, rings[i + 1]![j]!, rings[i + 1]![j + 1]!, rings[i]![j + 1]!);
            }
        }
        return this;
    }

    /** Merge an existing PropMeshData (such as a loaded GLB) with optional local offset & scale. */
    addMesh(data: PropMeshData, offset: Vec3 = [0, 0, 0], scale: number | Vec3 = 1): this {
        const sx = typeof scale === 'number' ? scale : scale[0];
        const sy = typeof scale === 'number' ? scale : scale[1];
        const sz = typeof scale === 'number' ? scale : scale[2];
        const base = this.vertexCount();
        const vCount = data.vertices.length / PROP_VERTEX_FLOATS;
        for (let i = 0; i < vCount; i++) {
            const o = i * PROP_VERTEX_FLOATS;
            this.verts.push(
                data.vertices[o]! * sx + offset[0],
                data.vertices[o + 1]! * sy + offset[1],
                data.vertices[o + 2]! * sz + offset[2],
                data.vertices[o + 3]!, data.vertices[o + 4]!, data.vertices[o + 5]!,
                data.vertices[o + 6]!, data.vertices[o + 7]!, data.vertices[o + 8]!, data.vertices[o + 9]!,
                data.vertices[o + 10]!, data.vertices[o + 11]!, data.vertices[o + 12]!, data.vertices[o + 13]!,
            );
        }
        for (let i = 0; i < data.indices.length; i++) {
            this.idxs.push(base + data.indices[i]!);
        }
        return this;
    }

    build(): PropMeshData {
        return {
            vertices: new Float32Array(this.verts),
            indices: new Uint32Array(this.idxs),
        };
    }
}

function makeLocalTransform(center: Vec3, yaw: number, pitch: number, roll: number) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const cr = Math.cos(roll), sr = Math.sin(roll);
    const rot = (v: Vec3): Vec3 => {
        // Roll (Z), Pitch (X), Yaw (Y)
        const x1 = v[0] * cr - v[1] * sr;
        const y1 = v[0] * sr + v[1] * cr;
        const z1 = v[2];
        const x2 = x1;
        const y2 = y1 * cp - z1 * sp;
        const z2 = y1 * sp + z1 * cp;
        return [x2 * cy + z2 * sy, y2, -x2 * sy + z2 * cy];
    };
    return {
        pt: (v: Vec3): Vec3 => {
            const r = rot(v);
            return [center[0] + r[0], center[1] + r[1], center[2] + r[2]];
        },
        dir: (v: Vec3): Vec3 => rot(v),
    };
}

/**
 * Compute a planetary position offset from a ground anchor along its local tangent frame
 * (`east`, `up`, `north` in metres), curving cleanly around the sphere.
 */
export function offsetOnPlanet(anchor: Vec3, eastM: number, upM: number, northM: number): Vec3 {
    const [east, , north] = planetTangentBasis(anchor);
    const r = Math.hypot(anchor[0], anchor[1], anchor[2]);
    const p: Vec3 = [
        anchor[0] + east[0] * eastM + north[0] * northM,
        anchor[1] + east[1] * eastM + north[1] * northM,
        anchor[2] + east[2] * eastM + north[2] * northM,
    ];
    const pr = Math.hypot(p[0], p[1], p[2]) || 1;
    const targetR = r + upM;
    return [(p[0] / pr) * targetR, (p[1] / pr) * targetR, (p[2] / pr) * targetR];
}

/**
 * Compute a planetary position relative to `anchor` along the horizontal direction of `ahead`
 * (`forwardM` in front of the viewer, `rightM` to their right, `upM` radially above/below anchor).
 */
export function offsetAhead(anchor: Vec3, ahead: Vec3, forwardM: number, rightM: number, upM: number): Vec3 {
    const r = Math.hypot(anchor[0], anchor[1], anchor[2]) || 1;
    const up: Vec3 = [anchor[0] / r, anchor[1] / r, anchor[2] / r];
    const d = ahead[0] * up[0] + ahead[1] * up[1] + ahead[2] * up[2];
    const fx = ahead[0] - up[0] * d, fy = ahead[1] - up[1] * d, fz = ahead[2] - up[2] * d;
    const fl = Math.hypot(fx, fy, fz) || 1;
    const fwd: Vec3 = [fx / fl, fy / fl, fz / fl];
    // Right = fwd x up
    const right: Vec3 = [
        fwd[1] * up[2] - fwd[2] * up[1],
        fwd[2] * up[0] - fwd[0] * up[2],
        fwd[0] * up[1] - fwd[1] * up[0],
    ];
    const p: Vec3 = [
        anchor[0] + fwd[0] * forwardM + right[0] * rightM,
        anchor[1] + fwd[1] * forwardM + right[1] * rightM,
        anchor[2] + fwd[2] * forwardM + right[2] * rightM,
    ];
    const pr = Math.hypot(p[0], p[1], p[2]) || 1;
    const targetR = r + upM;
    return [(p[0] / pr) * targetR, (p[1] / pr) * targetR, (p[2] / pr) * targetR];
}

/**
 * Minimal zero-dependency binary GLB (glTF 2.0) mesh loader for Tornus's `/api/tornus/assets/files/...` bridge.
 * Reads POSITION, NORMAL, indices, and baseColorFactor/roughnessFactor/metallicFactor/emissiveFactor.
 */
export async function loadGLB(url: string, fallbackMat?: Partial<PropMaterial>): Promise<PropMeshData> {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Failed to fetch GLB (${resp.status}): ${url}`);
    const buf = await resp.arrayBuffer();
    const dv = new DataView(buf);
    if (dv.getUint32(0, true) !== 0x46546c67) throw new Error(`Not a binary GLB file: ${url}`);

    let offset = 12;
    let jsonChunk: Record<string, unknown> | null = null;
    let binChunk: ArrayBuffer | null = null;
    while (offset + 8 <= buf.byteLength) {
        const chunkLen = dv.getUint32(offset, true);
        const chunkType = dv.getUint32(offset + 4, true);
        const start = offset + 8;
        if (chunkType === 0x4e4f534a) {
            jsonChunk = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, start, chunkLen)));
        } else if (chunkType === 0x004e4942) {
            binChunk = buf.slice(start, start + chunkLen);
        }
        offset = start + chunkLen;
    }
    if (!jsonChunk || !binChunk) throw new Error(`Incomplete GLB chunks in ${url}`);

    const accessors = (jsonChunk.accessors as Array<Record<string, unknown>>) ?? [];
    const bufferViews = (jsonChunk.bufferViews as Array<Record<string, unknown>>) ?? [];
    const meshes = (jsonChunk.meshes as Array<Record<string, unknown>>) ?? [];
    const materials = (jsonChunk.materials as Array<Record<string, unknown>>) ?? [];

    const readAccessor = (accIdx: number): { data: Float32Array | Uint32Array | Uint16Array; count: number; comps: number } => {
        const acc = accessors[accIdx]!;
        const bv = bufferViews[acc.bufferView as number]!;
        const byteOffset = ((bv.byteOffset as number) ?? 0) + ((acc.byteOffset as number) ?? 0);
        const count = acc.count as number;
        const typeStr = acc.type as string;
        const comps = typeStr === 'SCALAR' ? 1 : typeStr === 'VEC2' ? 2 : typeStr === 'VEC3' ? 3 : 4;
        const compType = acc.componentType as number;
        if (compType === 5126) return { data: new Float32Array(binChunk, byteOffset, count * comps), count, comps };
        if (compType === 5125) return { data: new Uint32Array(binChunk, byteOffset, count * comps), count, comps };
        if (compType === 5123) return { data: new Uint16Array(binChunk, byteOffset, count * comps), count, comps };
        return { data: new Float32Array(count * comps), count, comps };
    };

    const mb = new MeshBuilder();
    for (const mesh of meshes) {
        const prims = (mesh.primitives as Array<Record<string, unknown>>) ?? [];
        for (const prim of prims) {
            const attrs = (prim.attributes as Record<string, number>) ?? {};
            if (attrs.POSITION === undefined) continue;
            const pos = readAccessor(attrs.POSITION);
            const norm = attrs.NORMAL !== undefined ? readAccessor(attrs.NORMAL) : null;
            const matDef = prim.material !== undefined ? materials[prim.material as number] : undefined;
            const pbr = (matDef?.pbrMetallicRoughness as Record<string, unknown>) ?? {};
            const baseCol = (pbr.baseColorFactor as number[] | undefined) ?? [0.75, 0.75, 0.75, 1];
            const mat: PropMaterial = {
                color: fallbackMat?.color ?? [baseCol[0]!, baseCol[1]!, baseCol[2]!],
                roughness: fallbackMat?.roughness ?? (pbr.roughnessFactor as number | undefined) ?? 0.65,
                metallic: fallbackMat?.metallic ?? (pbr.metallicFactor as number | undefined) ?? 0.0,
                emissive: fallbackMat?.emissive ?? ((matDef?.emissiveFactor as [number, number, number] | undefined) ?? [0, 0, 0]),
            };
            const baseIdx = mb.vertexCount();
            for (let i = 0; i < pos.count; i++) {
                const px = pos.data[i * 3]!, py = pos.data[i * 3 + 1]!, pz = pos.data[i * 3 + 2]!;
                const nx = norm ? norm.data[i * 3]! : 0;
                const ny = norm ? norm.data[i * 3 + 1]! : 1;
                const nz = norm ? norm.data[i * 3 + 2]! : 0;
                mb.pushVertex([px, py, pz], [nx, ny, nz], mat);
            }
            if (prim.indices !== undefined) {
                const idx = readAccessor(prim.indices as number);
                for (let i = 0; i + 2 < idx.data.length; i += 3) {
                    mb.addTri(baseIdx + idx.data[i]!, baseIdx + idx.data[i + 1]!, baseIdx + idx.data[i + 2]!);
                }
            } else {
                for (let i = 0; i + 2 < pos.count; i += 3) {
                    mb.addTri(baseIdx + i, baseIdx + i + 1, baseIdx + i + 2);
                }
            }
        }
    }
    return mb.build();
}
