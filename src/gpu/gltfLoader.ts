/**
 * WHY: zero-dependency WebGPU glTF 2.0 (`.gltf` & `.glb`) loader that streams real CC0 photogrammetry
 * 3D models (with `.bin` geometry + baseColor/normal/ARM PBR textures) directly from Tornus's
 * Layer-1 Asset Bridge (`/api/tornus/assets/files/...`), composes full node transforms, normalizes
 * ground-bottom alignment, generates Mikkt-style tangent frames, and uploads ready-to-instance GPU buffers.
 */
import type { Gpu } from './device.ts';
import { uploadMipmapped2D } from './pbrAssets.ts';

/** 12 floats (48 bytes) per vertex: pos(3), normal(3), uv(2), tangent(4). */
export const INSTANCED_VERTEX_FLOATS = 12;
export const INSTANCED_VERTEX_BYTES = INSTANCED_VERTEX_FLOATS * 4;

export interface GpuMaterialTextures {
    readonly albedoTex: GPUTexture;
    readonly albedoView: GPUTextureView;
    readonly normalTex: GPUTexture;
    readonly normalView: GPUTextureView;
    readonly armTex: GPUTexture;
    readonly armView: GPUTextureView;
    readonly baseColor: readonly [number, number, number, number];
    readonly roughnessFactor: number;
    readonly metallicFactor: number;
    readonly alphaCutoff: number; // > 0 enables alpha-cutout discard (foliage cards, sails, ferns!)
    readonly windStrength: number; // > 0 enables vertex breeze sway
    readonly doubleSided: boolean;
}

export interface GpuMeshPrimitive {
    readonly vbuf: GPUBuffer;
    readonly ibuf: GPUBuffer;
    readonly indexCount: number;
    readonly material: GpuMaterialTextures;
}

export interface LoadedGltfModel {
    readonly id: string;
    readonly primitives: readonly GpuMeshPrimitive[];
    readonly boundsSize: readonly [number, number, number];
    readonly baseScale: number;
    destroy(): void;
}

type Mat4 = Float64Array;

function mat4Identity(): Mat4 {
    const m = new Float64Array(16);
    m[0] = m[5] = m[10] = m[15] = 1;
    return m;
}

function mat4Mul(a: Mat4, b: Mat4): Mat4 {
    const o = new Float64Array(16);
    for (let c = 0; c < 4; c++) {
        for (let r = 0; r < 4; r++) {
            o[c * 4 + r] =
                a[0 * 4 + r]! * b[c * 4 + 0]! +
                a[1 * 4 + r]! * b[c * 4 + 1]! +
                a[2 * 4 + r]! * b[c * 4 + 2]! +
                a[3 * 4 + r]! * b[c * 4 + 3]!;
        }
    }
    return o;
}

function mat4FromTRS(t?: number[], q?: number[], s?: number[]): Mat4 {
    const [tx, ty, tz] = t ?? [0, 0, 0];
    const [qx, qy, qz, qw] = q ?? [0, 0, 0, 1];
    const [sx, sy, sz] = s ?? [1, 1, 1];
    const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
    const xx = qx * x2, xy = qx * y2, xz = qx * z2;
    const yy = qy * y2, yz = qy * z2, zz = qz * z2;
    const wx = qw * x2, wy = qw * y2, wz = qw * z2;
    const m = new Float64Array(16);
    m[0] = (1 - (yy + zz)) * sx; m[1] = (xy + wz) * sx; m[2] = (xz - wy) * sx; m[3] = 0;
    m[4] = (xy - wz) * sy; m[5] = (1 - (xx + zz)) * sy; m[6] = (yz + wx) * sy; m[7] = 0;
    m[8] = (xz + wy) * sz; m[9] = (yz - wx) * sz; m[10] = (1 - (xx + yy)) * sz; m[11] = 0;
    m[12] = tx; m[13] = ty; m[14] = tz; m[15] = 1;
    return m;
}

function transformPoint(m: Mat4, x: number, y: number, z: number): [number, number, number] {
    return [
        m[0]! * x + m[4]! * y + m[8]! * z + m[12]!,
        m[1]! * x + m[5]! * y + m[9]! * z + m[13]!,
        m[2]! * x + m[6]! * y + m[10]! * z + m[14]!,
    ];
}

function transformDir(m: Mat4, x: number, y: number, z: number): [number, number, number] {
    const nx = m[0]! * x + m[4]! * y + m[8]! * z;
    const ny = m[1]! * x + m[5]! * y + m[9]! * z;
    const nz = m[2]! * x + m[6]! * y + m[10]! * z;
    const l = Math.hypot(nx, ny, nz) || 1;
    return [nx / l, ny / l, nz / l];
}

function makeSolidTexture(device: GPUDevice, format: GPUTextureFormat, rgba: readonly [number, number, number, number], label: string): GPUTexture {
    const tex = device.createTexture({
        label,
        size: [1, 1],
        format,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: tex }, new Uint8Array(rgba), { bytesPerRow: 4 }, [1, 1]);
    return tex;
}

/** Build a ready-to-instance GPU primitive from raw interleaved Float32Array (12 floats/vert) + Uint32Array indices. */
export function uploadInstancedPrimitive(
    gpu: Gpu,
    vertices: Float32Array,
    indices: Uint32Array,
    material: GpuMaterialTextures,
    label: string,
): GpuMeshPrimitive {
    const { device } = gpu;
    const vbuf = device.createBuffer({
        label: `${label}-vb`,
        size: Math.max(48, vertices.byteLength),
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(vbuf, 0, vertices.buffer, vertices.byteOffset, vertices.byteLength);
    const ibuf = device.createBuffer({
        label: `${label}-ib`,
        size: Math.max(12, indices.byteLength),
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(ibuf, 0, indices.buffer, indices.byteOffset, indices.byteLength);
    return { vbuf, ibuf, indexCount: indices.length, material };
}

/** Compute smooth per-vertex tangent frame from positions, normals, UVs, and triangle indices. */
export function computeTangents(
    positions: Float32Array,
    normals: Float32Array,
    uvs: Float32Array,
    indices: Uint32Array,
): Float32Array {
    const vCount = positions.length / 3;
    const tan1 = new Float32Array(vCount * 3);
    const tan2 = new Float32Array(vCount * 3);

    for (let i = 0; i < indices.length; i += 3) {
        const i0 = indices[i]!, i1 = indices[i + 1]!, i2 = indices[i + 2]!;
        const x1 = positions[i1 * 3]! - positions[i0 * 3]!;
        const y1 = positions[i1 * 3 + 1]! - positions[i0 * 3 + 1]!;
        const z1 = positions[i1 * 3 + 2]! - positions[i0 * 3 + 2]!;
        const x2 = positions[i2 * 3]! - positions[i0 * 3]!;
        const y2 = positions[i2 * 3 + 1]! - positions[i0 * 3 + 1]!;
        const z2 = positions[i2 * 3 + 2]! - positions[i0 * 3 + 2]!;

        const s1 = uvs[i1 * 2]! - uvs[i0 * 2]!;
        const t1 = uvs[i1 * 2 + 1]! - uvs[i0 * 2 + 1]!;
        const s2 = uvs[i2 * 2]! - uvs[i0 * 2]!;
        const t2 = uvs[i2 * 2 + 1]! - uvs[i0 * 2 + 1]!;

        const det = s1 * t2 - s2 * t1;
        if (Math.abs(det) < 1e-8) continue;
        const r = 1.0 / det;
        const sx = (t2 * x1 - t1 * x2) * r;
        const sy = (t2 * y1 - t1 * y2) * r;
        const sz = (t2 * z1 - t1 * z2) * r;
        const tx = (s1 * x2 - s2 * x1) * r;
        const ty = (s1 * y2 - s2 * y1) * r;
        const tz = (s1 * z2 - s2 * z1) * r;

        for (const idx of [i0, i1, i2]) {
            tan1[idx * 3]! += sx; tan1[idx * 3 + 1]! += sy; tan1[idx * 3 + 2]! += sz;
            tan2[idx * 3]! += tx; tan2[idx * 3 + 1]! += ty; tan2[idx * 3 + 2]! += tz;
        }
    }

    const out = new Float32Array(vCount * 4);
    for (let i = 0; i < vCount; i++) {
        const nx = normals[i * 3]!, ny = normals[i * 3 + 1]!, nz = normals[i * 3 + 2]!;
        let tx = tan1[i * 3]!, ty = tan1[i * 3 + 1]!, tz = tan1[i * 3 + 2]!;
        const d = nx * tx + ny * ty + nz * tz;
        tx -= nx * d; ty -= ny * d; tz -= nz * d;
        const l = Math.hypot(tx, ty, tz);
        if (l > 1e-5) {
            tx /= l; ty /= l; tz /= l;
            const cx = ny * tz - nz * ty;
            const cy = nz * tx - nx * tz;
            const cz = nx * ty - ny * tx;
            const w = (cx * tan2[i * 3]! + cy * tan2[i * 3 + 1]! + cz * tan2[i * 3 + 2]!) < 0 ? -1 : 1;
            out[i * 4] = tx; out[i * 4 + 1] = ty; out[i * 4 + 2] = tz; out[i * 4 + 3] = w;
        } else {
            // Fallback orthogonal tangent
            const ax = Math.abs(ny) > 0.9 ? 1 : 0;
            const ay = Math.abs(ny) > 0.9 ? 0 : 1;
            const cx = ay * nz;
            const cy = -ax * nz;
            const cz = ax * ny - ay * nx;
            const cl = Math.hypot(cx, cy, cz) || 1;
            out[i * 4] = cx / cl; out[i * 4 + 1] = cy / cl; out[i * 4 + 2] = cz / cl; out[i * 4 + 3] = 1;
        }
    }
    return out;
}

const COMP_BYTES: Record<number, number> = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const TYPE_COUNT: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

/**
 * Load a real `.gltf` (or `.glb`) 3D PBR model from a same-origin URL (such as Tornus's
 * `/api/tornus/assets/files/polyhaven/model/...`), bake scene transforms, center XZ & rest Y=0
 * on the ground, and upload ready-to-instance GPU mesh & PBR texture primitives.
 */
export async function loadGltfModel(
    gpu: Gpu,
    id: string,
    url: string,
    opts: { targetHeightM?: number; windStrength?: number; textureSize?: number } = {},
): Promise<LoadedGltfModel> {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`glTF fetch failed (${resp.status}) for ${url}`);
    const baseDir = url.slice(0, url.lastIndexOf('/') + 1);

    let gltf: any;
    let glbBin: Uint8Array | null = null;

    if (url.toLowerCase().endsWith('.glb')) {
        const ab = await resp.arrayBuffer();
        const dv = new DataView(ab);
        if (dv.getUint32(0, true) !== 0x46546c67) throw new Error('Invalid GLB header');
        let off = 12;
        while (off + 8 <= ab.byteLength) {
            const len = dv.getUint32(off, true);
            const type = dv.getUint32(off + 4, true);
            off += 8;
            if (type === 0x4e4f534a) {
                gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, off, len)));
            } else if (type === 0x004e4942) {
                glbBin = new Uint8Array(ab, off, len);
            }
            off += len;
        }
    } else {
        gltf = await resp.json();
    }

    // 1) Fetch binary buffers in parallel
    const buffers: Uint8Array[] = await Promise.all(
        (gltf.buffers ?? []).map(async (b: { uri?: string }, idx: number) => {
            if (!b.uri && idx === 0 && glbBin) return glbBin;
            const bUrl = b.uri!.startsWith('data:') ? b.uri! : `${baseDir}${b.uri}`;
            const r = await fetch(bUrl);
            if (!r.ok) throw new Error(`glTF buffer fetch failed (${r.status}) for ${bUrl}`);
            return new Uint8Array(await r.arrayBuffer());
        }),
    );

    const readAccessor = (accIdx: number): Float32Array | Uint32Array => {
        const acc = gltf.accessors[accIdx];
        const bv = gltf.bufferViews[acc.bufferView];
        const buf = buffers[bv.buffer]!;
        const compBytes = COMP_BYTES[acc.componentType] ?? 4;
        const comps = TYPE_COUNT[acc.type] ?? 1;
        const count: number = acc.count;
        const baseOff = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
        const stride = bv.byteStride && bv.byteStride > 0 ? bv.byteStride : compBytes * comps;
        const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);

        if (acc.componentType === 5126) {
            const out = new Float32Array(count * comps);
            for (let i = 0; i < count; i++) {
                const p = baseOff + i * stride;
                for (let c = 0; c < comps; c++) out[i * comps + c] = dv.getFloat32(p + c * 4, true);
            }
            return out;
        }
        const out = new Uint32Array(count * comps);
        for (let i = 0; i < count; i++) {
            const p = baseOff + i * stride;
            for (let c = 0; c < comps; c++) {
                const o = p + c * compBytes;
                if (acc.componentType === 5121) out[i * comps + c] = dv.getUint8(o);
                else if (acc.componentType === 5123) out[i * comps + c] = dv.getUint16(o, true);
                else if (acc.componentType === 5125) out[i * comps + c] = dv.getUint32(o, true);
                else if (acc.componentType === 5122) out[i * comps + c] = dv.getInt16(o, true);
                else out[i * comps + c] = dv.getInt8(o);
            }
        }
        return out;
    };

    // 2) Decode image bitmaps referenced by materials
    const texSize = opts.textureSize ?? 512;
    const loadedBitmaps = new Map<number, ImageBitmap>();
    await Promise.all(
        (gltf.images ?? []).map(async (img: { uri?: string; bufferView?: number; mimeType?: string }, idx: number) => {
            try {
                let blob: Blob;
                if (img.uri) {
                    const iUrl = img.uri.startsWith('data:') ? img.uri : `${baseDir}${img.uri}`;
                    const r = await fetch(iUrl);
                    if (!r.ok) return;
                    blob = await r.blob();
                } else if (typeof img.bufferView === 'number') {
                    const bv = gltf.bufferViews[img.bufferView];
                    const buf = buffers[bv.buffer]!;
                    const slice = buf.slice(bv.byteOffset ?? 0, (bv.byteOffset ?? 0) + bv.byteLength);
                    blob = new Blob([slice], { type: img.mimeType || 'image/jpeg' });
                } else {
                    return;
                }
                loadedBitmaps.set(idx, await createImageBitmap(blob));
            } catch {
                // Keep neutral fallback
            }
        }),
    );

    const { device } = gpu;
    const ownedTextures: GPUTexture[] = [];
    const textureCache = new Map<string, GPUTexture>();

    const getTextureFromIndex = (texIdx: number | undefined, format: GPUTextureFormat, fallbackRgba: readonly [number, number, number, number], tag: string): GPUTexture => {
        const key = `${texIdx ?? 'none'}:${format}`;
        const existing = textureCache.get(key);
        if (existing) return existing;
        let tex: GPUTexture;
        if (typeof texIdx === 'number' && gltf.textures?.[texIdx]) {
            const imgIdx: number | undefined = gltf.textures[texIdx].source;
            const bmp = typeof imgIdx === 'number' ? loadedBitmaps.get(imgIdx) : undefined;
            if (bmp) {
                tex = uploadMipmapped2D(device, bmp, format, texSize, `${id}-${tag}-${texIdx}`);
            } else {
                tex = makeSolidTexture(device, format, fallbackRgba, `${id}-${tag}-fb`);
            }
        } else {
            tex = makeSolidTexture(device, format, fallbackRgba, `${id}-${tag}-fb`);
        }
        ownedTextures.push(tex);
        textureCache.set(key, tex);
        return tex;
    };

    const materials: GpuMaterialTextures[] = (gltf.materials ?? [{}]).map((m: any, mIdx: number) => {
        const pbr = m?.pbrMetallicRoughness ?? {};
        const albedoTex = getTextureFromIndex(pbr.baseColorTexture?.index, 'rgba8unorm-srgb', [220, 220, 220, 255], `albedo-${mIdx}`);
        const normalTex = getTextureFromIndex(m?.normalTexture?.index, 'rgba8unorm', [128, 128, 255, 255], `normal-${mIdx}`);
        const armTex = getTextureFromIndex(pbr.metallicRoughnessTexture?.index ?? m?.occlusionTexture?.index, 'rgba8unorm', [255, 200, 0, 255], `arm-${mIdx}`);
        const bc = Array.isArray(pbr.baseColorFactor) ? pbr.baseColorFactor : [1, 1, 1, 1];
        const alphaMode = String(m?.alphaMode ?? 'OPAQUE').toUpperCase();
        return {
            albedoTex,
            albedoView: albedoTex.createView(),
            normalTex,
            normalView: normalTex.createView(),
            armTex,
            armView: armTex.createView(),
            baseColor: [bc[0] ?? 1, bc[1] ?? 1, bc[2] ?? 1, bc[3] ?? 1],
            roughnessFactor: typeof pbr.roughnessFactor === 'number' ? pbr.roughnessFactor : 1.0,
            metallicFactor: typeof pbr.metallicFactor === 'number' ? pbr.metallicFactor : 0.0,
            alphaCutoff: alphaMode === 'MASK' ? (typeof m?.alphaCutoff === 'number' ? m.alphaCutoff : 0.45) : 0.0,
            windStrength: opts.windStrength ?? 0.0,
            doubleSided: Boolean(m?.doubleSided) || alphaMode === 'MASK',
        };
    });
    for (const bmp of loadedBitmaps.values()) bmp.close();

    // 3) Traverse scene hierarchy and collect transformed mesh primitives grouped by material
    interface RawPrim {
        matIdx: number;
        positions: number[];
        normals: number[];
        uvs: number[];
        indices: number[];
    }
    const grouped = new Map<number, RawPrim>();
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

    const visitNode = (nodeIdx: number, parentM: Mat4) => {
        const node = gltf.nodes?.[nodeIdx];
        if (!node) return;
        const localM = Array.isArray(node.matrix)
            ? new Float64Array(node.matrix)
            : mat4FromTRS(node.translation, node.rotation, node.scale);
        const worldM = mat4Mul(parentM, localM);

        if (typeof node.mesh === 'number' && gltf.meshes?.[node.mesh]) {
            const mesh = gltf.meshes[node.mesh];
            for (const prim of mesh.primitives ?? []) {
                if (prim.mode !== undefined && prim.mode !== 4) continue; // triangles only
                const posAcc = prim.attributes?.POSITION;
                if (typeof posAcc !== 'number') continue;
                const rawPos = readAccessor(posAcc) as Float32Array;
                const vCount = rawPos.length / 3;
                const rawNorm = typeof prim.attributes?.NORMAL === 'number'
                    ? (readAccessor(prim.attributes.NORMAL) as Float32Array)
                    : null;
                const rawUv = typeof prim.attributes?.TEXCOORD_0 === 'number'
                    ? (readAccessor(prim.attributes.TEXCOORD_0) as Float32Array)
                    : null;
                const rawIdx = typeof prim.indices === 'number'
                    ? (readAccessor(prim.indices) as Uint32Array)
                    : Uint32Array.from({ length: vCount }, (_, k) => k);

                const matIdx = typeof prim.material === 'number' && materials[prim.material] ? prim.material : 0;
                let bucket = grouped.get(matIdx);
                if (!bucket) {
                    bucket = { matIdx, positions: [], normals: [], uvs: [], indices: [] };
                    grouped.set(matIdx, bucket);
                }
                const baseV = bucket.positions.length / 3;
                for (let k = 0; k < vCount; k++) {
                    const [wx, wy, wz] = transformPoint(worldM, rawPos[k * 3]!, rawPos[k * 3 + 1]!, rawPos[k * 3 + 2]!);
                    bucket.positions.push(wx, wy, wz);
                    if (wx < minX) minX = wx; if (wx > maxX) maxX = wx;
                    if (wy < minY) minY = wy; if (wy > maxY) maxY = wy;
                    if (wz < minZ) minZ = wz; if (wz > maxZ) maxZ = wz;

                    if (rawNorm) {
                        const [nx, ny, nz] = transformDir(worldM, rawNorm[k * 3]!, rawNorm[k * 3 + 1]!, rawNorm[k * 3 + 2]!);
                        bucket.normals.push(nx, ny, nz);
                    } else {
                        bucket.normals.push(0, 1, 0);
                    }
                    if (rawUv) {
                        bucket.uvs.push(rawUv[k * 2]!, rawUv[k * 2 + 1]!);
                    } else {
                        bucket.uvs.push(0, 0);
                    }
                }
                for (let k = 0; k < rawIdx.length; k++) {
                    bucket.indices.push(baseV + rawIdx[k]!);
                }
            }
        }
        for (const childIdx of node.children ?? []) {
            visitNode(childIdx, worldM);
        }
    };

    const scene = gltf.scenes?.[gltf.scene ?? 0];
    const rootNodes: number[] = scene?.nodes ?? (gltf.nodes?.length ? [0] : []);
    for (const rn of rootNodes) visitNode(rn, mat4Identity());

    const cx = Number.isFinite(minX) ? 0.5 * (minX + maxX) : 0;
    const cz = Number.isFinite(minZ) ? 0.5 * (minZ + maxZ) : 0;
    const bottomY = Number.isFinite(minY) ? minY : 0;
    const rawH = Math.max(0.01, maxY - minY);
    const scale = opts.targetHeightM ? opts.targetHeightM / rawH : 1.0;

    // 4) Normalize bottom-center origin, compute tangents, and upload GPU buffers per material
    const primitives: GpuMeshPrimitive[] = [];
    for (const bucket of grouped.values()) {
        const vCount = bucket.positions.length / 3;
        const pos = new Float32Array(vCount * 3);
        for (let i = 0; i < vCount; i++) {
            pos[i * 3]     = (bucket.positions[i * 3]! - cx) * scale;
            pos[i * 3 + 1] = (bucket.positions[i * 3 + 1]! - bottomY) * scale;
            pos[i * 3 + 2] = (bucket.positions[i * 3 + 2]! - cz) * scale;
        }
        const norm = new Float32Array(bucket.normals);
        const uv = new Float32Array(bucket.uvs);
        const idx = new Uint32Array(bucket.indices);
        const tan = computeTangents(pos, norm, uv, idx);

        const interleaved = new Float32Array(vCount * INSTANCED_VERTEX_FLOATS);
        for (let i = 0; i < vCount; i++) {
            const o = i * INSTANCED_VERTEX_FLOATS;
            interleaved[o]      = pos[i * 3]!;
            interleaved[o + 1]  = pos[i * 3 + 1]!;
            interleaved[o + 2]  = pos[i * 3 + 2]!;
            interleaved[o + 3]  = norm[i * 3]!;
            interleaved[o + 4]  = norm[i * 3 + 1]!;
            interleaved[o + 5]  = norm[i * 3 + 2]!;
            interleaved[o + 6]  = uv[i * 2]!;
            interleaved[o + 7]  = uv[i * 2 + 1]!;
            interleaved[o + 8]  = tan[i * 4]!;
            interleaved[o + 9]  = tan[i * 4 + 1]!;
            interleaved[o + 10] = tan[i * 4 + 2]!;
            interleaved[o + 11] = tan[i * 4 + 3]!;
        }
        primitives.push(uploadInstancedPrimitive(gpu, interleaved, idx, materials[bucket.matIdx]!, `${id}-m${bucket.matIdx}`));
    }

    return {
        id,
        primitives,
        boundsSize: [(maxX - minX) * scale, rawH * scale, (maxZ - minZ) * scale],
        baseScale: scale,
        destroy() {
            for (const p of primitives) {
                p.vbuf.destroy();
                p.ibuf.destroy();
            }
            for (const t of ownedTextures) t.destroy();
        },
    };
}
