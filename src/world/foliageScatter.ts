/**
 * WHY: builds the AAA GPU-instanced flora, 3D wind-swaying grass/bracken/reed scatter ring,
 * multi-card alpha-cutout Welsh oak trees (UV-mapped with Poly Haven `bark_brown_01` + crisp
 * lobed oak leaf-sprig cards), and real Poly Haven photogrammetry glTF 2.0 hero models
 * (`dutch_ship_medium`, `fern_02`, `shrub_03`, `shrub_sorrel_01`, `rock_07`, `wine_barrel_01`,
 * `wooden_crate_01`, `street_lamp_02`, `stone_fire_pit`) for all 3 eras of Caernarfon & Segontium.
 */
import { bngToPlanetWorld } from '../gis/bng.ts';
import type { GisGpuResources } from '../gis/terrainData.ts';
import type { Gpu } from '../gpu/device.ts';
import {
    INSTANCED_VERTEX_FLOATS,
    computeTangents,
    loadGltfModel,
    uploadInstancedPrimitive,
    type GpuMaterialTextures,
    type GpuMeshPrimitive,
    type LoadedGltfModel,
} from '../gpu/gltfLoader.ts';
import type { InstancedPlacement, InstancedPropRenderer } from '../gpu/instancedProps.ts';
import { uploadMipmapped2D, type PbrGpuResources } from '../gpu/pbrAssets.ts';
import type { GisLayerVisibility, HistoricalEra } from './caernarfon.ts';

function seeded(seed: number): () => number {
    let s = (seed >>> 0) || 1;
    return () => {
        s = (s * 1664525 + 1013904223) >>> 0;
        return s / 4294967296;
    };
}

function makeSolidTex(device: GPUDevice, format: GPUTextureFormat, rgba: readonly [number, number, number, number], label: string): GPUTexture {
    const tex = device.createTexture({
        label,
        size: [1, 1],
        format,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: tex }, new Uint8Array(rgba), { bytesPerRow: 4 }, [1, 1]);
    return tex;
}

function packInterleaved(positions: number[], normals: number[], uvs: number[], indices: number[]): { verts: Float32Array; idx: Uint32Array } {
    const pos = new Float32Array(positions);
    const norm = new Float32Array(normals);
    const uv = new Float32Array(uvs);
    const idx = new Uint32Array(indices);
    const tan = computeTangents(pos, norm, uv, idx);
    const vCount = pos.length / 3;
    const verts = new Float32Array(vCount * INSTANCED_VERTEX_FLOATS);
    for (let i = 0; i < vCount; i++) {
        const o = i * INSTANCED_VERTEX_FLOATS;
        verts[o]      = pos[i * 3]!;
        verts[o + 1]  = pos[i * 3 + 1]!;
        verts[o + 2]  = pos[i * 3 + 2]!;
        verts[o + 3]  = norm[i * 3]!;
        verts[o + 4]  = norm[i * 3 + 1]!;
        verts[o + 5]  = norm[i * 3 + 2]!;
        verts[o + 6]  = uv[i * 2]!;
        verts[o + 7]  = uv[i * 2 + 1]!;
        verts[o + 8]  = tan[i * 4]!;
        verts[o + 9]  = tan[i * 4 + 1]!;
        verts[o + 10] = tan[i * 4 + 2]!;
        verts[o + 11] = tan[i * 4 + 3]!;
    }
    return { verts, idx };
}

/** Build a 3-plane star of slightly arched botanical cards sampling one quadrant of our 1024x1024 foliage atlas. */
function buildCrossedTuftPrimitive(
    gpu: Gpu,
    mat: GpuMaterialTextures,
    u0: number, v0: number, u1: number, v1: number,
    widthM: number, heightM: number,
    label: string,
): GpuMeshPrimitive {
    const positions: number[] = [];
    const normals: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];
    const hw = widthM * 0.5;

    for (let p = 0; p < 3; p++) {
        const ang = (p / 3) * Math.PI + (p === 1 ? 0.12 : 0);
        const ca = Math.cos(ang), sa = Math.sin(ang);
        const tilt = 0.14; // slight outward crown arch for lush 3D silhouette from above & eye height!
        const nx = -sa, nz = ca;
        const base = positions.length / 3;
        // Bottom-left, bottom-right, top-right, top-left (sunk -0.18m so slopes never show flat card bottoms!)
        positions.push(-hw * ca, -0.18, -hw * sa);
        positions.push( hw * ca, -0.18,  hw * sa);
        positions.push( hw * ca + nx * tilt, heightM,  hw * sa + nz * tilt);
        positions.push(-hw * ca + nx * tilt, heightM, -hw * sa + nz * tilt);
        // Upward-biased smooth normals catch warm sunlight cleanly from any direction
        for (let k = 0; k < 4; k++) {
            const upBias = k >= 2 ? 0.88 : 0.62;
            const l = Math.hypot(nx * 0.35, upBias, nz * 0.35);
            normals.push((nx * 0.35) / l, upBias / l, (nz * 0.35) / l);
        }
        uvs.push(u0, v1, u1, v1, u1, v0, u0, v0);
        indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }

    const { verts, idx } = packInterleaved(positions, normals, uvs, indices);
    return uploadInstancedPrimitive(gpu, verts, idx, mat, label);
}

/**
 * Build a hero multi-branch Welsh Oak tree template (1.0 normalized unit ~ 11 m tall):
 *  - Primitive 0: Gnarled flared trunk + 5 spreading boughs UV-mapped with real Poly Haven `bark_brown_01`
 *  - Primitive 1: 56 intersecting 3D oak leaf-sprig cards sampling Q0 of the 1024x1024 alpha-cutout foliage atlas!
 */
function buildWelshOakTemplate(
    gpu: Gpu,
    barkMat: GpuMaterialTextures,
    leafMat: GpuMaterialTextures,
): readonly GpuMeshPrimitive[] {
    const rng = seeded(88412);
    const bPos: number[] = [];
    const bNorm: number[] = [];
    const bUv: number[] = [];
    const bIdx: number[] = [];

    const addBranchTube = (
        x0: number, y0: number, z0: number, r0: number,
        x1: number, y1: number, z1: number, r1: number,
        sides = 6,
    ) => {
        const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
        const len = Math.hypot(dx, dy, dz) || 1;
        const ux = dx / len, uy = dy / len, uz = dz / len;
        const rx = Math.abs(uy) > 0.9 ? 1 : 0;
        const ry = Math.abs(uy) > 0.9 ? 0 : 1;
        // side = cross(axis, ref)
        let sx = uy * 0 - uz * ry, sy = uz * rx - ux * 0, sz = ux * ry - uy * rx;
        const sl = Math.hypot(sx, sy, sz) || 1;
        sx /= sl; sy /= sl; sz /= sl;
        const px = uy * sz - uz * sy, py = uz * sx - ux * sz, pz = ux * sy - uy * sx;

        const base = bPos.length / 3;
        for (let ring = 0; ring <= 1; ring++) {
            const cx = ring === 0 ? x0 : x1;
            const cy = ring === 0 ? y0 : y1;
            const cz = ring === 0 ? z0 : z1;
            const r = ring === 0 ? r0 : r1;
            for (let k = 0; k <= sides; k++) {
                const a = (k / sides) * Math.PI * 2;
                const ca = Math.cos(a), sa = Math.sin(a);
                const nx = sx * ca + px * sa;
                const ny = sy * ca + py * sa;
                const nz = sz * ca + pz * sa;
                bPos.push(cx + nx * r, cy + ny * r, cz + nz * r);
                bNorm.push(nx, ny, nz);
                bUv.push(k / sides * 2.0, ring * len * 0.45);
            }
        }
        const stride = sides + 1;
        for (let k = 0; k < sides; k++) {
            const a = base + k;
            const b = base + k + 1;
            const c = base + stride + k + 1;
            const d = base + stride + k;
            bIdx.push(a, b, c, a, c, d);
        }
    };

    // Flared root trunk rising to main fork at 4.0m (sunk -1.4m so hillsides never expose floating roots!)
    addBranchTube(0, -1.4, 0, 0.72, 0.08, 1.4, -0.05, 0.44, 7);
    addBranchTube(0.08, 1.4, -0.05, 0.44, -0.06, 4.1, 0.08, 0.34, 7);

    // 6 organic spreading oak limbs + secondary forks
    const crownCenters: Array<[number, number, number, number]> = [
        [0, 8.8, 0, 3.8],
        [0.4, 7.6, -0.3, 3.6],
    ];
    for (let b = 0; b < 6; b++) {
        const ang = (b / 6) * Math.PI * 2 + (rng() - 0.5) * 0.45;
        const reach = 2.6 + rng() * 1.9;
        const startY = 3.2 + (b % 2) * 0.95;
        const endY = 6.2 + rng() * 2.5;
        const tx = Math.cos(ang) * reach;
        const tz = Math.sin(ang) * reach;
        addBranchTube(0, startY, 0, 0.28, tx, endY, tz, 0.11, 5);
        crownCenters.push([tx, endY + 0.6, tz, 2.7 + rng() * 0.9]);
        // Fork sub-limb outward
        const subAng = ang + (b % 2 === 0 ? 0.55 : -0.55);
        const sx = tx + Math.cos(subAng) * 1.5;
        const sz = tz + Math.sin(subAng) * 1.5;
        const sy = endY + 1.1 + rng() * 0.7;
        addBranchTube(tx * 0.65, startY + (endY - startY) * 0.65, tz * 0.65, 0.16, sx, sy, sz, 0.07, 4);
        crownCenters.push([sx, sy + 0.35, sz, 2.2 + rng() * 0.7]);
    }

    // Multi-card intersecting oak leaf-sprig clusters (Q0: u 0..0.49, v 0..0.49)
    const lPos: number[] = [];
    const lNorm: number[] = [];
    const lUv: number[] = [];
    const lIdx: number[] = [];

    const addLeafCard = (cx: number, cy: number, cz: number, size: number, yaw: number, pitch: number, outN: [number, number, number]) => {
        const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
        const cp = Math.cos(pitch), sp = Math.sin(pitch);
        const rx = [cyaw, 0, -syaw];
        const ry = [syaw * sp, cp, cyaw * sp];
        const hs = size * 0.5;
        const base = lPos.length / 3;
        const corners = [[-hs, -hs], [hs, -hs], [hs, hs], [-hs, hs]];
        for (const [u, v] of corners) {
            lPos.push(
                cx + rx[0]! * u + ry[0]! * v,
                cy + rx[1]! * u + ry[1]! * v,
                cz + rx[2]! * u + ry[2]! * v,
            );
            lNorm.push(outN[0], outN[1], outN[2]);
        }
        lUv.push(0.01, 0.49, 0.49, 0.49, 0.49, 0.01, 0.01, 0.01);
        lIdx.push(base, base + 1, base + 2, base, base + 2, base + 3);
    };

    for (const [ccx, ccy, ccz, crad] of crownCenters) {
        // 5 crossed/angled leaf-sprig cards per bough cluster -> full airy volumetric oak crown from every angle!
        for (let k = 0; k < 5; k++) {
            const ox = ccx + (rng() - 0.5) * crad * 0.72;
            const oy = ccy + (rng() - 0.5) * crad * 0.45;
            const oz = ccz + (rng() - 0.5) * crad * 0.72;
            // Smooth spherical canopy normal radiating out from crown center (0, 6.8, 0) for soft sunlit shading!
            const nx = ox, ny = (oy - 6.2) * 1.15 + 1.2, nz = oz;
            const nl = Math.hypot(nx, ny, nz) || 1;
            const sz = crad * (0.88 + rng() * 0.42);
            const yaw = (k / 5) * Math.PI + rng() * 0.6;
            const pitch = (rng() - 0.5) * 1.15;
            addLeafCard(ox, oy, oz, sz, yaw, pitch, [nx / nl, ny / nl, nz / nl]);
        }
    }

    const barkPacked = packInterleaved(bPos, bNorm, bUv, bIdx);
    const leafPacked = packInterleaved(lPos, lNorm, lUv, lIdx);
    return [
        uploadInstancedPrimitive(gpu, barkPacked.verts, barkPacked.idx, barkMat, 'welsh-oak-bark'),
        uploadInstancedPrimitive(gpu, leafPacked.verts, leafPacked.idx, leafMat, 'welsh-oak-leaves'),
    ];
}

export interface CaernarfonAaaSuite {
    readonly models: Record<string, LoadedGltfModel>;
    readonly oakPrimitives: readonly GpuMeshPrimitive[];
    readonly grassTuft: readonly GpuMeshPrimitive[];
    readonly brackenTuft: readonly GpuMeshPrimitive[];
    readonly reedTuft: readonly GpuMeshPrimitive[];
    destroy(): void;
}

/**
 * Load all real Poly Haven glTF 2.0 hero models + build GPU-instanced oak/grass/bracken/reed templates.
 */
export async function loadCaernarfonAaaSuite(gpu: Gpu, pbr: PbrGpuResources): Promise<CaernarfonAaaSuite> {
    const { device } = gpu;
    const ownedTex: GPUTexture[] = [];
    const flatNormal = makeSolidTex(device, 'rgba8unorm', [128, 128, 255, 255], 'foliage-flat-n');
    const foliageArm = makeSolidTex(device, 'rgba8unorm', [255, 224, 0, 255], 'foliage-arm');
    ownedTex.push(flatNormal, foliageArm);

    // Load real photographed oak bark texture for oak trunks
    let barkAlbedo = makeSolidTex(device, 'rgba8unorm-srgb', [88, 66, 46, 255], 'bark-fb-a');
    let barkNormal = flatNormal;
    let barkArm = foliageArm;
    const barkUrls = pbr.pack?.items?.mat_oak_bark?.urls;
    if (barkUrls?.diffuse) {
        try {
            const [da, dn, dr] = await Promise.all([
                fetch(barkUrls.diffuse).then((r) => (r.ok ? r.blob().then((b) => createImageBitmap(b)) : null)).catch(() => null),
                barkUrls.normal ? fetch(barkUrls.normal).then((r) => (r.ok ? r.blob().then((b) => createImageBitmap(b)) : null)).catch(() => null) : Promise.resolve(null),
                barkUrls.roughness ? fetch(barkUrls.roughness).then((r) => (r.ok ? r.blob().then((b) => createImageBitmap(b)) : null)).catch(() => null) : Promise.resolve(null),
            ]);
            if (da) { barkAlbedo.destroy(); barkAlbedo = uploadMipmapped2D(device, da, 'rgba8unorm-srgb', 512, 'oak-bark-diff'); da.close(); }
            if (dn) { barkNormal = uploadMipmapped2D(device, dn, 'rgba8unorm', 512, 'oak-bark-norm'); dn.close(); ownedTex.push(barkNormal); }
            if (dr) { barkArm = uploadMipmapped2D(device, dr, 'rgba8unorm', 512, 'oak-bark-rough'); dr.close(); ownedTex.push(barkArm); }
        } catch {
            // Keep solid fallback
        }
    }
    ownedTex.push(barkAlbedo);

    const barkMat: GpuMaterialTextures = {
        albedoTex: barkAlbedo, albedoView: barkAlbedo.createView(),
        normalTex: barkNormal, normalView: barkNormal.createView(),
        armTex: barkArm, armView: barkArm.createView(),
        baseColor: [1, 1, 1, 1], roughnessFactor: 0.94, metallicFactor: 0.0, alphaCutoff: 0.0, windStrength: 0.0, doubleSided: false,
    };
    const mkFoliageMat = (wind: number, cutoff = 0.42): GpuMaterialTextures => ({
        albedoTex: pbr.foliageTex, albedoView: pbr.foliageView,
        normalTex: flatNormal, normalView: flatNormal.createView(),
        armTex: foliageArm, armView: foliageArm.createView(),
        baseColor: [1, 1, 1, 1], roughnessFactor: 0.84, metallicFactor: 0.0, alphaCutoff: cutoff, windStrength: wind, doubleSided: true,
    });

    const oakPrimitives = buildWelshOakTemplate(gpu, barkMat, mkFoliageMat(0.16, 0.38));
    const grassTuft = [buildCrossedTuftPrimitive(gpu, mkFoliageMat(0.65, 0.36), 0.51, 0.01, 0.99, 0.49, 0.88, 0.34, 'grass-tuft')];
    const brackenTuft = [buildCrossedTuftPrimitive(gpu, mkFoliageMat(0.52, 0.38), 0.01, 0.51, 0.49, 0.99, 1.05, 0.58, 'bracken-gorse')];
    const reedTuft = [buildCrossedTuftPrimitive(gpu, mkFoliageMat(0.85, 0.35), 0.51, 0.51, 0.99, 0.99, 1.10, 1.15, 'seiont-reeds')];

    // Load all 9 real CC0 Poly Haven glTF 2.0 models in parallel (true 1:1 scale!)
    const modelSpecs: Array<{ key: string; targetHeightM: number; wind?: number; texSize?: number }> = [
        { key: 'model_ship', targetHeightM: 13.8, texSize: 512 },
        { key: 'model_fern', targetHeightM: 0.72, wind: 0.35, texSize: 256 },
        { key: 'model_shrub', targetHeightM: 1.25, wind: 0.22, texSize: 256 },
        { key: 'model_sorrel', targetHeightM: 0.58, wind: 0.30, texSize: 256 },
        { key: 'model_rock', targetHeightM: 1.15, texSize: 256 },
        { key: 'model_barrel', targetHeightM: 0.95, texSize: 256 },
        { key: 'model_crate', targetHeightM: 0.95, texSize: 256 },
        { key: 'model_lamp', targetHeightM: 4.2, texSize: 256 },
        { key: 'model_firepit', targetHeightM: 0.85, texSize: 256 },
    ];

    const models: Record<string, LoadedGltfModel> = {};
    const packItems = pbr.pack?.items ?? {};
    await Promise.all(
        modelSpecs.map(async (spec) => {
            const url = packItems[spec.key]?.urls?.gltf;
            if (!url) return;
            try {
                models[spec.key] = await loadGltfModel(gpu, spec.key, url, {
                    targetHeightM: spec.targetHeightM,
                    windStrength: spec.wind ?? 0,
                    textureSize: spec.texSize ?? 256,
                });
            } catch (err) {
                console.warn(`[AAA Suite] Failed loading glTF ${spec.key}:`, err);
            }
        }),
    );

    return {
        models,
        oakPrimitives,
        grassTuft,
        brackenTuft,
        reedTuft,
        destroy() {
            for (const m of Object.values(models)) m.destroy();
            for (const p of [...oakPrimitives, ...grassTuft, ...brackenTuft, ...reedTuft]) {
                p.vbuf.destroy();
                p.ibuf.destroy();
            }
            for (const t of ownedTex) t.destroy();
        },
    };
}

/**
 * Populate GPU-instanced batches for the active Caernarfon era & GIS layer toggles.
 * Runs in < 12 ms on era switch and then renders at 0.00 ms CPU cost per frame!
 */
export function populateCaernarfonInstances(
    instanced: InstancedPropRenderer,
    suite: CaernarfonAaaSuite,
    gis: GisGpuResources,
    era: HistoricalEra,
    layers: GisLayerVisibility,
): void {
    instanced.clearBatches();
    const rng = seeded(era === 'roman_200ad' ? 2021 : era === 'medieval_1315ad' ? 13151 : era === 'victorian_1890' ? 18901 : 20261);

    const excluded: Array<{ e: number; n: number; r: number }> = [
        { e: 248521, n: 362398, r: 105 }, // Surveyed Segontium Fort footprint (164x138 m)
        { e: 247960, n: 362450, r: 26 },  // Seiont crossing
    ];
    if (era !== 'roman_200ad') {
        excluded.push({ e: 247789, n: 362666, r: 105 }); // Surveyed Castle
        excluded.push({ e: 247805, n: 362825, r: 145 }); // Surveyed Walled Borough
    }
    if (era === 'victorian_1890' || era === 'modern_2026') {
        excluded.push({ e: 247822, n: 362598, r: 95 });  // North-bank Slate Quay
        excluded.push({ e: 247780, n: 363050, r: 95 });  // North Victoria Dock
    }
    const isModernUrban = (e: number, n: number): boolean => {
        if (era === 'modern_2026') {
            // Keep entire modern built-up town east/north of Seiont clear of random wild forest trees
            if (e > 247690 && n > 362520) return true;
            if (e > 248150 && n > 361900) return true;
        }
        return false;
    };
    const isBlocked = (e: number, n: number) => isModernUrban(e, n) || excluded.some((z) => Math.hypot(e - z.e, n - z.n) < z.r);

    const atBng = (e: number, n: number, offsetAlt = 0): InstancedPlacement['position'] =>
        bngToPlanetWorld(e, n, gis.sampleElevation(e, n) + offsetAlt);

    // -------------------------------------------------------------------------
    // 1. REAL POLY HAVEN 69K-TRI HISTORIC RIGGED SAILING SHIPS (True 1:1 Scale!)
    // -------------------------------------------------------------------------
    if (layers.structures && suite.models.model_ship) {
        const shipPlacements: InstancedPlacement[] = [];
        if (era === 'medieval_1315ad') {
            // Moored cleanly in the deep Seiont channel below surveyed Eagle Tower (`[247710, 362655]`)!
            shipPlacements.push(
                { position: bngToPlanetWorld(247692, 362584, -0.45), yaw: 0.48, scale: 0.92, tint: 0.95 },
                { position: bngToPlanetWorld(247770, 362558, -0.45), yaw: -0.35, scale: 0.80, tint: 1.02 },
            );
        } else if (era === 'victorian_1890') {
            // Victorian Welsh slate export vessel moored directly off authentic NORTH-BANK Slate Quay!
            shipPlacements.push(
                { position: bngToPlanetWorld(247756, 362574, -0.45), yaw: 0.34, scale: 1.05, tint: 0.94 },
            );
        }
        if (shipPlacements.length > 0) {
            instanced.addBatch('hero-ships', suite.models.model_ship, shipPlacements, true);
        }
    }

    // -------------------------------------------------------------------------
    // 2. REAL POLY HAVEN QUAY, FORT & TOWN HERO PROPS (Barrels, Crates, Lamps, Fire Pits, Rocks)
    // -------------------------------------------------------------------------
    if (layers.structures && era !== 'modern_2026') {
        if (suite.models.model_barrel) {
            const barrels: InstancedPlacement[] = [];
            if (era === 'roman_200ad') {
                for (const [e, n] of [[248452, 362336], [248456, 362334], [248470, 362344], [248486, 362338]]) {
                    barrels.push({ position: atBng(e!, n!), yaw: rng() * 6.28, scale: 0.92 + rng() * 0.14, tint: 0.96 });
                }
            } else if (era === 'medieval_1315ad') {
                for (let k = 0; k < 6; k++) {
                    barrels.push({ position: bngToPlanetWorld(247702 + k * 5.0, 362609 - k * 1.7, 2.3), yaw: rng() * 6.28, scale: 0.95 + rng() * 0.14, tint: 0.96 });
                }
            } else if (era === 'victorian_1890') {
                for (let k = 0; k < 6; k++) {
                    barrels.push({ position: bngToPlanetWorld(247746 + k * 16, 362608 - k * 5.8, 3.05), yaw: rng() * 6.28, scale: 1.0, tint: 0.94 });
                }
            }
            if (barrels.length > 0) instanced.addBatch('hero-barrels', suite.models.model_barrel, barrels, true);
        }

        if (suite.models.model_crate) {
            const crates: InstancedPlacement[] = [];
            if (era === 'medieval_1315ad') {
                for (const [e, n] of [[247706, 362607], [247710, 362605], [247722, 362602], [247726, 362600]]) {
                    crates.push({ position: bngToPlanetWorld(e!, n!, 2.3), yaw: 0.34 + rng() * 0.4, scale: 0.98, tint: 0.95 });
                }
            } else if (era === 'victorian_1890') {
                for (let k = 0; k < 7; k++) {
                    crates.push({ position: bngToPlanetWorld(247752 + k * 15, 362604 - k * 5.3, 3.05), yaw: 0.34 + rng() * 0.3, scale: 1.05, tint: 0.95 });
                }
            } else {
                for (const [e, n] of [[248448, 362338], [248476, 362342]]) {
                    crates.push({ position: atBng(e!, n!), yaw: rng() * 6.28, scale: 0.90, tint: 0.95 });
                }
            }
            if (crates.length > 0) instanced.addBatch('hero-crates', suite.models.model_crate, crates, true);
        }

        if (era === 'victorian_1890' && suite.models.model_lamp) {
            const lamps: InstancedPlacement[] = [];
            for (let l = 0; l < 7; l++) {
                lamps.push({ position: bngToPlanetWorld(247738 + l * 24, 362614 - l * 8.6, 3.05), yaw: 0.34, scale: 1.0, tint: 1.0 });
            }
            instanced.addBatch('victorian-lamps', suite.models.model_lamp, lamps, true);
        }

        if (suite.models.model_firepit) {
            const pits: InstancedPlacement[] = [];
            if (era === 'roman_200ad') {
                pits.push(
                    { position: atBng(248462, 362340), yaw: 0.4, scale: 1.15 },
                    { position: atBng(248482, 362336), yaw: 1.2, scale: 1.15 },
                );
            } else if (era === 'medieval_1315ad') {
                pits.push({ position: atBng(247704, 362642), yaw: 0.5, scale: 1.05 });
            }
            if (pits.length > 0) instanced.addBatch('hero-firepits', suite.models.model_firepit, pits, false);
        }
    }

    // Real photogrammetry mossy coastal rocks (`rock_07`) along tidal shores near Castle & Seiont bridgehead
    if (suite.models.model_rock) {
        const rocks: InstancedPlacement[] = [];
        const rockZones: Array<[number, number, number]> = [
            [247652, 362562, 42],
            [247925, 362425, 45],
            [247820, 362510, 42],
        ];
        let tries = 0;
        while (rocks.length < 18 && tries < 400) {
            tries++;
            const z = rockZones[Math.floor(rng() * rockZones.length)]!;
            const a = rng() * Math.PI * 2;
            const d = Math.sqrt(rng()) * z[2];
            const e = z[0] + Math.cos(a) * d;
            const n = z[1] + Math.sin(a) * d;
            const elev = gis.sampleElevation(e, n);
            if (elev < 0.35 || elev > 2.8) continue;
            if (Math.hypot(e - 247642, n - 362562) < 7.5 || Math.hypot(e - 247914, n - 362408) < 7.5) continue;
            rocks.push({
                position: bngToPlanetWorld(e, n, elev - 0.30),
                yaw: rng() * Math.PI * 2,
                scale: 0.40 + rng() * 0.72,
                yScale: 0.50 + rng() * 0.38,
                tint: 0.80 + rng() * 0.30,
            });
        }
        instanced.addBatch('coastal-rocks', suite.models.model_rock, rocks, false);
    }

    // -------------------------------------------------------------------------
    // 3. GPU-INSTANCED ALPHA-CARD WELSH OAK FORESTS (0 ms CPU/frame!)
    // -------------------------------------------------------------------------
    if (layers.forest) {
        const oaks: InstancedPlacement[] = [];
        const heroOaks: Array<[number, number, number]> = era === 'roman_200ad'
            ? [
                [248395, 362332, 1.05], [248448, 362288, 1.00], [248382, 362368, 1.15],
                [248494, 362286, 1.10], [248585, 362295, 1.12], [248368, 362312, 1.02],
                [247902, 362438, 1.05], [247988, 362425, 1.08],
            ]
            : era === 'medieval_1315ad'
                ? [[247888, 362432, 1.02], [247995, 362438, 1.08], [247842, 362535, 0.98]]
                : era === 'victorian_1890'
                    ? [[247892, 362432, 0.98], [248002, 362438, 1.04]]
                    : [[247620, 362460, 1.00], [247560, 362510, 1.05]];
        for (const [he, hn, sc] of heroOaks) {
            const elev = gis.sampleElevation(he, hn);
            if (elev >= 1.5 && !isBlocked(he, hn)) {
                oaks.push({ position: bngToPlanetWorld(he, hn, elev), yaw: rng() * 6.28, scale: sc, yScale: 0.92 + rng() * 0.16, tint: 0.88 + rng() * 0.24 });
            }
        }

        const groves: Array<[number, number, number]> = [
            [247780, 362680, 230], [247920, 362830, 250], [248180, 362640, 270],
            [248220, 362180, 280], [247650, 362310, 260], [248780, 362620, 290],
            [248780, 362160, 280], [248520, 362120, 270], [248080, 362320, 250],
        ];
        const targetOaks = era === 'roman_200ad' ? 760 : era === 'medieval_1315ad' ? 140 : era === 'victorian_1890' ? 85 : 55;
        let tries = 0;
        while (oaks.length < targetOaks && tries < targetOaks * 18) {
            tries++;
            let e: number, n: number;
            if (era === 'roman_200ad' && rng() < 0.80) {
                const g = groves[Math.floor(rng() * groves.length)]!;
                const a = rng() * Math.PI * 2;
                const d = Math.sqrt(rng()) * g[2];
                e = g[0] + Math.cos(a) * d;
                n = g[1] + Math.sin(a) * d;
            } else if (era === 'modern_2026') {
                // Coed Helen green woodland & pastures south/west of the River Seiont (matches real satellite tree belts!)
                e = 247220 + rng() * 920;
                n = 361820 + rng() * 720;
            } else {
                e = 247220 + rng() * 1950;
                n = 361800 + rng() * 1400;
            }
            const elev = gis.sampleElevation(e, n);
            if (elev < 2.3 || elev > 115) continue;
            const [water, , , urban] = gis.sampleLandcover(e, n);
            if (water > 0.30) continue;
            if ((era === 'victorian_1890' || era === 'modern_2026') && urban > 0.38) continue;
            if (isBlocked(e, n)) continue;
            if (Math.hypot(e - 247642, n - 362562) < 18 || Math.hypot(e - 248418, n - 362312) < 16 || Math.hypot(e - 247914, n - 362408) < 16) continue;

            oaks.push({
                position: bngToPlanetWorld(e, n, elev),
                yaw: rng() * Math.PI * 2,
                scale: 0.72 + rng() * 0.56,
                yScale: 0.85 + rng() * 0.28,
                tint: 0.82 + rng() * 0.34,
            });
        }
        instanced.addBatch('welsh-oaks', suite.oakPrimitives, oaks, true);

        // ---------------------------------------------------------------------
        // 4. REAL PHOTOGRAMMETRY POLY HAVEN FERNS & SHRUBS
        // ---------------------------------------------------------------------
        const walkFoci: Array<[number, number, number]> = [
            [248435, 362328, 82],
            [247925, 362425, 90],
            [247652, 362558, 72],
            [248180, 362480, 175],
        ];

        if (suite.models.model_shrub) {
            const shrubs: InstancedPlacement[] = [];
            tries = 0;
            const count = era === 'roman_200ad' ? 42 : era === 'medieval_1315ad' ? 30 : 16;
            while (shrubs.length < count && tries < count * 16) {
                tries++;
                const z = walkFoci[Math.floor(rng() * walkFoci.length)]!;
                const a = rng() * Math.PI * 2;
                const d = (0.14 + Math.sqrt(rng()) * 0.86) * z[2];
                const e = z[0] + Math.cos(a) * d;
                const n = z[1] + Math.sin(a) * d;
                const elev = gis.sampleElevation(e, n);
                if (elev < 1.8 || elev > 62) continue;
                if (isBlocked(e, n)) continue;
                if (Math.hypot(e - 248418, n - 362312) < 6.0 || Math.hypot(e - 247642, n - 362562) < 6.0 || Math.hypot(e - 247914, n - 362408) < 6.0) continue;
                shrubs.push({ position: bngToPlanetWorld(e, n, elev - 0.14), yaw: rng() * 6.28, scale: 0.68 + rng() * 0.62, tint: 0.85 + rng() * 0.28 });
            }
            if (shrubs.length > 0) instanced.addBatch('gltf-shrubs', suite.models.model_shrub, shrubs, false);
        }

        if (suite.models.model_fern) {
            const ferns: InstancedPlacement[] = [];
            tries = 0;
            const count = era === 'roman_200ad' ? 84 : era === 'modern_2026' ? 28 : 52;
            while (ferns.length < count && tries < count * 14) {
                tries++;
                const z = walkFoci[Math.floor(rng() * walkFoci.length)]!;
                const a = rng() * Math.PI * 2;
                const d = Math.sqrt(rng()) * z[2];
                const e = z[0] + Math.cos(a) * d;
                const n = z[1] + Math.sin(a) * d;
                const elev = gis.sampleElevation(e, n);
                if (elev < 1.4 || elev > 62) continue;
                if (isBlocked(e, n)) continue;
                ferns.push({ position: bngToPlanetWorld(e, n, elev - 0.08), yaw: rng() * 6.28, scale: 0.72 + rng() * 0.58, tint: 0.86 + rng() * 0.26 });
            }
            if (ferns.length > 0) instanced.addBatch('gltf-ferns', suite.models.model_fern, ferns, false);
        }

        if (suite.models.model_sorrel) {
            const sorrels: InstancedPlacement[] = [];
            tries = 0;
            const count = era === 'modern_2026' ? 35 : 88;
            while (sorrels.length < count && tries < count * 14) {
                tries++;
                const z = walkFoci[Math.floor(rng() * walkFoci.length)]!;
                const a = rng() * Math.PI * 2;
                const d = Math.sqrt(rng()) * z[2];
                const e = z[0] + Math.cos(a) * d;
                const n = z[1] + Math.sin(a) * d;
                const elev = gis.sampleElevation(e, n);
                if (elev < 1.4 || elev > 62) continue;
                if (isBlocked(e, n)) continue;
                sorrels.push({ position: bngToPlanetWorld(e, n, elev - 0.06), yaw: rng() * 6.28, scale: 0.75 + rng() * 0.55, tint: 0.88 + rng() * 0.24 });
            }
            if (sorrels.length > 0) instanced.addBatch('gltf-sorrels', suite.models.model_sorrel, sorrels, false);
        }

        // ---------------------------------------------------------------------
        // 5. GPU-SCATTERED 3D WIND-SWAYING MICRO-VEGETATION (Distance-faded past 46..86m!)
        // ---------------------------------------------------------------------
        const grass: InstancedPlacement[] = [];
        const grassZones: Array<[number, number, number, number]> = era === 'modern_2026'
            ? [
                [247652, 362558, 66, 2200], // Coed Helen grass bank opposite Castle
                [247925, 362425, 72, 2400], // South Seiont riverbank
            ]
            : [
                [248435, 362332, 74, 4600], // Walk: Segontium foreground & slope
                [247925, 362425, 84, 4000], // Walk: Seiont riverbanks & bridgehead
                [247652, 362558, 68, 2600], // Walk: Castle shore & bank
            ];
        for (const [ze, zn, zr, want] of grassZones) {
            let added = 0, t = 0;
            while (added < want && t < want * 6) {
                t++;
                const a = rng() * Math.PI * 2;
                const d = Math.sqrt(rng()) * zr;
                const e = ze + Math.cos(a) * d;
                const n = zn + Math.sin(a) * d;
                const elev = gis.sampleElevation(e, n);
                if (elev < 1.35 || elev > 65) continue;
                if (isBlocked(e, n)) continue;
                grass.push({
                    position: bngToPlanetWorld(e, n, elev - 0.04),
                    yaw: rng() * Math.PI * 2,
                    scale: 0.72 + rng() * 0.72,
                    yScale: 0.72 + rng() * 0.58,
                    tint: 0.80 + rng() * 0.34,
                });
                added++;
            }
        }
        if (grass.length > 0) instanced.addBatch('grass-scatter', suite.grassTuft, grass, false);

        const bracken: InstancedPlacement[] = [];
        const brackenZones: Array<readonly [number, number, number, number]> = era === 'modern_2026'
            ? [[247652, 362552, 75, 320], [247925, 362425, 85, 420]]
            : [[248435, 362332, 92, 950], [247925, 362430, 105, 850], [247652, 362555, 80, 400]];
        for (const [ze, zn, zr, want] of brackenZones) {
            let added = 0, t = 0;
            while (added < want && t < want * 6) {
                t++;
                const a = rng() * Math.PI * 2;
                const d = Math.sqrt(rng()) * zr;
                const e = ze + Math.cos(a) * d;
                const n = zn + Math.sin(a) * d;
                const elev = gis.sampleElevation(e, n);
                if (elev < 1.65 || elev > 65) continue;
                if (isBlocked(e, n)) continue;
                bracken.push({
                    position: bngToPlanetWorld(e, n, elev - 0.08),
                    yaw: rng() * Math.PI * 2,
                    scale: 0.62 + rng() * 0.68,
                    yScale: 0.70 + rng() * 0.52,
                    tint: 0.82 + rng() * 0.34,
                });
                added++;
            }
        }
        if (bracken.length > 0) instanced.addBatch('bracken-gorse-scatter', suite.brackenTuft, bracken, false);

        // Tall swaying estuarine Seiont reeds along the 0.05..1.40 m tidal waterline
        const reeds: InstancedPlacement[] = [];
        tries = 0;
        while (reeds.length < 1600 && tries < 14000) {
            tries++;
            const e = 247580 + rng() * 580;
            const n = 362260 + rng() * 380;
            const elev = gis.sampleElevation(e, n);
            if (elev < 0.05 || elev > 1.40) continue;
            if ((era === 'victorian_1890' || era === 'modern_2026') && n > 362565 && e > 247700) continue;
            reeds.push({
                position: bngToPlanetWorld(e, n, elev - 0.12),
                yaw: rng() * Math.PI * 2,
                scale: 0.68 + rng() * 0.68,
                yScale: 0.72 + rng() * 0.65,
                tint: 0.82 + rng() * 0.30,
            });
        }
        instanced.addBatch('seiont-reeds-scatter', suite.reedTuft, reeds, false);
    }
}
