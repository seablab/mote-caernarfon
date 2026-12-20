/**
 * WHY: high-detail procedural PBR architecture, alpine flora, bridges, sci-fi structures, starships,
 * rovers, and shuttles built with MeshBuilder — every building carries deep slope-adapting stone/concrete
 * foundations so structures seat organically into mote's hilly Gaussian-splat terrain and cast crisp shadows.
 */
import type { PropMeshData } from '../gpu/props.ts';
import { MeshBuilder, hexColor, type PropMaterial } from './meshKit.ts';

function seeded(seed: number): () => number {
    let s = (seed >>> 0) || 1;
    return () => {
        s = (s * 1664525 + 1013904223) >>> 0;
        return s / 4294967296;
    };
}

/** Add a pitched gable roof resting at `baseY` spanning width `w` (X) and length `d` (Z) rising to peak `baseY + rise`. */
function addGableRoof(mb: MeshBuilder, w: number, d: number, baseY: number, rise: number, overhang: number, mat: PropMaterial, trimMat: PropMaterial): void {
    const hw = w * 0.5 + overhang;
    const hd = d * 0.5 + overhang;
    const thick = 0.24;
    const slopeLen = Math.hypot(hw, rise);
    const angle = Math.atan2(rise, hw);
    // Left and right sloped roof panels
    mb.addBox([-hw * 0.5, baseY + rise * 0.5, 0], [slopeLen + 0.15, thick, hd * 2], mat, { roll: angle });
    mb.addBox([hw * 0.5, baseY + rise * 0.5, 0], [slopeLen + 0.15, thick, hd * 2], mat, { roll: -angle });
    // Ridge beam
    mb.addBox([0, baseY + rise + 0.08, 0], [0.28, 0.28, hd * 2 + 0.2], trimMat);
    // Front & back triangular gable infill walls
    for (const sign of [-1, 1]) {
        const z = sign * (d * 0.5 - 0.05);
        const n: [number, number, number] = [0, 0, sign];
        const a = mb.pushVertex([-w * 0.5, baseY, z], n, trimMat);
        const b = mb.pushVertex([w * 0.5, baseY, z], n, trimMat);
        const c = mb.pushVertex([0, baseY + rise, z], n, trimMat);
        if (sign > 0) mb.addTri(a, b, c);
        else mb.addTri(b, a, c);
    }
}

/** Detailed Alpine stone-and-timber chalet with deep cellar foundation, balcony, chimney, and warm windows. */
export function buildAlpineChaletMesh(opts: {
    width?: number;
    depth?: number;
    height?: number;
    roofHex?: number;
    wallHex?: number;
    seed?: number;
} = {}): PropMeshData {
    const rng = seeded(opts.seed ?? 42);
    const w = opts.width ?? (7.5 + rng() * 3.5);
    const d = opts.depth ?? (9.0 + rng() * 4.0);
    const h = opts.height ?? (4.4 + rng() * 2.0);
    const roofRise = w * 0.42;

    const stone = { color: hexColor(0x6b675f), roughness: 0.92, metallic: 0.0 };
    const plaster = { color: hexColor(opts.wallHex ?? 0xd8cec0), roughness: 0.85, metallic: 0.0 };
    const timber = { color: hexColor(0x4a3321), roughness: 0.84, metallic: 0.0 };
    const roof = { color: hexColor(opts.roofHex ?? 0x3b4048), roughness: 0.78, metallic: 0.05 };
    const windowGlow = { color: hexColor(0xffe0a6), roughness: 0.2, metallic: 0.0, emissive: [3.2, 1.9, 0.68] as const };
    const darkFrame = { color: hexColor(0x2d1f14), roughness: 0.8, metallic: 0.0 };

    const mb = new MeshBuilder();
    // Deep slope-hugging stone cellar foundation (-4.5m to +1.4m)
    mb.addBox([0, -1.55, 0], [w + 0.55, 5.9, d + 0.55], stone);
    // Main upper plaster/timber body
    mb.addBox([0, 1.4 + h * 0.5, 0], [w, h, d], plaster);
    // Heavy corner timber posts + horizontal floor band
    mb.addBox([0, 1.45, 0], [w + 0.2, 0.24, d + 0.2], timber);
    mb.addBox([0, 1.4 + h - 0.12, 0], [w + 0.22, 0.26, d + 0.22], timber);
    for (const sx of [-1, 1]) {
        for (const sz of [-1, 1]) {
            mb.addBox([sx * (w * 0.5), 1.4 + h * 0.5, sz * (d * 0.5)], [0.28, h, 0.28], timber);
        }
    }
    // Steep alpine pitched roof with generous eaves
    addGableRoof(mb, w, d, 1.4 + h, roofRise, 0.85, roof, timber);

    // Warm lit windows on all 4 facades
    const winY1 = 2.75;
    const winY2 = h > 5.0 ? 5.1 : -1;
    const colsZ = Math.max(2, Math.floor(d / 3.4));
    for (let i = 0; i < colsZ; i++) {
        const z = -d * 0.36 + (i / Math.max(1, colsZ - 1)) * (d * 0.72);
        for (const sx of [-1, 1]) {
            mb.addBox([sx * (w * 0.5 + 0.05), winY1, z], [0.1, 1.15, 1.05], darkFrame);
            mb.addBox([sx * (w * 0.5 + 0.09), winY1, z], [0.06, 0.92, 0.84], windowGlow);
            if (winY2 > 0) {
                mb.addBox([sx * (w * 0.5 + 0.05), winY2, z], [0.1, 1.05, 0.95], darkFrame);
                mb.addBox([sx * (w * 0.5 + 0.09), winY2, z], [0.06, 0.82, 0.74], windowGlow);
            }
        }
    }
    // Front door & wooden balcony on +Z face
    mb.addBox([0, 2.35, d * 0.5 + 0.06], [1.35, 2.15, 0.14], timber);
    mb.addBox([0, 1.45, d * 0.5 + 0.85], [w * 0.78, 0.2, 1.6], timber);
    mb.addBox([0, 2.25, d * 0.5 + 1.58], [w * 0.78, 0.16, 0.14], timber);
    for (const sx of [-0.36, 0, 0.36]) {
        mb.addBox([sx * w, 1.85, d * 0.5 + 1.58], [0.12, 0.85, 0.12], timber);
    }
    // Gable window
    mb.addBox([0, 1.4 + h + roofRise * 0.42, d * 0.5 + 0.04], [1.1, 1.1, 0.12], windowGlow);

    // Tall stone chimney
    const chX = (rng() > 0.5 ? 1 : -1) * (w * 0.28);
    const chZ = -d * 0.18;
    mb.addBox([chX, 1.4 + h + roofRise * 0.75, chZ], [0.95, roofRise + 2.2, 0.95], stone);
    mb.addBox([chX, 1.4 + h + roofRise * 1.25 + 1.0, chZ], [1.15, 0.2, 1.15], darkFrame);

    return mb.build();
}

/** Medieval/Alpine stone bastion watchtower with timber belfry and glowing summit beacon. */
export function buildWatchtowerMesh(): PropMeshData {
    const stone = { color: hexColor(0x6d6a63), roughness: 0.91, metallic: 0.0 };
    const darkStone = { color: hexColor(0x4b4945), roughness: 0.93, metallic: 0.0 };
    const timber = { color: hexColor(0x4a3322), roughness: 0.84, metallic: 0.0 };
    const slate = { color: hexColor(0x323944), roughness: 0.74, metallic: 0.08 };
    const brazier = { color: hexColor(0xffb85c), roughness: 0.15, metallic: 0.0, emissive: [7.5, 3.6, 0.8] as const };
    const slitGlow = { color: hexColor(0xffd790), roughness: 0.2, metallic: 0.0, emissive: [2.8, 1.6, 0.5] as const };

    const mb = new MeshBuilder();
    // Deep flared stone bastion foundation (-5m to +3.5m)
    mb.addCylinder([0, -5.0, 0], 5.6, 4.3, 8.5, 8, darkStone);
    // Main tapered stone shaft (+3.5m to +17.5m)
    mb.addCylinder([0, 3.5, 0], 4.0, 3.3, 14.0, 8, stone);
    // Corner buttresses
    for (let i = 0; i < 4; i++) {
        const a = (i / 4) * Math.PI * 2 + Math.PI * 0.25;
        mb.addBox([Math.cos(a) * 3.7, 5.5, Math.sin(a) * 3.7], [1.1, 13.0, 1.1], darkStone, { yaw: -a });
    }
    // Overhanging wooden gallery & machicolations (+17.2m to +20.2m)
    mb.addCylinder([0, 17.0, 0], 3.4, 4.4, 1.1, 8, timber);
    mb.addCylinder([0, 18.1, 0], 4.4, 4.4, 1.1, 8, stone);
    // Open belfry posts + steep conical spire roof
    for (let i = 0; i < 8; i++) {
        const a = (i / 8) * Math.PI * 2;
        mb.addBox([Math.cos(a) * 3.8, 20.6, Math.sin(a) * 3.8], [0.35, 3.0, 0.35], timber);
    }
    mb.addCylinder([0, 22.0, 0], 4.8, 0.15, 5.2, 8, slate);
    // Glowing signal brazier inside the belfry + warm arrow-slit windows
    mb.addCylinder([0, 19.2, 0], 0.9, 1.1, 0.6, 12, darkStone);
    mb.addSphere([0, 20.2, 0], 0.85, brazier, 14, 10);
    for (let i = 0; i < 4; i++) {
        const a = (i / 4) * Math.PI * 2;
        mb.addBox([Math.cos(a) * 3.65, 11.5, Math.sin(a) * 3.65], [0.2, 1.8, 0.5], slitGlow, { yaw: -a });
    }
    return mb.build();
}

/** Multi-tiered alpine conifer pine tree with organic bark trunk and layered evergreen needles. */
export function buildPineTreeMesh(opts: { height?: number; snowDusted?: boolean; seed?: number } = {}): PropMeshData {
    const rng = seeded(opts.seed ?? 7);
    const h = opts.height ?? (9.5 + rng() * 7.5);
    const bark = { color: hexColor(0x423022), roughness: 0.94, metallic: 0.0 };
    const greenHexes = [0x1c3a24, 0x224429, 0x183420, 0x274c2c];
    const needle = { color: hexColor(greenHexes[Math.floor(rng() * greenHexes.length)]!), roughness: 0.88, metallic: 0.0 };
    const snow = { color: hexColor(0xdce5ee), roughness: 0.78, metallic: 0.0 };

    const mb = new MeshBuilder();
    const trunkR = h * 0.032;
    // Trunk anchored 1.5m into ground so trees never float on steep slopes
    mb.addCylinder([0, -1.5, 0], trunkR * 1.4, trunkR * 0.35, h * 0.85 + 1.5, 6, bark);
    const tiers = 5;
    for (let i = 0; i < tiers; i++) {
        const f = i / (tiers - 1);
        const baseY = h * (0.18 + f * 0.62);
        const coneH = h * (0.34 - f * 0.12);
        const r = h * (0.25 - f * 0.16) * (0.9 + rng() * 0.22);
        const mat = opts.snowDusted && i >= tiers - 2 ? snow : needle;
        mb.addCylinder([0, baseY, 0], r, 0.04, coneH, 7, mat, true, { yaw: rng() * Math.PI });
    }
    return mb.build();
}

/** High-detail Geodesic Research Dome with chamfered hull, steel ribs, glowing bays, and comms mast. */
export function buildResearchDomeMesh(): PropMeshData {
    const concrete = { color: hexColor(0x7c7a74), roughness: 0.89, metallic: 0.0 };
    const hull = { color: hexColor(0xd0d7de), roughness: 0.38, metallic: 0.28 };
    const darkMetal = { color: hexColor(0x28313d), roughness: 0.34, metallic: 0.84 };
    const solar = { color: hexColor(0x0c2142), roughness: 0.16, metallic: 0.65 };
    const glass = { color: hexColor(0x162d3d), roughness: 0.10, metallic: 0.9 };
    const warmWindow = { color: hexColor(0xffdfa8), roughness: 0.2, metallic: 0.0, emissive: [3.6, 2.2, 0.85] as const };
    const cyanBeacon = { color: hexColor(0x88f4ff), roughness: 0.15, metallic: 0.0, emissive: [1.2, 5.5, 7.5] as const };

    const mb = new MeshBuilder();
    mb.addCylinder([0, -4.8, 0], 11.4, 10.0, 5.5, 12, concrete);
    mb.addCylinder([0, 0.7, 0], 9.6, 9.2, 0.45, 24, darkMetal);
    mb.addCylinder([0, 1.15, 0], 7.4, 7.2, 3.5, 24, hull);
    mb.addSphere([0, 4.6, 0], 7.2, hull, 24, 12, Math.PI * 0.5);
    for (let i = 0; i < 8; i++) {
        const yaw = (i / 8) * Math.PI * 2;
        mb.addTorus([0, 4.6, 0], 7.26, 0.16, darkMetal, 20, 8, { yaw, pitch: Math.PI * 0.5 }, Math.PI);
    }
    mb.addCylinder([0, 2.25, 0], 7.36, 7.34, 1.1, 24, glass, false);
    for (let i = 0; i < 6; i++) {
        const a = (i / 6) * Math.PI * 2 + 0.25;
        mb.addBox([Math.cos(a) * 7.28, 2.8, Math.sin(a) * 7.28], [0.22, 0.88, 2.1], warmWindow, { yaw: -a });
    }
    // Chamfered cylindrical airlock module
    mb.addCylinder([0, 2.1, 7.2], 1.75, 1.75, 3.6, 12, darkMetal, true, { pitch: Math.PI * 0.5 });
    mb.addBox([0, 2.1, 9.2], [2.2, 2.4, 0.45], hull);
    mb.addBox([0, 2.0, 9.48], [1.4, 1.9, 0.12], darkMetal);
    // Comms mast + dish + beacon
    mb.addCylinder([-5.2, 4.0, -4.8], 0.4, 0.16, 13.0, 10, darkMetal);
    mb.addTorus([-5.2, 13.6, -4.8], 1.5, 0.12, darkMetal, 20, 8);
    mb.addSphere([-5.2, 17.4, -4.8], 0.5, cyanBeacon, 14, 10);
    // Solar array wings
    for (const side of [-1, 1]) {
        mb.addBox([side * 12.0, 2.3, -1.0], [5.4, 0.16, 3.6], solar, { pitch: 0.35 });
        mb.addBox([side * 12.0, 2.22, -1.0], [5.6, 0.12, 3.8], darkMetal, { pitch: 0.35 });
        mb.addCylinder([side * 11.2, -4.2, -1.0], 0.36, 0.30, 6.4, 8, darkMetal);
    }
    return mb.build();
}

/** High-detail Orbital Expedition Starship Lander with hydraulic struts, boarding ramp, heatshield, and glowing engines. */
export function buildStarshipMesh(): PropMeshData {
    const ceramic = { color: hexColor(0xe1e4e8), roughness: 0.34, metallic: 0.22 };
    const carbon = { color: hexColor(0x20252d), roughness: 0.42, metallic: 0.75 };
    const titanium = { color: hexColor(0x7d8794), roughness: 0.28, metallic: 0.88 };
    const glass = { color: hexColor(0x0b1d2e), roughness: 0.08, metallic: 0.94 };
    const accent = { color: hexColor(0xd96b27), roughness: 0.42, metallic: 0.15 };
    const thrusterGlow = { color: hexColor(0x7ae8ff), roughness: 0.1, metallic: 0.0, emissive: [1.5, 6.0, 9.0] as const };
    const cabinGlow = { color: hexColor(0xffe1a8), roughness: 0.2, metallic: 0.0, emissive: [4.2, 2.6, 0.9] as const };

    const mb = new MeshBuilder();
    // Main fuselage: aft engine skirt -> cylindrical cargo hull -> tapered nosecone
    mb.addCylinder([0, 3.4, 0], 4.8, 4.4, 4.2, 24, carbon);
    mb.addCylinder([0, 7.6, 0], 4.4, 4.2, 11.5, 24, ceramic);
    // Orange mission stripe band
    mb.addCylinder([0, 16.5, 0], 4.26, 4.22, 1.35, 24, accent, false);
    // Tapered upper crew cabin & aerodynamic nosecone
    mb.addCylinder([0, 19.1, 0], 4.2, 2.4, 6.2, 24, ceramic);
    mb.addCylinder([0, 25.3, 0], 2.4, 0.55, 4.2, 24, carbon);
    mb.addSphere([0, 29.4, 0], 0.55, titanium, 14, 10);
    // Panoramic bridge cockpit viewport
    mb.addBox([0, 21.8, 3.2], [3.6, 1.45, 0.85], glass, { pitch: -0.26 });
    mb.addBox([0, 21.75, 3.1], [2.9, 0.55, 0.65], cabinGlow, { pitch: -0.26 });

    // Three heavy aft aerodynamic fins + 4 splayed hydraulic landing legs with articulated footpads
    for (let i = 0; i < 4; i++) {
        const a = (i / 4) * Math.PI * 2 + Math.PI * 0.25;
        const ca = Math.cos(a), sa = Math.sin(a);
        // Splayed upper strut
        mb.addBox([ca * 5.6, 4.1, sa * 5.6], [0.75, 7.8, 1.25], titanium, { yaw: -a, roll: -0.38 });
        // Outer hydraulic piston down to footpad
        mb.addCylinder([ca * 7.2, -0.4, sa * 7.2], 0.42, 0.34, 5.2, 10, carbon);
        // Wide footpad seated flush on pad/terrain
        mb.addCylinder([ca * 7.4, -0.8, sa * 7.4], 1.65, 1.3, 0.65, 8, titanium);
        // Vertical upper fin
        mb.addBox([ca * 4.8, 10.5, sa * 4.8], [0.32, 8.5, 2.2], carbon, { yaw: -a });
    }

    // 4 bell engine nozzles underneath with glowing ion plasma cores
    for (let i = 0; i < 4; i++) {
        const a = (i / 4) * Math.PI * 2;
        const ex = Math.cos(a) * 2.1, ez = Math.sin(a) * 2.1;
        mb.addCylinder([ex, 1.8, ez], 1.15, 0.65, 1.8, 16, titanium);
        mb.addSphere([ex, 1.85, ez], 0.68, thrusterGlow, 12, 8);
    }

    // Lowered boarding ramp + warm lit hatch bay on +Z side
    mb.addBox([0, 4.8, 4.35], [2.2, 2.6, 0.4], cabinGlow);
    mb.addBox([0, 1.9, 6.7], [2.1, 0.22, 5.8], titanium, { pitch: 0.46 });

    return mb.build();
}

/** Octagonal concrete Starship Landing Pad with dark markings, perimeter amber strobes, and floodlight towers. */
export function buildLandingPadMesh(radiusM = 14): PropMeshData {
    const concrete = { color: hexColor(0x696b70), roughness: 0.90, metallic: 0.0 };
    const darkDeck = { color: hexColor(0x2b2f36), roughness: 0.82, metallic: 0.05 };
    const hazard = { color: hexColor(0xdca22b), roughness: 0.55, metallic: 0.0 };
    const steel = { color: hexColor(0x3a424d), roughness: 0.38, metallic: 0.82 };
    const amberBeacon = { color: hexColor(0xffaa33), roughness: 0.15, metallic: 0.0, emissive: [6.0, 2.8, 0.4] as const };
    const floodLight = { color: hexColor(0xeef6ff), roughness: 0.15, metallic: 0.0, emissive: [6.5, 7.0, 8.0] as const };

    const mb = new MeshBuilder();
    // Deep retaining foundation (-5.5m to +0.6m)
    mb.addCylinder([0, -5.5, 0], radiusM + 2.2, radiusM, 6.1, 8, concrete);
    mb.addCylinder([0, 0.6, 0], radiusM - 0.8, radiusM - 0.8, 0.12, 8, darkDeck);
    // Landing ring & H-bar
    mb.addTorus([0, 0.74, 0], radiusM * 0.58, 0.22, hazard, 32, 6);
    mb.addBox([-3.2, 0.74, 0], [0.7, 0.08, 7.5], hazard);
    mb.addBox([3.2, 0.74, 0], [0.7, 0.08, 7.5], hazard);
    mb.addBox([0, 0.74, 0], [6.4, 0.08, 0.7], hazard);
    // 8 perimeter beacons + 4 corner floodlight masts
    for (let i = 0; i < 8; i++) {
        const a = (i / 8) * Math.PI * 2 + Math.PI / 8;
        const px = Math.cos(a) * (radiusM - 0.9), pz = Math.sin(a) * (radiusM - 0.9);
        mb.addCylinder([px, 0.7, pz], 0.28, 0.22, 0.6, 8, steel);
        mb.addSphere([px, 1.45, pz], 0.26, amberBeacon, 10, 8);
        if (i % 2 === 0) {
            const mx = Math.cos(a) * (radiusM + 0.3), mz = Math.sin(a) * (radiusM + 0.3);
            mb.addCylinder([mx, 0.5, mz], 0.24, 0.15, 7.5, 8, steel);
            mb.addBox([mx, 8.0, mz], [1.4, 0.55, 0.35], floodLight, { yaw: -a + Math.PI * 0.5 });
        }
    }
    return mb.build();
}

/** Deep-space planetary relay radar tower for mountain ridge peaks. */
export function buildRadarTowerMesh(): PropMeshData {
    const concrete = { color: hexColor(0x6e7075), roughness: 0.9, metallic: 0.0 };
    const steel = { color: hexColor(0x46505c), roughness: 0.36, metallic: 0.82 };
    const dish = { color: hexColor(0xdce2e8), roughness: 0.32, metallic: 0.35 };
    const redBeacon = { color: hexColor(0xff4433), roughness: 0.15, metallic: 0.0, emissive: [8.0, 1.1, 0.6] as const };

    const mb = new MeshBuilder();
    mb.addBox([0, -2.5, 0], [5.8, 6.2, 5.8], concrete);
    for (const sx of [-1.8, 1.8]) {
        for (const sz of [-1.8, 1.8]) {
            mb.addCylinder([sx, 0.4, sz], 0.24, 0.14, 18.0, 8, steel);
        }
    }
    for (const y of [5, 10, 15, 18]) {
        mb.addBox([0, y, 0], [3.8, 0.24, 3.8], steel);
    }
    // Parabolic radar dish + red aviation strobe
    mb.addSphere([0, 20.5, 1.2], 3.8, dish, 20, 10, Math.PI * 0.42);
    mb.addCylinder([0, 18.2, 0], 0.18, 0.1, 8.5, 8, steel);
    mb.addSphere([0, 26.8, 0], 0.42, redBeacon, 12, 8);
    return mb.build();
}

/** 6-wheeled Planetary Expedition Rover (faces +Z) with glowing headlights & red taillights for road patrols. */
export function buildRoverMesh(): PropMeshData {
    const body = { color: hexColor(0xdce0e5), roughness: 0.36, metallic: 0.3 };
    const stripe = { color: hexColor(0xd96b27), roughness: 0.45, metallic: 0.1 };
    const dark = { color: hexColor(0x22262c), roughness: 0.72, metallic: 0.35 };
    const glass = { color: hexColor(0x0f2436), roughness: 0.1, metallic: 0.9 };
    const headLight = { color: hexColor(0xfff5dc), roughness: 0.15, metallic: 0.0, emissive: [8.5, 7.8, 5.5] as const };
    const tailLight = { color: hexColor(0xff3322), roughness: 0.15, metallic: 0.0, emissive: [6.0, 0.6, 0.3] as const };

    const mb = new MeshBuilder();
    // Chassis + crew cabin
    mb.addBox([0, 1.15, 0], [2.2, 0.9, 4.6], body);
    mb.addBox([0, 1.85, -0.35], [2.0, 0.95, 2.7], body);
    mb.addBox([0, 1.25, 0], [2.26, 0.22, 4.66], stripe);
    mb.addBox([0, 1.85, 1.02], [1.75, 0.62, 0.22], glass, { pitch: -0.25 });
    // 6 heavy off-road wheels
    for (const sx of [-1.18, 1.18]) {
        for (const sz of [-1.55, 0, 1.55]) {
            mb.addCylinder([sx, 0.56, sz], 0.56, 0.56, 0.46, 14, dark, true, { roll: Math.PI * 0.5 });
        }
    }
    // Headlights (+Z) and taillights (-Z)
    for (const sx of [-0.75, 0.75]) {
        mb.addBox([sx, 1.18, 2.34], [0.36, 0.22, 0.1], headLight);
        mb.addBox([sx, 1.18, -2.34], [0.36, 0.22, 0.1], tailLight);
    }
    return mb.build();
}

/** Swept-wing VTOL Recon Shuttle (faces +Z) with glowing thruster pods for valley-following flights. */
export function buildVtolShuttleMesh(): PropMeshData {
    const hull = { color: hexColor(0xcbd3dc), roughness: 0.34, metallic: 0.42 };
    const dark = { color: hexColor(0x252d38), roughness: 0.36, metallic: 0.82 };
    const glass = { color: hexColor(0x0c1f30), roughness: 0.08, metallic: 0.95 };
    const cyan = { color: hexColor(0x7beeff), roughness: 0.12, metallic: 0.0, emissive: [2.0, 6.5, 9.5] as const };
    const navRed = { color: hexColor(0xff4433), roughness: 0.15, metallic: 0.0, emissive: [7.0, 1.0, 0.5] as const };
    const navGreen = { color: hexColor(0x44ff77), roughness: 0.15, metallic: 0.0, emissive: [1.0, 7.0, 2.0] as const };

    const mb = new MeshBuilder();
    // Fuselage + nose + canopy
    mb.addBox([0, 0, 0], [2.4, 1.65, 7.6], hull);
    mb.addCylinder([0, -0.05, 3.8], 1.25, 0.3, 3.4, 12, hull, true, { pitch: Math.PI * 0.5 });
    mb.addBox([0, 0.65, 2.2], [1.75, 0.72, 2.6], glass, { pitch: 0.2 });
    // Swept wings + twin vectored VTOL nacelles
    mb.addBox([0, 0.15, -0.6], [10.4, 0.28, 2.2], dark);
    for (const side of [-1, 1]) {
        mb.addCylinder([side * 5.2, -0.1, -0.8], 0.78, 0.68, 2.6, 14, dark, true, { pitch: Math.PI * 0.5 });
        mb.addSphere([side * 5.2, -0.1, -2.15], 0.56, cyan, 12, 8);
        mb.addSphere([side * 5.45, 0.22, -0.5], 0.2, side < 0 ? navRed : navGreen, 8, 6);
    }
    // Twin tail stabilizers
    for (const side of [-1, 1]) {
        mb.addBox([side * 1.4, 1.2, -3.4], [0.22, 1.8, 1.6], dark, { roll: side * 0.24 });
    }
    return mb.build();
}

/** Rustic timber lakeside pier/dock extending along +Z with deep wooden pilings and a glowing warm lantern. */
export function buildTimberDockMesh(lengthM = 16, widthM = 3.2): PropMeshData {
    const plank = { color: hexColor(0x6b4e34), roughness: 0.88, metallic: 0.0 };
    const piling = { color: hexColor(0x3f2d1e), roughness: 0.92, metallic: 0.0 };
    const iron = { color: hexColor(0x2d3238), roughness: 0.45, metallic: 0.8 };
    const lantern = { color: hexColor(0xffe09c), roughness: 0.15, metallic: 0.0, emissive: [6.0, 3.4, 0.95] as const };

    const mb = new MeshBuilder();
    // Side stringer beams
    for (const sx of [-widthM * 0.44, widthM * 0.44]) {
        mb.addBox([sx, 0.35, lengthM * 0.5], [0.22, 0.26, lengthM], piling);
    }
    // Weathered individual deck planks along length
    const plankCount = Math.floor(lengthM / 0.52);
    for (let i = 0; i < plankCount; i++) {
        const z = 0.26 + i * 0.52;
        mb.addBox([0, 0.52, z], [widthM, 0.12, 0.44], plank);
    }
    // Deep timber pilings plunging 6m into the submerged riverbed + mooring bollards
    for (let z = 1.0; z <= lengthM - 0.5; z += 3.2) {
        for (const sx of [-widthM * 0.46, widthM * 0.46]) {
            mb.addCylinder([sx, -5.5, z], 0.18, 0.16, 6.7, 8, piling);
        }
    }
    // Warm lantern post at the end of the dock
    mb.addCylinder([widthM * 0.42, 0.5, lengthM - 0.6], 0.1, 0.08, 2.8, 8, iron);
    mb.addBox([widthM * 0.42, 3.35, lengthM - 0.6], [0.36, 0.48, 0.36], lantern);
    mb.addCylinder([widthM * 0.42, 3.6, lengthM - 0.6], 0.36, 0.05, 0.24, 6, iron);
    return mb.build();
}
