/**
 * WHY: exact WGS84 <-> OSGB36 / British National Grid (EPSG:27700) <-> local Caernarfon patch
 * metres <-> mote planetary coordinates. Every GIS vector, ArcGIS Feature-to-JSON / GeoJSON / GPX
 * layer, camera bookmark, and live Easting/Northing HUD readout passes through this single transform.
 */
import type { Vec3 } from '../camera.ts';

/** Earth radius matching `const RADIUS = 6371000.0` in `src/shaders/field.wgsl`. */
export const PLANET_RADIUS = 6371000.0;

/**
 * Caernarfon, Anglesey, Menai Strait & Snowdonia 64 x 64 km regional DEM patch in EPSG:27700.
 * Centered at SH 52000 64000 so ALL of Anglesey (Ynys Mon), Menai Strait (Beaumaris -> Caernarfon Bay),
 * Ynys Llanddwyn, Lleyn Peninsula, Dinorwig Quarry, Snowdon Massif, Glyder Fawr & Carnedd Llewelyn
 * sit inside the full-weight regional tier before blending seamlessly into Whole-Planet Earth.
 */
export const CAERNARFON_PATCH = {
    centerEasting: 252000,
    centerNorthing: 364000,
    halfSizeM: 32000, // 64 km x 64 km
    gridSize: 2048,   // ~31.25 m / pixel
} as const;

/** Nested 1.0 m/pixel Welsh Government airborne LiDAR DTM core covering Caernarfon, Castle, Seiont & Segontium. */
export const CAERNARFON_LIDAR_PATCH = {
    minEasting: 247100,
    minNorthing: 361600,
    sizeM: 2048,
    gridSize: 2048,
} as const;

/** Key historical & geographic landmarks in authentic British National Grid (EPSG:27700), snapped to OSM & Cadw surveys. */
export const CAERNARFON_LANDMARKS = {
    caernarfonCastle: {
        name: 'Caernarfon Castle (Eagle & King’s Gate)',
        bng: 'SH 4779 6267',
        easting: 247789,
        northing: 362666,
    },
    segontiumFort: {
        name: 'Segontium Roman Auxiliary Fort',
        bng: 'SH 4852 6240',
        easting: 248521,
        northing: 362398,
    },
    seiontCrossing: {
        name: 'River Seiont Historic Crossing & Estuary',
        bng: 'SH 4796 6245',
        easting: 247960,
        northing: 362450,
    },
    slateQuay: {
        name: 'Victorian Slate Quay (Cei Llechi, North Bank)',
        bng: 'SH 4780 6261',
        easting: 247800,
        northing: 362605,
    },
    aberSwingBridge: {
        name: 'Pont yr Aber (Aber Swing Bridge)',
        bng: 'SH 4766 6263',
        easting: 247658,
        northing: 362632,
    },
    victoriaDock: {
        name: 'Victoria Dock (1870 Slate Basin & Marina)',
        bng: 'SH 4778 6305',
        easting: 247780,
        northing: 363050,
    },
    walledTownCentre: {
        name: 'Caernarfon Walled Town (Stryd Fawr / High St)',
        bng: 'SH 4780 6282',
        easting: 247805,
        northing: 362825,
    },
    segontiumVicus: {
        name: 'Roman Vicus & Mithraeum Terrace',
        bng: 'SH 4844 6260',
        easting: 248440,
        northing: 362600,
    },
    dinorwigQuarry: {
        name: 'Dinorwig Slate Quarry (Llanberis)',
        bng: 'SH 5920 6040',
        easting: 259200,
        northing: 360400,
    },
    yrWyddfaSnowdon: {
        name: 'Yr Wyddfa / Snowdon Summit (1,085 m ODN)',
        bng: 'SH 6098 5437',
        easting: 260980,
        northing: 354370,
    },
} as const;

const unit = (v: Vec3): Vec3 => {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
};

const cross = (a: Vec3, b: Vec3): Vec3 => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];

/**
 * Planetary tangent frame anchoring the Caernarfon DEM patch on mote's sphere.
 * Shares mote's default sunlit mid-latitude direction `[0.2, 0.6, -0.8]` so Day() solar arcs
 * and atmosphere work identically to stock mote.
 */
export const DEM_UP: Vec3 = unit([0.2, 0.6, -0.8]);
export const DEM_EAST: Vec3 = unit(cross([0, 1, 0], DEM_UP));
export const DEM_NORTH: Vec3 = unit(cross(DEM_UP, DEM_EAST));

/** Exact planetary surface point (altitude = 0 m ODN) at the DEM patch centre. */
export const DEM_ORIGIN_WORLD: Vec3 = [
    DEM_UP[0] * PLANET_RADIUS,
    DEM_UP[1] * PLANET_RADIUS,
    DEM_UP[2] * PLANET_RADIUS,
];

/** Fixed-point decomposition of DEM_ORIGIN_WORLD matching `STEP = 1/256` m in `field.wgsl`. */
const STEP = 1 / 256;
export const DEM_ORIGIN_AT: readonly [number, number, number] = [
    Math.floor(DEM_ORIGIN_WORLD[0] / STEP),
    Math.floor(DEM_ORIGIN_WORLD[1] / STEP),
    Math.floor(DEM_ORIGIN_WORLD[2] / STEP),
];
export const DEM_ORIGIN_REST: Vec3 = [
    DEM_ORIGIN_WORLD[0] - DEM_ORIGIN_AT[0] * STEP,
    DEM_ORIGIN_WORLD[1] - DEM_ORIGIN_AT[1] * STEP,
    DEM_ORIGIN_WORLD[2] - DEM_ORIGIN_AT[2] * STEP,
];

// ---------------------------------------------------------------------------
// WGS84 <-> OSGB36 / EPSG:27700 (Airy 1830 Transverse Mercator + Helmert 7-param)
// Accurate to ~2-3 m across Wales & Great Britain.
// ---------------------------------------------------------------------------
const DEG = Math.PI / 180;
const RAD = 180 / Math.PI;

const WGS84 = { a: 6378137.0, b: 6356752.314245 };
const AIRY1830 = { a: 6377563.396, b: 6356256.909 };

// Standard Ordnance Survey 7-parameter Helmert transform (OSGB36 -> WGS84)
const HELMERT_OSGB_TO_WGS = {
    tx: 446.448, ty: -125.157, tz: 542.060,
    s: -20.4894e-6,
    rx: (0.1502 / 3600) * DEG,
    ry: (0.2470 / 3600) * DEG,
    rz: (0.8421 / 3600) * DEG,
};

// National Grid Transverse Mercator projection constants (EPSG:27700)
const BNG_F0 = 0.9996012717;
const BNG_LAT0 = 49 * DEG;
const BNG_LON0 = -2 * DEG;
const BNG_N0 = -100000;
const BNG_E0 = 400000;

function geodeticToCartesian(latRad: number, lonRad: number, ellip: { a: number; b: number }): [number, number, number] {
    const sinLat = Math.sin(latRad);
    const cosLat = Math.cos(latRad);
    const e2 = 1 - (ellip.b * ellip.b) / (ellip.a * ellip.a);
    const nu = ellip.a / Math.sqrt(1 - e2 * sinLat * sinLat);
    return [
        nu * cosLat * Math.cos(lonRad),
        nu * cosLat * Math.sin(lonRad),
        (1 - e2) * nu * sinLat,
    ];
}

function cartesianToGeodetic(x: number, y: number, z: number, ellip: { a: number; b: number }): { latRad: number; lonRad: number } {
    const e2 = 1 - (ellip.b * ellip.b) / (ellip.a * ellip.a);
    const p = Math.hypot(x, y);
    let lat = Math.atan2(z, p * (1 - e2));
    for (let i = 0; i < 6; i++) {
        const sinLat = Math.sin(lat);
        const nu = ellip.a / Math.sqrt(1 - e2 * sinLat * sinLat);
        lat = Math.atan2(z + e2 * nu * sinLat, p);
    }
    return { latRad: lat, lonRad: Math.atan2(y, x) };
}

function applyHelmert(
    x: number, y: number, z: number,
    sign: 1 | -1,
): [number, number, number] {
    const tx = sign * HELMERT_OSGB_TO_WGS.tx;
    const ty = sign * HELMERT_OSGB_TO_WGS.ty;
    const tz = sign * HELMERT_OSGB_TO_WGS.tz;
    const s = 1 + sign * HELMERT_OSGB_TO_WGS.s;
    const rx = sign * HELMERT_OSGB_TO_WGS.rx;
    const ry = sign * HELMERT_OSGB_TO_WGS.ry;
    const rz = sign * HELMERT_OSGB_TO_WGS.rz;
    return [
        tx + s * (x - rz * y + ry * z),
        ty + s * (rz * x + y - rx * z),
        tz + s * (-ry * x + rx * y + z),
    ];
}

/** Convert WGS84 latitude/longitude (degrees) to British National Grid EPSG:27700 (easting, northing in metres). */
export function wgs84ToBng(latDeg: number, lonDeg: number): { easting: number; northing: number } {
    const [wx, wy, wz] = geodeticToCartesian(latDeg * DEG, lonDeg * DEG, WGS84);
    const [ox, oy, oz] = applyHelmert(wx, wy, wz, -1);
    const { latRad: phi, lonRad: lam } = cartesianToGeodetic(ox, oy, oz, AIRY1830);

    const { a, b } = AIRY1830;
    const e2 = 1 - (b * b) / (a * a);
    const n = (a - b) / (a + b);
    const n2 = n * n;
    const n3 = n2 * n;

    const cosPhi = Math.cos(phi);
    const sinPhi = Math.sin(phi);
    const tanPhi = Math.tan(phi);
    const nu = a * BNG_F0 / Math.sqrt(1 - e2 * sinPhi * sinPhi);
    const rho = a * BNG_F0 * (1 - e2) / Math.pow(1 - e2 * sinPhi * sinPhi, 1.5);
    const eta2 = nu / rho - 1;

    const dPhi = phi - BNG_LAT0;
    const sPhi = phi + BNG_LAT0;
    const Ma = (1 + n + (5 / 4) * n2 + (5 / 4) * n3) * dPhi;
    const Mb = (3 * n + 3 * n2 + (21 / 8) * n3) * Math.sin(dPhi) * Math.cos(sPhi);
    const Mc = ((15 / 8) * n2 + (15 / 8) * n3) * Math.sin(2 * dPhi) * Math.cos(2 * sPhi);
    const Md = (35 / 24) * n3 * Math.sin(3 * dPhi) * Math.cos(3 * sPhi);
    const M = b * BNG_F0 * (Ma - Mb + Mc - Md);

    const cos3 = cosPhi * cosPhi * cosPhi;
    const cos5 = cos3 * cosPhi * cosPhi;
    const tan2 = tanPhi * tanPhi;
    const tan4 = tan2 * tan2;

    const I = M + BNG_N0;
    const II = (nu / 2) * sinPhi * cosPhi;
    const III = (nu / 24) * sinPhi * cos3 * (5 - tan2 + 9 * eta2);
    const IIIA = (nu / 720) * sinPhi * cos5 * (61 - 58 * tan2 + tan4);
    const IV = nu * cosPhi;
    const V = (nu / 6) * cos3 * (nu / rho - tan2);
    const VI = (nu / 120) * cos5 * (5 - 18 * tan2 + tan4 + 14 * eta2 - 58 * tan2 * eta2);

    const dL = lam - BNG_LON0;
    const dL2 = dL * dL;
    const dL3 = dL2 * dL;
    const dL4 = dL3 * dL;
    const dL5 = dL4 * dL;
    const dL6 = dL5 * dL;

    const northing = I + II * dL2 + III * dL4 + IIIA * dL6;
    const easting = BNG_E0 + IV * dL + V * dL3 + VI * dL5;
    return { easting, northing };
}

/** Convert British National Grid EPSG:27700 (easting, northing in metres) to WGS84 latitude/longitude (degrees). */
export function bngToWgs84(easting: number, northing: number): { lat: number; lon: number } {
    const { a, b } = AIRY1830;
    const e2 = 1 - (b * b) / (a * a);
    const n = (a - b) / (a + b);
    const n2 = n * n;
    const n3 = n2 * n;

    let phi = BNG_LAT0;
    let M = 0;
    for (let iter = 0; iter < 12; iter++) {
        phi = (northing - BNG_N0 - M) / (a * BNG_F0) + phi;
        const dPhi = phi - BNG_LAT0;
        const sPhi = phi + BNG_LAT0;
        const Ma = (1 + n + (5 / 4) * n2 + (5 / 4) * n3) * dPhi;
        const Mb = (3 * n + 3 * n2 + (21 / 8) * n3) * Math.sin(dPhi) * Math.cos(sPhi);
        const Mc = ((15 / 8) * n2 + (15 / 8) * n3) * Math.sin(2 * dPhi) * Math.cos(2 * sPhi);
        const Md = (35 / 24) * n3 * Math.sin(3 * dPhi) * Math.cos(3 * sPhi);
        M = b * BNG_F0 * (Ma - Mb + Mc - Md);
        if (Math.abs(northing - BNG_N0 - M) < 1e-5) break;
    }

    const cosPhi = Math.cos(phi);
    const sinPhi = Math.sin(phi);
    const tanPhi = Math.tan(phi);
    const secPhi = 1 / cosPhi;
    const nu = a * BNG_F0 / Math.sqrt(1 - e2 * sinPhi * sinPhi);
    const rho = a * BNG_F0 * (1 - e2) / Math.pow(1 - e2 * sinPhi * sinPhi, 1.5);
    const eta2 = nu / rho - 1;

    const tan2 = tanPhi * tanPhi;
    const tan4 = tan2 * tan2;
    const tan6 = tan4 * tan2;
    const nu3 = nu * nu * nu;
    const nu5 = nu3 * nu * nu;
    const nu7 = nu5 * nu * nu;

    const VII = tanPhi / (2 * rho * nu);
    const VIII = (tanPhi / (24 * rho * nu3)) * (5 + 3 * tan2 + eta2 - 9 * tan2 * eta2);
    const IX = (tanPhi / (720 * rho * nu5)) * (61 + 90 * tan2 + 45 * tan4);
    const X = secPhi / nu;
    const XI = (secPhi / (6 * nu3)) * (nu / rho + 2 * tan2);
    const XII = (secPhi / (120 * nu5)) * (5 + 28 * tan2 + 24 * tan4);
    const XIIA = (secPhi / (5040 * nu7)) * (61 + 662 * tan2 + 1320 * tan4 + 720 * tan6);

    const dE = easting - BNG_E0;
    const dE2 = dE * dE;
    const dE3 = dE2 * dE;
    const dE4 = dE3 * dE;
    const dE5 = dE4 * dE;
    const dE6 = dE5 * dE;
    const dE7 = dE6 * dE;

    const osLat = phi - VII * dE2 + VIII * dE4 - IX * dE6;
    const osLon = BNG_LON0 + X * dE - XI * dE3 + XII * dE5 - XIIA * dE7;

    const [ox, oy, oz] = geodeticToCartesian(osLat, osLon, AIRY1830);
    const [wx, wy, wz] = applyHelmert(ox, oy, oz, 1);
    const { latRad, lonRad } = cartesianToGeodetic(wx, wy, wz, WGS84);
    return { lat: latRad * RAD, lon: lonRad * RAD };
}

/** Format EPSG:27700 Easting/Northing as classic Ordnance Survey 100km grid reference (e.g., `SH 4778 6265`). */
export function formatOsGridRef(easting: number, northing: number, digits: 4 | 6 | 8 | 10 = 8): string {
    const e100k = Math.floor(easting / 100000);
    const n100k = Math.floor(northing / 100000);
    if (e100k < 0 || e100k > 6 || n100k < 0 || n100k > 12) {
        return `E ${Math.round(easting)} N ${Math.round(northing)}`;
    }
    let l1 = (19 - n100k) - ((19 - n100k) % 5) + Math.floor((e100k + 10) / 5);
    let l2 = ((19 - n100k) * 5) % 25 + (e100k % 5);
    if (l1 > 7) l1++;
    if (l2 > 7) l2++;
    const letters = String.fromCharCode(65 + l1) + String.fromCharCode(65 + l2);
    const half = digits / 2;
    const div = Math.pow(10, 5 - half);
    const eStr = String(Math.floor((easting % 100000) / div)).padStart(half, '0');
    const nStr = String(Math.floor((northing % 100000) / div)).padStart(half, '0');
    return `${letters} ${eStr} ${nStr}`;
}

/** Convert local patch offset `(eastM, northM)` from patch centre to EPSG:27700. */
export function patchMetersToBng(eastM: number, northM: number): { easting: number; northing: number } {
    return {
        easting: CAERNARFON_PATCH.centerEasting + eastM,
        northing: CAERNARFON_PATCH.centerNorthing + northM,
    };
}

/** Convert EPSG:27700 `(easting, northing)` to local patch offset `(eastM, northM)` in metres. */
export function bngToPatchMeters(easting: number, northing: number): { eastM: number; northM: number } {
    return {
        eastM: easting - CAERNARFON_PATCH.centerEasting,
        northM: northing - CAERNARFON_PATCH.centerNorthing,
    };
}

/**
 * Project a British National Grid coordinate `(easting, northing)` and elevation (`altM` metres ODN)
 * onto mote's exact spherical planet coordinate (`Vec3` in float64 metres from planet centre).
 */
export function bngToPlanetWorld(easting: number, northing: number, altM = 0): Vec3 {
    const eastM = easting - CAERNARFON_PATCH.centerEasting;
    const northM = northing - CAERNARFON_PATCH.centerNorthing;
    // Match exact GPU tangent plane projection (`rel_dem = spot - DEM_ORIGIN_WORLD`) projected onto sphere radius R + altM.
    const px = DEM_ORIGIN_WORLD[0] + DEM_EAST[0] * eastM + DEM_NORTH[0] * northM;
    const py = DEM_ORIGIN_WORLD[1] + DEM_EAST[1] * eastM + DEM_NORTH[1] * northM;
    const pz = DEM_ORIGIN_WORLD[2] + DEM_EAST[2] * eastM + DEM_NORTH[2] * northM;
    const r = Math.hypot(px, py, pz) || PLANET_RADIUS;
    const targetR = PLANET_RADIUS + altM;
    return [(px / r) * targetR, (py / r) * targetR, (pz / r) * targetR];
}

/** Convert a WGS84 `(lat, lon, altM)` point directly to mote's spherical world position. */
export function wgs84ToPlanetWorld(latDeg: number, lonDeg: number, altM = 0): Vec3 {
    const { easting, northing } = wgs84ToBng(latDeg, lonDeg);
    return bngToPlanetWorld(easting, northing, altM);
}

/** Convert any mote planetary world position (`Vec3`) back to EPSG:27700, WGS84, and elevation (m ODN). */
export function planetWorldToBng(worldPos: Vec3): {
    easting: number;
    northing: number;
    altM: number;
    eastM: number;
    northM: number;
    gridRef: string;
    lat: number;
    lon: number;
    insidePatch: boolean;
} {
    const r = Math.hypot(worldPos[0], worldPos[1], worldPos[2]) || PLANET_RADIUS;
    const altM = r - PLANET_RADIUS;
    const rx = worldPos[0] - DEM_ORIGIN_WORLD[0];
    const ry = worldPos[1] - DEM_ORIGIN_WORLD[1];
    const rz = worldPos[2] - DEM_ORIGIN_WORLD[2];
    const eastM = rx * DEM_EAST[0] + ry * DEM_EAST[1] + rz * DEM_EAST[2];
    const northM = rx * DEM_NORTH[0] + ry * DEM_NORTH[1] + rz * DEM_NORTH[2];
    const easting = CAERNARFON_PATCH.centerEasting + eastM;
    const northing = CAERNARFON_PATCH.centerNorthing + northM;
    const { lat, lon } = bngToWgs84(easting, northing);
    const insidePatch = Math.abs(eastM) <= CAERNARFON_PATCH.halfSizeM && Math.abs(northM) <= CAERNARFON_PATCH.halfSizeM;
    return {
        easting,
        northing,
        altM,
        eastM,
        northM,
        gridRef: formatOsGridRef(easting, northing, 8),
        lat,
        lon,
        insidePatch,
    };
}

/** Orthonormal `(east, up, north)` frame on mote's sphere at a BNG coordinate. */
export function bngTangentBasis(easting: number, northing: number): [Vec3, Vec3, Vec3] {
    const pos = bngToPlanetWorld(easting, northing, 0);
    const up = unit(pos);
    // Keep east/north strictly aligned with BNG grid axes!
    const eDot = DEM_EAST[0] * up[0] + DEM_EAST[1] * up[1] + DEM_EAST[2] * up[2];
    const east = unit([DEM_EAST[0] - up[0] * eDot, DEM_EAST[1] - up[1] * eDot, DEM_EAST[2] - up[2] * eDot]);
    const north = unit(cross(up, east));
    return [east, up, north];
}
