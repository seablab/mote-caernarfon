// WHY: what the ground is. One recipe, used by the bricks, by the splats' colours and by the exact view,
// so the three can be compared. Positive is air, negative is solid.
//
// The field is a pyramid. A brick is 16 cells on a side; its children are 8 bricks of half the cell. A
// child is its parent, refined without any error, plus one octave of new detail that the parent was too
// coarse to hold. So every brick costs the same, whether its cells are kilometres or millimetres.
//
// A brick keeps 19 x 19 x 19 weights of a cubic B-spline, for the lattice points -1 to 17, in units of its
// own cell.
//
// The world is as large as the Earth. There a 32-bit fraction is good to half a metre only. So a place is
// never kept as metres from the middle: it is a whole number of steps of 1/256 m, and a small rest.

const CELLS     = 16;
const SIDE      = 19u;
const STRIDE    = 6860u;        // 19 cubed, and one more: an even number of halves
const WORDS     = 3430u;        // STRIDE / 2: the words a brick's weights take
const ROOT_CELL = 262144.0;     // metres
const ROOT_LOW  = vec3i(-2, -2, -2);
const ROOTS     = vec3i(4, 4, 4);
const RADIUS    = 6371000.0;    // of the world, metres. The host reads it from here
const DEEPEST   = 29u;          // cells of half a millimetre
const STEP      = 0.00390625;   // metres
const ROOT_BITS = 30u;          // a brick of level 0 is 2^30 steps wide, one of level 29 is two

const NONE = 0xffffffffu;

// The weights are kept as 16-bit floats, two to a 32-bit word: `refine` writes them in pairs. They are unpacked here,
// so no card needs 16-bit floats in its shaders and every card keeps the same world in the same room. `o` counts
// weights; the words given are those from o / 2 on.
// The half nearest to v, ties to even, as a cast to f16 rounds. Packing it is then exact however the card's own
// packing rounds. Without it, on an RTX 3080 under D3D12 the ground came out different from the one made with f16,
// a little more at each level.
fn nearest_half(v: f32) -> f32 {
    let e = max(i32((bitcast<u32>(v) >> 23u) & 0xffu) - 127, -14);     // halves below 2^-14 are spaced as there
    let step = bitcast<f32>(u32(e - 10 + 127) << 23u);                // 10 bits after the point
    return round(v / step) * step;
}
fn half_at(a: u32, o: u32) -> f32 { return unpack2x16float(a)[o & 1u]; }
fn three_at(a: u32, b: u32, o: u32) -> vec3f {
    let x = unpack2x16float(a); let y = unpack2x16float(b);
    return select(vec3f(x, y.x), vec3f(x.y, y), (o & 1u) == 1u);
}
fn four_at(a: u32, b: u32, c: u32, o: u32) -> vec4f {
    let x = unpack2x16float(a); let y = unpack2x16float(b); let z = unpack2x16float(c);
    return select(vec4f(x, y), vec4f(x.y, y, z.x), (o & 1u) == 1u);
}

fn cell_size(level: u32) -> f32 { return ROOT_CELL / f32(1u << level); }
fn corner_of(at: vec3i, level: u32) -> vec3i { return at << vec3u(ROOT_BITS - level); }

struct Spot { at : vec3i, rest : vec3f }        // steps, and metres beyond
fn metres(s: Spot) -> vec3f { return vec3f(s.at) * STEP + s.rest; }     // good to half a metre

// Project a planetary Spot onto the Caernarfon EPSG:27700 DEM patch UV (0..1) and border feather weight (0..1).
fn dem_uv_spot(f: Frame, s: Spot) -> vec3f {
    if (f.dem_mode < 0.5) { return vec3f(0.0); }
    let far = vec3f(s.at) - vec3f(f.dem_origin_at);
    if (any(abs(far) > vec3f(1.0e8))) { return vec3f(0.0); }
    let rel = vec3f(s.at - f.dem_origin_at) * STEP + (s.rest - f.dem_origin_rest);
    let e = dot(rel, f.dem_east);
    let n = dot(rel, f.dem_north);
    let half_ = max(f.dem_half, 1.0);
    let u = e / (2.0 * half_) + 0.5;
    let v = 0.5 - n / (2.0 * half_);
    let border = max(abs(u - 0.5), abs(v - 0.5));
    let w = 1.0 - smoothstep(0.44, 0.50, border);
    return vec3f(clamp(u, 0.0, 1.0), clamp(v, 0.0, 1.0), w);
}

// Wider outer skirt weight (0..1) extending ~40 km around Caernarfon so procedural Himalayan mountains
// never form a giant snowy cliff wall right behind real Eryri / Snowdonia (1,045 m ODN).
fn dem_outer_weight(f: Frame, s: Spot) -> f32 {
    if (f.dem_mode < 0.5) { return 0.0; }
    let far = vec3f(s.at) - vec3f(f.dem_origin_at);
    if (any(abs(far) > vec3f(2.5e8))) { return 0.0; }
    let rel = vec3f(s.at - f.dem_origin_at) * STEP + (s.rest - f.dem_origin_rest);
    let e = dot(rel, f.dem_east);
    let n = dot(rel, f.dem_north);
    let half_ = max(f.dem_half, 1.0);
    let border = max(abs(e), abs(n)) / (2.0 * half_);
    return 1.0 - smoothstep(0.50, 1.85, border);
}

// Project a planetary Spot onto the nested 1.0 m/px Welsh Government LiDAR DTM UV (0..1) and smooth edge weight.
fn lidar_uv_spot(f: Frame, s: Spot) -> vec3f {
    if (f.dem_mode < 0.5 || f.lidar_size_m < 1.0) { return vec3f(0.0); }
    let far = vec3f(s.at) - vec3f(f.dem_origin_at);
    if (any(abs(far) > vec3f(1.0e8))) { return vec3f(0.0); }
    let rel = vec3f(s.at - f.dem_origin_at) * STEP + (s.rest - f.dem_origin_rest);
    let e = dot(rel, f.dem_east);
    let n = dot(rel, f.dem_north);
    let u = (e - f.lidar_min_m.x) / f.lidar_size_m;
    let v = 1.0 - (n - f.lidar_min_m.y) / f.lidar_size_m;
    let border = max(abs(u - 0.5), abs(v - 0.5));
    let w = 1.0 - smoothstep(0.45, 0.50, border);
    return vec3f(clamp(u, 0.0, 1.0), clamp(v, 0.0, 1.0), w);
}

// How high above the round world's surface, good to a millimetre: |p| - R = (|p|^2 - R^2) / (|p| + R), with
// the squares taken in whole numbers of 1/16 m, in two halves of 14 bits.
const R_WHOLE = 101936000;      // RADIUS * 16
fn altitude(spot: Spot) -> f32 {
    // First the rest becomes small too. In a brick of 500 km the way from its corner is so long that the sum at
    // the end, which is good for short ways only, was two kilometres off: the snow followed the grid of bricks.
    let steps = floor(spot.rest / STEP);
    let s = Spot(spot.at + vec3i(steps), spot.rest - steps * STEP);
    let p = s.at >> vec3u(4u);
    let hi = p >> vec3u(14u);
    let lo = p & vec3i(16383);
    let a = dot(hi, hi) - (R_WHOLE >> 14u) * (R_WHOLE >> 14u);
    let b = dot(hi, lo) - (R_WHOLE >> 14u) * (R_WHOLE & 16383);
    let c = dot(lo, lo) - (R_WHOLE & 16383) * (R_WHOLE & 16383);
    let away = length(vec3f(p));
    let whole = (f32(a) * 268435456.0 + f32(b) * 32768.0 + f32(c)) / (away + f32(R_WHOLE)) / 16.0;
    let rest = vec3f(s.at & vec3i(15)) * STEP + s.rest;
    let rise = dot(vec3f(p) / away, rest);
    return whole + rise + (dot(rest, rest) - rise * rise) * 8.0 / away;
}

fn corner_hash(c: vec3i, seed: u32) -> u32 {
    return hash((u32(c.x) * 73856093u) ^ (u32(c.y) * 19349663u) ^ (u32(c.z) * 83492791u) ^ (seed * 2654435761u));
}
// One of twelve ways a wave slopes at a lattice point, in two parts: so whoever asks for a point often can keep the first.
fn slope_of(c: vec3i, seed: u32) -> u32 { let h = corner_hash(c, seed); return (h % 12u) | (h & 48u); }
fn along_slope(way: u32, f: vec3f) -> f32 {
    let k = way & 15u;
    let u = select(f.y, f.x, k < 8u);
    let v = select(select(f.x, f.z, k >= 4u), f.y, k < 4u);
    return select(u, -u, (way & 16u) != 0u) + select(v, -v, (way & 32u) != 0u);
}
fn slope_at(c: vec3i, seed: u32, f: vec3f) -> f32 { return along_slope(slope_of(c, seed), f); }
// Gradient noise at cell c plus fraction f, about -0.9 to 0.9.
fn noise(c: vec3i, f: vec3f, seed: u32) -> f32 {
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var v : array<f32, 4>;
    for (var k = 0; k < 4; k++) {
        let o = vec3i(0, k & 1, k >> 1);
        v[k] = mix(slope_at(c + o, seed, f - vec3f(o)), slope_at(c + o + vec3i(1, 0, 0), seed, f - vec3f(o) - vec3f(1.0, 0.0, 0.0)), w.x);
    }
    return mix(mix(v[0], v[1], w.y), mix(v[2], v[3], w.y), w.z);
}
// Noise whose waves are 2^bits steps long, so 2^(bits - 8) metres. Each seed is shifted, or the waves of all
// sizes would have their zeros in the same places.
fn noise_in(s: Spot, bits: u32, seed: u32) -> f32 {
    let wave = f32(1u << bits) * STEP;
    let f = (vec3f(s.at & vec3i((1 << bits) - 1)) * STEP + s.rest) / wave + fract(f32(seed) * vec3f(0.618, 0.414, 0.732));
    let whole = floor(f);
    return noise((s.at >> vec3u(bits)) + vec3i(whole), f - whole, seed);
}

// The lie of the land, in waves of 33 km and more: where mountains are, and where it is dry. Each of these comes in two: what is
// made of the waves, and the same with the waves asked for. A small brick asks for the wide ones at its corners only (`WIDE`).
fn relief_of(n: vec3f) -> f32 { return smoothstep(0.02, 0.40, n.x + 0.5 * n.y + 0.35 * n.z + 0.04); }
fn relief_at(s: Spot) -> f32 { return relief_of(vec3f(noise_in(s, 27u, 11u), noise_in(s, 25u, 12u), noise_in(s, 23u, 15u))); }
fn arid_of(s: Spot, n: vec2f) -> f32 {
    let belt = (abs(normalize(metres(s)).y) - 0.40) / 0.22;
    return smoothstep(0.0, 0.3, n.x + 0.5 * n.y + 0.35 * exp(-belt * belt) - 0.12);
}
fn arid_at(s: Spot) -> f32 { return arid_of(s, vec2f(noise_in(s, 28u, 13u), noise_in(s, 24u, 14u))); }
// How rocky a place is, 0 to 1, in waves of 16 and 8 m, and more so in the mountains.
fn rockiness_of(n: vec2f, relief: f32) -> f32 { return smoothstep(-0.05, 0.30, n.x + 0.4 * n.y + 0.4 * (relief - 0.4)); }
fn rockiness(s: Spot, relief: f32) -> f32 { return rockiness_of(vec2f(noise_in(s, 12u, 91u), noise_in(s, 11u, 92u)), relief); }
// The same, for cells too large to show it.
fn rocky_on_the_whole(relief: f32) -> f32 { return smoothstep(-0.35, 0.60, 0.4 * (relief - 0.4)); }

// The coarsest shape: a ball, in metres above the ground.
fn base_height(p: vec3f) -> f32 { return length(p) - RADIUS; }

// How steep the waves are that a level adds, and how much they are ridges instead of hills. From 130 km down to
// 250 m the mountains and the plains differ; below that it is rock that matters.
// `high` is how high the ground lies there: valleys fill up and are smooth, peaks are rough.
fn steepness(level: u32, relief: f32, rock: f32, high: f32) -> vec2f {
    if (level >= 14u) { return vec2f(mix(0.034, 0.088, rock), 0.75 * rock); }
    let e = f32(level);
    if (level <= 3u) { return vec2f(0.0015, 0.0); }
    let wild = select(clamp((high - 100.0) / 1900.0, 0.25, 1.5), 1.0, level < 7u);
    let mountain = 0.165 * wild * exp2(-0.62 * max(0.0, 8.0 - e));
    let plain = max(0.0030, 0.042 * exp2(-0.36 * (14.0 - e)));
    return vec2f(mix(plain, mountain, relief), 0.75 * relief);
}
// Mountain ranges stand on land that is lifted as a whole. One level does it, coarse enough to hold it and fine
// enough for the shape of the ranges.
const LIFTED = 6u;              // cells of 4 km
fn lift(relief: f32) -> f32 { return 2300.0 * relief * relief; }

fn octave(n: f32, steep: vec2f) -> f32 {
    let ridge = 0.34 - abs(n) * 1.5;
    return 8.0 * steep.x * mix(n, ridge, steep.y);
}
// The octave a level adds is worked out in refine.wgsl. Its waves are 8 cells long: shorter ones would not survive on its lattice.
const DETAIL_REACH = 1.60;      // cells: no octave moves the surface further

const KEEP = 4.0;       // cells: colour waves shorter than this are left out, and twice as long ones are whole
fn kept(wave: f32, h: f32) -> vec2f {       // for cells of h, and of 2 h
    return clamp((wave / vec2f(h, 2.0 * h) - KEEP) / KEEP, vec2f(0.0), vec2f(1.0));
}

// All that a colour depends on but the slope. A splat and its parent's look share it: the noise is what costs.
// Where there are two numbers, the second is for the parent.
struct Place {
    up    : vec3f,
    relief : f32,
    sand  : f32,
    snow  : f32,
    alpine : f32,       // too high for moss
    peaks : vec2f,      // how much the snow line is blurred by peaks and valleys too small to show
    rock  : vec2f,
    beds  : vec2f,      // layers in the rock, dark to light, -1 to 1
    rust  : vec2f,      // and grey to rust
    moss  : vec2f,      // light or dark
    grain : vec2f,
}

// The wide waves of the colour, from 16 km to 16 m, each a quarter of the one before. In steps, as the power of two.
const WIDEST_TONE = 22u;
const LAST_TONE   = 12u;

// Layers of rock. They were laid down level, each as thick as it happened to be, and then tilted, folded and
// broken. So `depth` is not height, but how high a place lay before all that. Not all rock has layers: whole
// massifs are of one piece. Light beds are hard and dark ones soft, so the light ones stand out (refine.wgsl).

// The folds at least `least` steps long and shorter than `most`: in a small brick its corners say enough of
// the long ones. Bits, metres.
const FOLDS = array<vec2f, 4>(vec2f(20.0, 820.0), vec2f(17.0, 95.0), vec2f(14.0, 8.5), vec2f(12.0, 1.3));
fn folds(s: Spot, least: u32, most: u32) -> f32 {
    var sum = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let bits = u32(FOLDS[k].x);
        if (bits >= least && bits < most) { sum += FOLDS[k].y * noise_in(s, bits, 60u + k); }
    }
    return sum;
}
// Of the rock at large: how far it has layers, 0 to 1, in waves of 8 and 1 km; and two smooth numbers whose
// zeros are faults, where one side has slipped against the other.
fn kind_of(n: vec4f) -> vec3f { return vec3f(smoothstep(-0.02, 0.16, n.x + 0.55 * n.y), n.z - 0.06, n.w + 0.05); }
fn rock_kind(s: Spot) -> vec3f { return kind_of(vec4f(noise_in(s, 21u, 71u), noise_in(s, 18u, 72u), noise_in(s, 19u, 73u), noise_in(s, 17u, 74u))); }
// From this level on a brick is small beside all waves of the land, and asks for them at its corners only.
const LAND_SMOOTH = 10u;        // it is 4 km wide, the shortest wave 33
// Every wave a brick may ask for at its corners: how long it is, in bits, and its seed. In this order: relief, dryness, the kind of
// rock, how rocky, the folds, the wide tones.
const WIDE = array<vec2u, 21>(vec2u(27u, 11u), vec2u(25u, 12u), vec2u(23u, 15u), vec2u(28u, 13u), vec2u(24u, 14u),
    vec2u(21u, 71u), vec2u(18u, 72u), vec2u(19u, 73u), vec2u(17u, 74u), vec2u(12u, 91u), vec2u(11u, 92u),
    vec2u(20u, 60u), vec2u(17u, 61u), vec2u(14u, 62u), vec2u(12u, 63u),
    vec2u(22u, 322u), vec2u(20u, 320u), vec2u(18u, 318u), vec2u(16u, 316u), vec2u(14u, 314u), vec2u(12u, 312u));
// Across a fault the beds of one side are not pushed through the slip, metres in a few: that crowded them to a cell
// apart, the field grew five times steeper than a distance, and bricks with ground in them were taken for empty (holes
// along the fault, a ragged edge against the sky). The beds of either side fade into each other instead, over a zone
// as narrow as the fault looks but no narrower than the level that cuts beds of size k can hold: four of its cells,
// in units of the noise whose zero the fault is (its slope is at most 1.5e-3 and 5.9e-3 a metre).
const SLIPS = vec2f(31.0, 8.5);         // metres, of the two faults
fn fault_zone(k: u32) -> vec2f {
    let cell = 4.0 / f32(1u << (2u * k));                               // of level 16 + 2k
    return max(vec2f(0.004, 0.008), 2.0 * cell * vec2f(1.5e-3, 5.9e-3));
}
// How far across the two faults a place lies, 0 to 1; and of each of the four sides how far its beds have slipped, and how much it
// counts there.
fn across_faults(kind: vec3f, k: u32) -> vec2f {
    let zone = fault_zone(k);
    return vec2f(smoothstep(-zone.x, zone.x, kind.y), smoothstep(-zone.y, zone.y, kind.z));
}
fn side_of(past: vec2f, j: u32) -> vec2f {
    let beyond = vec2<bool>((j & 1u) == 1u, j > 1u);
    let slip = select(vec2f(0.0), SLIPS, beyond);
    let share = select(1.0 - past, past, beyond);
    return vec2f(slip.x + slip.y, share.x * share.y);
}

const BEDS = 5u;
fn thickness(k: u32) -> f32 { return array<f32, 5>(46.0, 13.2, 3.8, 1.09, 0.31)[k]; }      // of a mean bed, metres
// A number for the bed at depth `d`, in beds. Each ends where it likes, so they are a fifth to nearly twice as
// thick as the mean. `soft` is the width of the line between two. x: -1 soft and dark to 1 hard and light,
// and few are between. y: 0 to 1, how much thinner beds show within this one.
fn bed(d: f32, seed: u32, soft: f32) -> vec2f {
    let i = floor(d);
    return between_beds(bed_of(i32(i), seed), bed_of(i32(i) + 1, seed), d - i, soft);
}
fn bed_of(i: i32, seed: u32) -> vec3f {         // where it ends, and the two numbers
    let h = hash2(bitcast<u32>(i), seed);
    let tone = unit(hash(h + 1u)) * 2.0 - 1.0;
    return vec3f(0.12 + 0.76 * unit(h), sign(tone) * sqrt(abs(tone)), unit(hash(h + 2u)));
}
fn between_beds(here: vec3f, there: vec3f, f: f32, soft: f32) -> vec2f {
    return mix(here.yz, there.yz, smoothstep(here.x - soft, here.x + soft, f));
}
// How much the beds of size k show at depth d: some thick ones are all of a piece, others finely banded.
fn banded(d: f32, k: u32) -> f32 {
    var show = 1.0;
    for (var j = 0u; j < min(k, 2u); j++) { show *= mix(0.12, 1.25, bed(d / thickness(j), 70u + j, 0.03).y); }
    return show;
}

// The beds in the colours. `depth`: see `folds`. Small ripples along every line, or the thin ones look ruled.
struct Beds { tone : vec2f, rust : vec2f }
fn blotch_at(s: Spot, land: Land) -> f32 { return land.blotch + rest(s, land, 15u, 38u) + 0.6 * rest(s, land, 13u, 37u); }
fn depth_at(s: Spot, high: f32, land: Land, h: f32) -> f32 {
    var d = high + land.fold + folds(s, 0u, land.folds_from) + land.ripple;
    if (10u <= land.from_) { d += RIPPLE * noise_in(s, 10u, 33u); }
    if (7u <= land.from_ && h < 0.1) { d += RIPPLE_FINE * noise_in(s, 7u, 35u); }
    return d;
}
fn blotched(blotch: f32, bedded: f32, h: f32) -> Beds {        // rock of one piece is blotched, not banded
    let whole = kept(32.0, h) * (1.0 - bedded);
    return Beds(whole * 0.55 * blotch, whole * 1.1 * (blotch - 0.4));
}
// They show where the rock was laid bare lately, and drown in dust and cracks elsewhere.
fn laid_bare(blotch: f32, bedded: f32) -> f32 { return bedded * mix(0.35, 1.0, smoothstep(-0.35, 0.20, blotch)); }
fn beds_kept(k: u32, h: f32) -> vec2f { return kept(1.6 * thickness(k), h); }
fn beds_at(s: Spot, high: f32, land: Land, h: f32) -> Beds {
    if (h > 16.0) { return Beds(vec2f(0.0), vec2f(0.0)); }
    let blotch = blotch_at(s, land);
    var r = blotched(blotch, land.kind.x, h);
    if (land.kind.x <= 0.0) { return r; }
    let d = depth_at(s, high, land, h);
    var weight = 0.50 * laid_bare(blotch, land.kind.x);
    for (var k = 0u; k < BEDS; k++) {
        let thick = thickness(k);
        let keep = beds_kept(k, h);
        if (keep.x <= 0.0) { break; }
        let past = across_faults(land.kind, k);
        var tone = 0.0;
        var rust = 0.0;
        for (var j = 0u; j < 4u; j++) {
            let side = side_of(past, j);
            if (side.y <= 0.0) { continue; }
            tone += side.y * bed((d + side.x) / thick, 70u + k, 0.03).x * banded(d + side.x, k);
            if (k < 2u) { rust += side.y * bed((d + side.x) / thick + RUST_LAG, 80u + k, 0.08).x; }
        }
        r.tone += keep * weight * tone;
        r.rust += keep * 0.6 * land.kind.x * rust;
        weight *= 0.88;
    }
    return r;
}
const RUST_LAG = 7.3;           // beds
// How far the beds stand out of the rock at one level, in its cells. Each size of bed is cut into the rock
// once, at the first level whose cells can hold it.
fn ledge_level(level: u32) -> i32 {
    for (var k = 0u; k < BEDS; k++) { if (level == 16u + 2u * k) { return i32(k); } }
    return -1;
}
fn ledge(s: Spot, high: f32, bent: f32, kind: vec3f, k: u32) -> f32 {
    var d = high + bent;
    if (k >= 2u) { d += RIPPLE * noise_in(s, 10u, 33u); }         // asked with `select`, it was paid for by the thick beds too
    return ledge_at(d, kind, k);
}
fn ledge_at(d: f32, kind: vec3f, k: u32) -> f32 {
    let past = across_faults(kind, k);
    var sum = 0.0;
    for (var j = 0u; j < 4u; j++) {
        let side = side_of(past, j);
        if (side.y > 0.0) { sum += side.y * bed((d + side.x) / thickness(k), 70u + k, 0.04).x * banded(d + side.x, k); }
    }
    return kind.x * sum * LEDGES[k];
}
const LEDGES = array<f32, 5>(0.85, 0.80, 0.70, 0.60, 0.50);
const RIPPLE = 0.30;            // metres
const RIPPLE_FINE = 0.05;

// The land at a spot. A small brick asks for the waves that are long beside it at its corners only, and the sums here hold those:
// all of at least 2^from_ steps, the folds from 2^folds_from. The shorter ones are added where they are needed (`rest`).
struct Land {
    relief : f32,
    arid   : f32,
    kind   : vec3f,             // of rock: `rock_kind`
    tone   : f32,
    fold   : f32,
    rock   : f32,               // how rocky, before `rockiness_of`
    blotch : f32,
    moss   : f32,
    ripple : f32,               // metres, only of those twice as long
    patch_ : f32,               // of the stones of the brick's own class
    from_  : u32,
    folds_from : u32,
}
fn land_at(s: Spot) -> Land { return Land(relief_at(s), arid_at(s), rock_kind(s), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 99u, 99u); }
fn rest(s: Spot, land: Land, bits: u32, seed: u32) -> f32 {
    if (bits >= land.from_) { return 0.0; }
    return noise_in(s, bits, seed);
}
// At four bricks long a wave bends by a thirteenth at most between the corners, which no colour shows. The folds move the beds by metres:
// they must be sixteen bricks long.
fn land_from(level: u32) -> u32 { return ROOT_BITS + 2u - level; }
const LEAST_TONE = 5u;
fn folds_from(level: u32) -> u32 { return ROOT_BITS + 4u - level; }

fn snow_on(up: vec3f, high: f32) -> f32 {
    return high / 3200.0 + 1.5 * smoothstep(0.60, 1.0, abs(up.y));     // more than 1: all white
}

// Every wave keeps its strength whatever the size of the cells, or the contrast would change on the way.
//
// A place is worked out in steps, each from the waves it needs and no others: a splat asks for them one after the other (emit.wgsl).
fn grain_at(s: Spot, h: f32, land: Land) -> vec2f {
    var grain = vec2f(land.tone);
    for (var bits = WIDEST_TONE; bits >= LAST_TONE; bits -= 2u) {
        if (bits >= land.from_) { continue; }
        let keep = kept(f32(1u << bits) * STEP, h);
        if (keep.x <= 0.0) { break; }
        grain += keep * noise_in(s, bits, 300u + bits);
    }
    // 2 m down to 4 mm. After 0 it wraps round. The sums hold none shorter than 2^5 steps (`FINE`, emit.wgsl), though at the two finest
    // levels one or two more are long beside a brick: those were in neither, and a sixth of the rock's pattern went out as you knelt.
    for (var bits = min(9u, max(land.from_, LEAST_TONE) - 1u); bits < 10u; bits--) {
        let keep = kept(f32(1u << bits) * STEP, h);
        if (keep.x <= 0.0) { break; }
        grain += keep * noise_in(s, bits, 300u + bits);
    }
    return clamp(grain * 0.28, vec2f(-1.0), vec2f(1.0));
}
fn bareness_at(s: Spot, h: f32, land: Land) -> vec2f {
    let rock = vec2f(rocky_on_the_whole(land.relief));
    let keep = kept(16.0, h);
    if (keep.x <= 0.0) { return rock; }
    return mix(rock, vec2f(rockiness_of(vec2f(land.rock + rest(s, land, 12u, 91u), rest(s, land, 11u, 92u)), land.relief)), keep);
}
fn moss_at(s: Spot, h: f32, land: Land) -> vec2f {
    let keep = kept(3.0, h);
    if (keep.x <= 0.0) { return vec2f(0.5); }
    return 0.5 + keep * 0.5 * (land.moss + rest(s, land, 10u, 34u));
}
// `high`: how high the ground lies at the spot, in metres. Not the spot itself, which may miss the ground by a part of its cell: from
// orbit that is kilometres, and such splats shone white, in dotted rings where bricks meet.
fn place_of(s: Spot, h: f32, land: Land, high: f32, grain: vec2f, rock: vec2f, moss: vec2f, beds: Beds) -> Place {
    var r : Place;
    r.up = normalize(metres(s));
    r.relief = land.relief;
    r.grain = grain;
    r.rock = rock;
    r.moss = moss;
    r.beds = beds.tone;
    r.rust = beds.rust;
    r.sand = land.arid * (1.0 - 0.8 * land.relief);
    // Where cells are too large for the ranges to stand on lifted land, they lie lower than they will. The snow
    // knows better. Splat and parent are asked at the splat's own place, so this is one answer for both: with two,
    // the parents of one single level had the lift twice, and a white ring went round the eye.
    r.snow = snow_on(r.up, high + select(0.0, lift(land.relief), h > 1.01 * cell_size(LIFTED)));
    r.alpine = smoothstep(1300.0, 2600.0, high);
    r.peaks = land.relief * 9.5 * sqrt(vec2f(h, 2.0 * h)) / 3200.0;
    return r;
}
// All of it, from the waves themselves.
fn place_at(s: Spot, h: f32, high: f32) -> Place {
    let land = land_at(s);
    return place_of(s, h, land, high, grain_at(s, h, land), bareness_at(s, h, land), moss_at(s, h, land), beds_at(s, high, land, h));
}

// Colour in linear light, for the splat itself (0) or for its parent (1).
fn ground_colour(s: Place, n: vec3f, k: u32) -> vec3f {
    let grain = s.grain[k];
    let rock = s.rock[k];
    let sort = mix(vec3f(0.262, 0.248, 0.232), vec3f(0.318, 0.238, 0.166), 0.5 + 0.5 * clamp(s.rust[k], -1.0, 1.0));
    let stone = sort * (1.0 + 0.58 * clamp(s.beds[k], -1.3, 1.5)) * (1.0 + 0.55 * grain);
    let soil = vec3f(0.155, 0.100, 0.060) * (1.0 + 0.6 * grain);
    let moss = mix(vec3f(0.085, 0.130, 0.035), vec3f(0.175, 0.190, 0.060), s.moss[k]) * (1.0 + 0.7 * grain);
    let level = dot(n, s.up);
    let flat_ = smoothstep(0.62, 0.86, level + 0.12 * grain) * (1.0 - 0.75 * s.alpine);
    let ground = mix(mix(stone, soil, 0.35 * (1.0 - rock)), moss, flat_ * (1.0 - 0.8 * rock));
    let snow = smoothstep(0.80 - s.peaks[k], 1.05 + s.peaks[k], s.snow - 0.25 * s.peaks[k] + 0.15 * grain) * smoothstep(0.5, 0.75, level);
    let sand = vec3f(0.46, 0.35, 0.21) * (1.0 + 0.25 * grain);
    let all = mix(mix(ground, sand, s.sand * smoothstep(0.55, 0.8, level)), vec3f(0.80, 0.83, 0.88), snow);
    return clamp(all, vec3f(0.0), vec3f(1.0));
}

fn spline(t: f32) -> vec4f {
    let u = 1.0 - t;
    return vec4f(u * u * u, 3.0 * t * t * t - 6.0 * t * t + 4.0, -3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0, t * t * t) / 6.0;
}
fn spline_slope(t: f32) -> vec4f {
    let u = 1.0 - t;
    return vec4f(-u * u, 3.0 * t * t - 4.0 * t, -3.0 * t * t + 2.0 * t + 1.0, t * t) * 0.5;
}
