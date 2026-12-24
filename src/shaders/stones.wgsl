// WHY: stones of every size, from boulders to grit, by one rule. Stones come in classes, one for each level
// of bricks, and a class is scattered on a grid of its own: a place, a size, a lean and a tint for each grid
// cell, worked out from the cell's numbers alone. So every brick that meets a stone finds the same stone.
//
// A class first shows at its own level, where its stones are about two cells in radius, half sunk. For three
// levels it is a true shape beside the ground. Then the ground swallows it (refine.wgsl), and from there on it
// gets finer detail like any other ground. Classes too small to show are still seen as a tint: see `skin`.

const BIGGEST  = 17u;           // radius up to 5 m
const SMALLEST = 28u;           // radius from 1.3 mm
const SWALLOWED = 3u;           // levels after its own at which the ground takes a class in
const APART    = 8;             // grid, in cells of the class's own level: four places along a brick of the level before
const LEAST_R  = 1.4;           // radius, in the same cells
const MOST_R   = 3.0;
const STAND    = 1.9;           // cells a new stone may stand out of the ground at most
const HIGHEST  = 8.0 * STAND;   // and one just before the ground swallows it, three levels later
const ROOM_    = 80u;           // stones in a list
const ROOM_FAR = 36u;           // of these, for large ones
const PERCHED  = 0.15;          // of the stones that would lie on a larger one, this share does
const COVERS   = 0.16;          // of the ground, if every place of one class is taken

struct Stone {                  // lengths in cells of the brick, measured from its corner
    at    : vec3f,
    bound : f32,                // no part is further from `at`
    x     : vec3f,              // three rows that turn the stone into a ball of radius 1
    power : f32,                // 2: round. 4: a block with rounded edges
    y     : vec3f,
    tint  : f32,
    z     : vec3f,
    size  : u32,                // its class
}
struct List {                   // of one brick being made: the job that makes it, and the stones that touch it
    job   : Job,
    near  : u32,                // from the front: stones that still have a shape of their own
    far   : u32,                // from the back: larger ones, long part of the ground, kept for their colour
    lost  : u32,
    kids  : u32,                // of a brick that is split: the first list of its children, and how many, from bit 16
    stones : array<Stone, ROOM_>,
}

struct Part { lean : array<i32, 3>, low : array<i32, 3>, high : array<i32, 3> }     // of a chunk: its normals summed up, and how far its splats reach
const BEDS_KEPT = 16u;          // of each kind, round the one that the ground cuts in the brick's middle
struct Made {                   // what refine.wgsl and the steps of emit.wgsl leave for each other, of each brick being made
    // The waves of the land that are long beside the brick, at its corners. See `Land`, field.wgsl: relief, dryness, tone, folds; the
    // kind of rock, and how rocky; blotches, moss, ripples, patches of stones.
    lands : array<vec4f, 8>,
    kinds : array<vec4f, 8>,
    tints : array<vec4f, 8>,
    beds  : array<u32, 144>,    // `bed_in`, emit.wgsl
    // For each block of 4 x 4 x 4 cells a bit for each of the first 32 stones that a splat of it can meet, with all the way it
    // may be pulled and slide: of those with a shape of their own, then of the larger ones. Two threads write the two halves, and
    // one part of a vector cannot be written alone on every card.
    touching : array<array<u32, 2>, 64>,
    chunks : array<u32, 8>,
    parts : array<Part, 8>,
    count : u32,                // of its splats
    rock  : u32,                // 1: has beds. 2: with a fault in them
    deep  : f32,                // how deep the ground in its middle lies in the beds, metres
    spare : u32,
}
// What a brick keeps of its stones once it is split, so that nobody needs its field for them (field.wgsl).
const ON_IT = 28u;              // room for those that stand on it. The most counted was 23
const GROWN = 5u;               // and for those its field was made with. In 0.9 million fields it was never more than 4
struct Stand {                  // one that stands on its ground, of the class one level finer. In cells of the class
    at    : vec3f,              // where, from the corner of its grid cell
    r     : f32,                // its radius
    n     : vec3f,              // the way the ground faces there
    power : f32,
}
struct Stock {                  // of a family's parent
    there : vec2u,              // which of its 64 grid cells hold one, in the order they are kept
    grown : u32,
    lost  : u32,                // for want of room
    stands : array<Stand, ON_IT>,        // not packed: rounded to 16 bits, 41 holes at your feet where these leave 28
    stones : array<Stone, GROWN>,       // as they were in the list its field was made with
}

// Distance to a stone in cells, and the way out.
fn stone_at(s: Stone, p: vec3f) -> vec4f {
    let d = p - s.at;
    let q = vec3f(dot(s.x, d), dot(s.y, d), dot(s.z, d));
    let a = max(abs(q), vec3f(1e-3));
    let w = pow(a, vec3f(s.power - 1.0));
    let sum = dot(w, a);
    let k = pow(sum, 1.0 / s.power);
    let g = w * select(vec3f(-1.0), vec3f(1.0), q >= vec3f(0.0)) * (k / sum);
    let out = s.x * g.x + s.y * g.y + s.z * g.z;
    let l = length(out);
    return vec4f(out / l, (k - 1.0) / l);
}

// How far from its centre a stone can still be nearer than `than`: beyond this `stone_at` need not be asked, and it is the
// dearest thing in making ground. Its distance is how far p lies past the surface, times how squarely the surface faces p.
// Over 48 million shapes and ways the surface never lay further out than 1.13 bounds, and that was never less than 0.579.
fn stone_within(bound: f32, than: f32) -> f32 { return 1.14 * bound + 0.01 + select(than, 1.75 * than, than > 0.0); }

// How sharply a stone bends at a point of its surface, 1 / radius in cells: the sharper of its two ways.
fn stone_bend(s: Stone, p: vec3f) -> f32 {
    let n = stone_at(s, p).xyz;
    let side = beside(n);
    let step = 0.12 * s.bound;
    let a = dot(stone_at(s, p + side[0] * step).xyz - n, side[0]);
    let b = dot(stone_at(s, p + side[1] * step).xyz - n, side[1]);
    return clamp(max(a, b) / step, 0.0, 1.0);
}

// How many of the places of a class are taken, by the kind of ground. Moss hides small ones, snow all but the largest.
// In two steps, for the first is the same for every class: how much of the ground is moss, what the bare part of it holds of
// any class, and how much is snow.
fn stone_grounds(rock: f32, sand: f32, snow: f32) -> vec3f {
    let white = smoothstep(0.80, 1.05, snow);
    return vec3f((1.0 - white) * (1.0 - sand) * (1.0 - rock), (1.0 - white) * mix(0.75 * rock, 0.22, sand), white);
}
fn stone_kinds(size: u32) -> vec3f {
    let i = f32(size);
    return smoothstep(14.5, 24.0, i) * vec3f(0.30 * (1.0 - smoothstep(24.5, 27.5, i)), 1.0, 0.35 * (1.0 - smoothstep(19.5, 22.5, i)));
}
fn stone_share(size: u32, rock: f32, sand: f32, snow: f32) -> f32 { return dot(stone_kinds(size), stone_grounds(rock, sand, snow)); }
// No kind of ground has more of them than this. A thousandth is added for rounding: what this refuses, `stone_share` would.
fn most_share(size: u32) -> f32 { return 0.75075 * smoothstep(14.5, 24.0, f32(size)); }
// Stones lie in patches.
const PATCH_BITS = ROOT_BITS + 2u;
fn patch_of(n: f32) -> f32 { return clamp(1.0 + 1.6 * n, 0.0, 2.0); }
fn stone_patch(s: Spot, size: u32) -> f32 { return patch_of(noise_in(s, PATCH_BITS - size, 400u + size)); }       // in waves of 64 of its cells
